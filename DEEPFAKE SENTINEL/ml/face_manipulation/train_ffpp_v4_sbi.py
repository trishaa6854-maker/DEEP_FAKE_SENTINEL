import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from tqdm import tqdm

from ml.face_manipulation.face_detector import MediaPipeFaceDetector
from ml.face_manipulation.train_face_detector import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    RandomJPEGCompression,
    set_seed,
)
from ml.face_manipulation.train_ffpp_effnet import FFPPDataset, evaluate_test_by_method

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def freeze_batchnorm(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)):
            m.eval()
            for p in m.parameters():
                p.requires_grad = False


class RandomDownscale:
    """Pickle-safe mild downscale-upscale simulating WhatsApp/social compression."""

    def __init__(self, scale_range=(0.55, 0.90), p: float = 0.15):
        self.scale_range = scale_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        w, h = img.size
        s = random.uniform(self.scale_range[0], self.scale_range[1])
        nw, nh = max(32, int(round(w * s))), max(32, int(round(h * s)))
        return img.resize((nw, nh), Image.Resampling.BILINEAR).resize((w, h), Image.Resampling.BILINEAR)


def load_manifest_rows(manifest_path: str, split: str, source_name: str) -> list[tuple[str, int, str]]:
    rows: list[tuple[str, int, str]] = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] == split:
                rows.append((row["filepath"], int(row["label"]), source_name))
    return rows


class MultiSourceFaceDataset(Dataset):
    def __init__(self, samples: list[tuple[str, int, str]], image_size: int = 256, is_train: bool = True):
        self.samples = samples
        self.image_size = image_size
        if is_train:
            self.tf = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                RandomDownscale(scale_range=(0.55, 0.90), p=0.15),
                RandomJPEGCompression(quality_range=(55, 95), p=0.35),
                transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.10),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        filepath, label, _ = self.samples[idx]
        with Image.open(filepath) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            if rgb.size != (self.image_size, self.image_size):
                rgb = rgb.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        return self.tf(rgb), torch.tensor(label, dtype=torch.float32)


def build_domain_balanced_sampler(
    samples: list[tuple[str, int, str]],
    source_shares: dict[str, float],
    epoch_samples: int,
) -> WeightedRandomSampler:
    buckets: dict[tuple[str, int], list[int]] = {}
    for i, (_, lbl, src) in enumerate(samples):
        buckets.setdefault((src, lbl), []).append(i)

    active_shares = {}
    for src, sh in source_shares.items():
        if buckets.get((src, 0)) and buckets.get((src, 1)):
            active_shares[src] = sh
        else:
            print(f"WARNING: source '{src}' is missing one class in train split and will be skipped in sampling.")

    total_sh = sum(active_shares.values())
    if total_sh <= 0:
        raise RuntimeError("No active balanced training sources available.")

    weights = np.zeros(len(samples), dtype=np.float64)
    for src, sh in active_shares.items():
        norm_sh = sh / total_sh
        for lbl in (0, 1):
            idxs = buckets[(src, lbl)]
            weights[idxs] = (0.5 * norm_sh) / len(idxs)
        print(
            f"  Sampler [{src:8s}] share={norm_sh:.2f} | "
            f"real={len(buckets[(src, 0)])} | fake={len(buckets[(src, 1)])}"
        )

    return WeightedRandomSampler(weights.tolist(), num_samples=epoch_samples, replacement=True)


@torch.no_grad()
def collect_logits(model: nn.Module, loader: DataLoader, device: torch.device, amp_dtype):
    model.eval()
    logits_all, labels_all = [], []
    use_amp = device.type == "cuda"
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(images).view(-1)
        logits_all.append(out.float().cpu())
        labels_all.append(labels.float().cpu())
    return torch.cat(logits_all, dim=0), torch.cat(labels_all, dim=0)


def fit_balanced_temperature(logit_sets: list[tuple[torch.Tensor, torch.Tensor]]) -> float:
    log_t = nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_t], lr=0.05, max_iter=60)

    def closure():
        opt.zero_grad()
        t = log_t.exp().clamp(min=0.25, max=5.0)
        loss = sum(F.binary_cross_entropy_with_logits(l / t, y) for l, y in logit_sets) / len(logit_sets)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().clamp(min=0.25, max=5.0).item())


def compute_metrics(logits: torch.Tensor, labels: torch.Tensor, temp: float = 1.0, thr: float = 0.5) -> dict:
    scaled = logits / temp
    probs = torch.sigmoid(scaled).numpy()
    y = labels.numpy()
    loss = float(F.binary_cross_entropy_with_logits(scaled, labels).item())
    real_m, fake_m = y == 0, y == 1
    auc = float(roc_auc_score(y, probs)) if (real_m.any() and fake_m.any()) else float("nan")
    real_fpr = float((probs[real_m] >= thr).mean()) if real_m.any() else float("nan")
    fake_rec = float((probs[fake_m] >= thr).mean()) if fake_m.any() else float("nan")
    return {
        "loss": round(loss, 4),
        "roc_auc": round(auc, 4),
        "real_fpr": round(real_fpr, 4),
        "fake_recall": round(fake_rec, 4),
    }


@torch.no_grad()
def eval_photos_compare(v2_model, v4_model, temp_v4, photos_dir, image_size, device):
    pdir = Path(photos_dir)
    if not pdir.exists():
        print(f"eval_photos folder not found: {photos_dir}")
        return
    photos = sorted(p for p in pdir.glob("*.*") if p.suffix.lower() in IMG_EXTS)
    if not photos:
        print(f"No images found in {photos_dir}")
        return

    tf = transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    det = MediaPipeFaceDetector(min_detection_confidence=0.5, margin=0.25)
    v2_model.eval()
    v4_model.eval()

    print("\n=== eval_photos (untouched OOD check): v2 vs v4_sbi ===")
    for p in photos:
        with Image.open(p) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
        faces = det.detect_and_crop(rgb)
        if not faces:
            print(f"  {p.name}: no face detected")
            continue
        crop = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])).crop.convert("RGB")
        x = tf(crop).unsqueeze(0).to(device)
        s2 = float(torch.sigmoid(v2_model(x).view(-1)).item())
        l4 = v4_model(x).view(-1)
        s4_raw = float(torch.sigmoid(l4).item())
        s4_cal = float(torch.sigmoid(l4 / temp_v4).item())
        print(f"  {p.name}: v2={s2:.4f} | v4_raw={s4_raw:.4f} | v4_cal(T={temp_v4:.2f})={s4_cal:.4f}")
    det.close()


def main():
    cv2.setNumThreads(0)
    ap = argparse.ArgumentParser(description="Fine-tune EffNetV2-S v2 with frozen BatchNorm on FF++ replay + FFHQ-SBI.")
    ap.add_argument("--ffpp-manifest", default="datasets/ffpp_c23_v2/metadata_grouped.csv")
    ap.add_argument("--sbi-manifest", default="datasets/ffhq_sbi/metadata.csv")
    ap.add_argument("--extra-manifest", default=None, help="Optional Celeb-DF v2 / WildDeepfake manifest")
    ap.add_argument("--ffpp-share", type=float, default=0.40)
    ap.add_argument("--sbi-share", type=float, default=0.30)
    ap.add_argument("--extra-share", type=float, default=0.30)
    ap.add_argument("--epoch-samples", type=int, default=80000)
    ap.add_argument("--init-ckpt", default="ml/checkpoints/face_manipulation/effnetv2_s_ffpp_v2_best.pt")
    ap.add_argument("--out-ckpt", default="ml/checkpoints/face_manipulation/effnetv2_s_ffpp_v4_sbi_wilddf_best.pt")
    ap.add_argument("--eval-photos", default="")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--max-ffpp-auc-drop", type=float, default=0.015)
    ap.add_argument("--max-ffpp-fpr-rise", type=float, default=0.020)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"Device: {device} | AMP: {amp_dtype if device.type == 'cuda' else 'fp32'} | BN frozen=True | label_smoothing=0.0")

    base_ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    model_name = base_ckpt.get("model_name", "tf_efficientnetv2_s.in21k_ft_in1k")
    image_size = int(base_ckpt.get("image_size", 256))

    ffpp_train = load_manifest_rows(args.ffpp_manifest, "train", "ffpp")
    sbi_train = load_manifest_rows(args.sbi_manifest, "train", "sbi")
    train_samples = ffpp_train + sbi_train
    shares = {"ffpp": args.ffpp_share, "sbi": args.sbi_share}

    extra_val_loader = None
    if args.extra_manifest and Path(args.extra_manifest).exists():
        extra_train = load_manifest_rows(args.extra_manifest, "train", "extra")
        extra_val = load_manifest_rows(args.extra_manifest, "val", "extra")
        train_samples += extra_train
        shares["extra"] = args.extra_share
        if extra_val:
            extra_val_loader = DataLoader(
                MultiSourceFaceDataset(extra_val, image_size=image_size, is_train=False),
                batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                pin_memory=(device.type == "cuda"),
            )

    ffpp_val = load_manifest_rows(args.ffpp_manifest, "val", "ffpp")
    sbi_val = load_manifest_rows(args.sbi_manifest, "val", "sbi")
    print(f"Loaded val splits -> ffpp={len(ffpp_val)} | sbi={len(sbi_val)}")

    epoch_n = min(len(train_samples), args.epoch_samples)
    sampler = build_domain_balanced_sampler(train_samples, shares, epoch_n)
    train_loader = DataLoader(
        MultiSourceFaceDataset(train_samples, image_size=image_size, is_train=True),
        batch_size=args.batch_size, sampler=sampler,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )
    ffpp_val_loader = DataLoader(
        MultiSourceFaceDataset(ffpp_val, image_size=image_size, is_train=False),
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    sbi_val_loader = DataLoader(
        MultiSourceFaceDataset(sbi_val, image_size=image_size, is_train=False),
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = timm.create_model(model_name, pretrained=False, num_classes=1, drop_rate=0.2)
    model.load_state_dict(base_ckpt["model_state_dict"], strict=True)
    model.to(device)
    freeze_batchnorm(model)

    v2_fl, v2_fy = collect_logits(model, ffpp_val_loader, device, amp_dtype)
    v2_sl, v2_sy = collect_logits(model, sbi_val_loader, device, amp_dtype)
    v2_fm = compute_metrics(v2_fl, v2_fy)
    v2_sm = compute_metrics(v2_sl, v2_sy)
    print(f"\n[v2 baseline] val_ffpp={v2_fm}")
    print(f"[v2 baseline] val_sbi ={v2_sm}")
    if extra_val_loader is not None:
        v2_el, v2_ey = collect_logits(model, extra_val_loader, device, amp_dtype)
        print(f"[v2 baseline] val_ext ={compute_metrics(v2_el, v2_ey)}")
    print()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.1)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    best_score = -1e9
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_fm, best_sm = v2_fm, v2_sm
    history = [{"epoch": 0, "val_ffpp": v2_fm, "val_sbi": v2_sm}]

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        freeze_batchnorm(model)
        running_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [EffNetV2-S v4 SBI]")
        for images, labels in pbar:
            images = images.to(device, non_blocking=True)
            targets = labels.to(device, non_blocking=True).view(-1, 1)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = model(images)
                loss = criterion(logits, targets)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()

            running_loss += float(loss.item()) * images.size(0)
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        train_loss = running_loss / epoch_n

        fl, fy = collect_logits(model, ffpp_val_loader, device, amp_dtype)
        sl, sy = collect_logits(model, sbi_val_loader, device, amp_dtype)
        fm = compute_metrics(fl, fy)
        sm = compute_metrics(sl, sy)
        em = None
        if extra_val_loader is not None:
            el, ey = collect_logits(model, extra_val_loader, device, amp_dtype)
            em = compute_metrics(el, ey)

        ffpp_ok = (
            fm["roc_auc"] >= v2_fm["roc_auc"] - args.max_ffpp_auc_drop
            and fm["real_fpr"] <= v2_fm["real_fpr"] + args.max_ffpp_fpr_rise
        )
        sel = 0.45 * fm["roc_auc"] + 0.35 * sm["roc_auc"] - 0.10 * fm["real_fpr"] - 0.10 * sm["real_fpr"]
        elapsed = time.time() - t0
        print(
            f"\nEpoch {epoch}/{args.epochs} ({elapsed:.1f}s) | loss={train_loss:.4f} | ffpp_ok={ffpp_ok} | sel={sel:.4f}\n"
            f"  val_ffpp: {fm}\n"
            f"  val_sbi : {sm}"
            + (f"\n  val_ext : {em}" if em is not None else "")
        )
        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "ffpp_ok": ffpp_ok,
            "val_ffpp": fm,
            "val_sbi": sm,
            "val_ext": em,
            "sel": round(sel, 4),
        })

        if ffpp_ok and sel > best_score:
            best_score = sel
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_fm, best_sm = fm, sm

    if best_epoch == 0:
        print("\nWARNING: No epoch passed the val_ffpp guardrail - keeping v2 weights.")

    model.load_state_dict(best_state)
    model.to(device)
    fl, fy = collect_logits(model, ffpp_val_loader, device, amp_dtype)
    sl, sy = collect_logits(model, sbi_val_loader, device, amp_dtype)
    temp = fit_balanced_temperature([(fl, fy), (sl, sy)])

    print(f"\nSelected epoch: {best_epoch} | Fitted balanced temperature T = {temp:.4f}")
    print(f"  [val_ffpp T=1.00] {compute_metrics(fl, fy, temp=1.0)}")
    print(f"  [val_ffpp T={temp:.2f}] {compute_metrics(fl, fy, temp=temp)}")
    print(f"  [val_sbi  T=1.00] {compute_metrics(sl, sy, temp=1.0)}")
    print(f"  [val_sbi  T={temp:.2f}] {compute_metrics(sl, sy, temp=temp)}")

    os.makedirs(os.path.dirname(args.out_ckpt) or ".", exist_ok=True)
    torch.save({
        "model_name": model_name,
        "image_size": image_size,
        "epoch": best_epoch,
        "model_state_dict": best_state,
        "temperature": temp,
        "val_metrics": best_fm,
        "val_sbi_metrics": best_sm,
        "base_checkpoint": args.init_ckpt,
    }, args.out_ckpt)
    print(f"Saved checkpoint -> {args.out_ckpt}")

    with open(args.out_ckpt.replace("_best.pt", "_history.json"), "w", encoding="utf-8") as f:
        json.dump({"temperature": temp, "history": history}, f, indent=2)

    test_tf = transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    test_ds = FFPPDataset(args.ffpp_manifest, "test", test_tf, return_meta=True)
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )
    if device.type == "cuda":
        print("\n=== Unseen Identity-Grouped FF++ Test Videos (v4_sbi) ===")
        evaluate_test_by_method(model, test_loader, device, amp_dtype)

    if args.eval_photos:
        v2_model = timm.create_model(model_name, pretrained=False, num_classes=1)
        v2_model.load_state_dict(base_ckpt["model_state_dict"], strict=True)
        v2_model.to(device)
        eval_photos_compare(v2_model, model, temp, args.eval_photos, image_size, device)


if __name__ == "__main__":
    main()