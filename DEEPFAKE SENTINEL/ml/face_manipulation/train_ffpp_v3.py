import argparse
import csv
import json
import math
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
    set_seed,
)
from ml.face_manipulation.train_ffpp_effnet import FFPPDataset, evaluate_test_by_method

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def list_images(folder: str | None) -> list[Path]:
    if not folder:
        return []
    p = Path(folder)
    if not p.exists():
        return []
    return sorted(f for f in p.rglob("*") if f.suffix.lower() in IMG_EXTS)


def add_synthetic_eyewear(img_rgb: np.ndarray, rng=None, p: float = 0.28) -> np.ndarray:
    """Overlay tilted sunglasses or reflective optical frames across the eye band."""
    r = rng if rng is not None else random
    if r.random() > p:
        return img_rgb

    out = np.ascontiguousarray(img_rgb.copy())
    h, w = out.shape[:2]

    cx_face = w * r.uniform(0.47, 0.53)
    cy_face = h * r.uniform(0.36, 0.45)
    angle = r.uniform(-12.0, 12.0)
    rad = math.radians(angle)
    cos_a, sin_a = math.cos(rad), math.sin(rad)

    lens_w = w * r.uniform(0.18, 0.26)
    lens_h = h * r.uniform(0.11, 0.19)
    gap = w * r.uniform(0.02, 0.065)
    half_span = gap + lens_w * 0.5

    centers = [
        (cx_face - half_span * cos_a, cy_face - half_span * sin_a),
        (cx_face + half_span * cos_a, cy_face + half_span * sin_a),
    ]

    is_clear_glasses = r.random() < 0.20
    if is_clear_glasses:
        lens_color = (225, 232, 240)
        alpha = r.uniform(0.10, 0.26)
        frame_color = r.choice([(20, 20, 24), (75, 55, 40), (145, 130, 95), (30, 40, 65)])
    else:
        lens_color = r.choice([
            (10, 12, 16),      # dark neutral
            (18, 42, 30),      # dark green aviator
            (175, 135, 32),    # amber/gold mirror
            (190, 95, 55),     # warm sunset mirror
            (45, 62, 92),      # blue-gray tint
            (32, 22, 40),      # dark plum
        ])
        alpha = r.uniform(0.60, 0.96)
        frame_color = r.choice([
            (14, 14, 18),      # black
            (50, 36, 26),      # tortoiseshell/brown
            (215, 45, 135),    # bright pink/magenta rim
            (28, 52, 108),     # blue rim
            (160, 132, 52),    # gold metal
            (175, 35, 40),     # red rim
        ])

    shape = r.choice(["rect", "ellipse"])
    thickness = max(2, int(round(w * r.uniform(0.012, 0.032))))

    # 1. Lens fill blended over the eye region
    overlay = out.copy()
    polys = []
    for cx, cy in centers:
        if shape == "ellipse":
            cv2.ellipse(
                overlay,
                (int(round(cx)), int(round(cy))),
                (int(round(lens_w * 0.5)), int(round(lens_h * 0.5))),
                angle, 0, 360, lens_color, -1,
            )
        else:
            pts = cv2.boxPoints(((cx, cy), (lens_w, lens_h), angle))
            pts_i = np.round(pts).astype(np.int32)
            polys.append(pts_i)
            cv2.fillConvexPoly(overlay, pts_i, lens_color)

    out = cv2.addWeighted(overlay, alpha, out, 1.0 - alpha, 0)

    # 2. Specular glare / reflection patch (present on most sunglasses & glasses)
    if r.random() < 0.78:
        glare = out.copy()
        glare_color = r.choice([(245, 245, 250), (255, 235, 195), (210, 235, 255)])
        for cx, cy in centers:
            gx = int(round(cx + lens_w * r.uniform(-0.18, 0.22)))
            gy = int(round(cy + lens_h * r.uniform(-0.20, 0.14)))
            axes = (max(2, int(lens_w * r.uniform(0.14, 0.30))), max(2, int(lens_h * r.uniform(0.16, 0.32))))
            cv2.ellipse(glare, (gx, gy), axes, r.uniform(-40, 40), 0, 360, glare_color, -1)
        g_alpha = r.uniform(0.18, 0.52)
        out = cv2.addWeighted(glare, g_alpha, out, 1.0 - g_alpha, 0)

    # 3. Sharp outer rim + bridge bar (plus occasional double-bridge bar)
    for idx, (cx, cy) in enumerate(centers):
        if shape == "ellipse":
            cv2.ellipse(
                out,
                (int(round(cx)), int(round(cy))),
                (int(round(lens_w * 0.5)), int(round(lens_h * 0.5))),
                angle, 0, 360, frame_color, thickness,
            )
        else:
            cv2.polylines(out, [polys[idx]], True, frame_color, thickness)

    b1 = (int(round(cx_face - gap * cos_a)), int(round(cy_face - gap * sin_a)))
    b2 = (int(round(cx_face + gap * cos_a)), int(round(cy_face + gap * sin_a)))
    cv2.line(out, b1, b2, frame_color, max(2, thickness // 2))

    if r.random() < 0.35:
        top_off = lens_h * 0.42
        tb1 = (int(round(b1[0] + top_off * sin_a)), int(round(b1[1] - top_off * cos_a)))
        tb2 = (int(round(b2[0] + top_off * sin_a)), int(round(b2[1] - top_off * cos_a)))
        cv2.line(out, tb1, tb2, frame_color, max(2, thickness // 2))

    return out


def add_edge_or_forehead_occlusion(img_rgb: np.ndarray, rng=None, p: float = 0.12) -> np.ndarray:
    """Mild random occlusion at top forehead (bangs/hair) or side edge (hand/headphones)."""
    r = rng if rng is not None else random
    if r.random() > p:
        return img_rgb

    out = img_rgb.copy()
    h, w = out.shape[:2]
    color = r.choice([(20, 18, 22), (42, 30, 24), (165, 130, 110), (35, 35, 42)])
    mode = r.choice(["forehead", "left_edge", "right_edge"])
    if mode == "forehead":
        x1 = int(w * r.uniform(0.08, 0.30))
        x2 = int(w * r.uniform(0.65, 0.92))
        y2 = int(h * r.uniform(0.16, 0.28))
        cv2.rectangle(out, (x1, 0), (x2, y2), color, -1)
    elif mode == "left_edge":
        cv2.rectangle(out, (0, int(h * r.uniform(0.35, 0.65))), (int(w * r.uniform(0.10, 0.18)), h), color, -1)
    else:
        cv2.rectangle(out, (int(w * r.uniform(0.82, 0.90)), int(h * r.uniform(0.35, 0.65))), (w, h), color, -1)
    return out


def add_degradation(img_rgb: np.ndarray, rng=None, p: float = 0.45) -> np.ndarray:
    """Simulate WhatsApp/screenshot downscale, mild blur, and JPEG recompression."""
    r = rng if rng is not None else random
    if r.random() > p:
        return img_rgb

    out = img_rgb
    h, w = out.shape[:2]
    if r.random() < 0.40:
        scale = r.uniform(0.55, 0.90)
        nw, nh = max(32, int(w * scale)), max(32, int(h * scale))
        out = cv2.resize(out, (nw, nh), interpolation=cv2.INTER_AREA)
        out = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)

    if r.random() < 0.30:
        out = cv2.GaussianBlur(out, (3, 3), sigmaX=r.uniform(0.3, 1.0))

    if r.random() < 0.80:
        quality = r.randint(45, 95)
        bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if dec is not None:
                out = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
    return out


class AugmentedFFPPDataset(Dataset):
    """Reads FF++ metadata.csv plus optional pre-cropped extra real/fake folders."""

    def __init__(
        self,
        manifest_path: str,
        split: str,
        image_size: int = 256,
        mode: str = "train",  # "train", "val_clean", or "val_occluded"
        eyewear_p: float = 0.28,
        extra_real_dir: str | None = None,
        extra_fake_dir: str | None = None,
        seed: int = 42,
    ):
        self.samples: list[tuple[str, int, bool]] = []  # (path, label, is_hard)
        self.mode = mode
        self.eyewear_p = eyewear_p
        self.seed = seed

        with open(manifest_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["split"] == split:
                    self.samples.append((row["filepath"], int(row["label"]), False))

        if mode == "train":
            for p in list_images(extra_real_dir):
                self.samples.append((str(p), 0, True))
            for p in list_images(extra_fake_dir):
                self.samples.append((str(p), 1, True))

            self.tf = transforms.Compose([
                transforms.RandomResizedCrop(image_size, scale=(0.86, 1.0), ratio=(0.9, 1.1)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.16, hue=0.03),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        filepath, label, _ = self.samples[idx]
        with Image.open(filepath) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            arr = np.asarray(rgb)

        if self.mode == "train":
            arr = add_synthetic_eyewear(arr, p=self.eyewear_p)
            arr = add_edge_or_forehead_occlusion(arr, p=0.12)
            arr = add_degradation(arr, p=0.45)
        elif self.mode == "val_occluded":
            rng = random.Random(self.seed + idx)
            arr = add_synthetic_eyewear(arr, rng=rng, p=1.0)
            arr = add_degradation(arr, rng=rng, p=0.60)

        tensor = self.tf(Image.fromarray(arr))
        return tensor, torch.tensor(label, dtype=torch.float32)


def make_sampler_if_needed(samples: list[tuple[str, int, bool]], hard_share: float):
    has_hard = any(is_hard for _, _, is_hard in samples)
    if not has_hard:
        return None
    buckets = {"b0": [], "h0": [], "b1": [], "h1": []}
    for i, (_, lbl, is_h) in enumerate(samples):
        buckets[f"{'h' if is_h else 'b'}{lbl}"].append(i)
    weights = np.zeros(len(samples), dtype=np.float64)
    for lbl in (0, 1):
        b_idx, h_idx = buckets[f"b{lbl}"], buckets[f"h{lbl}"]
        if b_idx and h_idx:
            weights[b_idx] = (0.5 * (1.0 - hard_share)) / len(b_idx)
            weights[h_idx] = (0.5 * hard_share) / len(h_idx)
        elif b_idx:
            weights[b_idx] = 0.5 / len(b_idx)
        elif h_idx:
            weights[h_idx] = 0.5 / len(h_idx)
    return WeightedRandomSampler(weights.tolist(), num_samples=len(samples), replacement=True)


@torch.no_grad()
def collect_binary_logits(model: nn.Module, loader: DataLoader, device: torch.device, amp_dtype):
    model.eval()
    logits_all, labels_all = [], []
    use_amp = device.type == "cuda"
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(images).squeeze(1)
        logits_all.append(out.float().cpu())
        labels_all.append(labels.float().cpu())
    return torch.cat(logits_all, dim=0), torch.cat(labels_all, dim=0)


def fit_binary_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    log_t = nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_t], lr=0.05, max_iter=60)

    def closure():
        opt.zero_grad()
        t = log_t.exp().clamp(min=0.05, max=20.0)
        loss = F.binary_cross_entropy_with_logits(logits / t, labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().clamp(min=0.05, max=20.0).item())


def compute_metrics(logits: torch.Tensor, labels: torch.Tensor, temp: float = 1.0, thr: float = 0.5) -> dict:
    scaled = logits / temp
    probs = torch.sigmoid(scaled).numpy()
    y = labels.numpy()
    loss = float(F.binary_cross_entropy_with_logits(scaled, labels).item())
    real_m, fake_m = y == 0, y == 1
    auc = float(roc_auc_score(y, probs)) if (real_m.any() and fake_m.any()) else float("nan")
    real_fpr = float((probs[real_m] >= thr).mean()) if real_m.any() else float("nan")
    fake_rec = float((probs[fake_m] >= thr).mean()) if fake_m.any() else float("nan")

    # 15-bin Expected Calibration Error
    conf = np.where(probs >= 0.5, probs, 1.0 - probs)
    correct = ((probs >= 0.5).astype(np.float64) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, 16)
    ece = 0.0
    for b in range(15):
        mask = (conf >= edges[b]) & (conf <= edges[b + 1]) if b == 0 else (conf > edges[b]) & (conf <= edges[b + 1])
        if mask.any():
            ece += float((mask.sum() / len(y)) * abs(correct[mask].mean() - conf[mask].mean()))

    return {
        "loss": round(loss, 4),
        "roc_auc": round(auc, 4),
        "real_fpr": round(real_fpr, 4),
        "fake_recall": round(fake_rec, 4),
        "ece": round(ece, 4),
    }


@torch.no_grad()
def eval_uncropped_photos(
    model_v2: nn.Module,
    model_v3: nn.Module,
    temp_v3: float,
    photos_dir: str,
    image_size: int,
    device: torch.device,
):
    photos = list_images(photos_dir)
    if not photos:
        print(f"No images found in --eval-photos: {photos_dir}")
        return

    tf = transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    detector = MediaPipeFaceDetector(min_detection_confidence=0.5, margin=0.25)
    model_v2.eval()
    model_v3.eval()

    print("\n=== Uncropped Photo Check (v2 vs v3, MediaPipe margin=0.25) ===")
    for p in photos:
        with Image.open(p) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
        faces = detector.detect_and_crop(rgb)
        if not faces:
            print(f"  {p.name}: no face detected")
            continue
        crop = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])).crop
        x = tf(crop.convert("RGB")).unsqueeze(0).to(device)
        s2 = float(torch.sigmoid(model_v2(x)).item())
        s3_raw = float(torch.sigmoid(model_v3(x)).item())
        s3_cal = float(torch.sigmoid(model_v3(x) / temp_v3).item())
        print(f"  {p.name}: v2={s2:.4f} | v3_raw={s3_raw:.4f} | v3_cal(T={temp_v3:.2f})={s3_cal:.4f}")
    detector.close()


def main():
    cv2.setNumThreads(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="datasets/ffpp_c23_v2/metadata.csv")
    ap.add_argument("--init-ckpt", default="ml/checkpoints/face_manipulation/effnetv2_s_ffpp_v2_best.pt")
    ap.add_argument("--out-ckpt", default="ml/checkpoints/face_manipulation/effnetv2_s_ffpp_v3_best.pt")
    ap.add_argument("--extra-real-dir", default=None, help="Optional pre-cropped real hard negatives")
    ap.add_argument("--extra-fake-dir", default=None, help="Optional pre-cropped fake occluded faces / SBIs")
    ap.add_argument("--eval-photos", default=None, help="Optional folder of uncropped real test photos (eval only)")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--eyewear-p", type=float, default=0.28)
    ap.add_argument("--hard-share", type=float, default=0.15)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"Device: {device} | AMP dtype: {amp_dtype if device.type == 'cuda' else 'fp32'}")

    base_ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    model_name = base_ckpt.get("model_name", "tf_efficientnetv2_s.in21k_ft_in1k")
    image_size = int(base_ckpt.get("image_size", 256))
    print(f"Base ckpt: {args.init_ckpt} | model={model_name} | image_size={image_size}")

    model = timm.create_model(model_name, pretrained=False, num_classes=1, drop_rate=0.2)
    model.load_state_dict(base_ckpt["model_state_dict"], strict=True)
    model.to(device)

    train_ds = AugmentedFFPPDataset(
        args.manifest, "train", image_size=image_size, mode="train",
        eyewear_p=args.eyewear_p, extra_real_dir=args.extra_real_dir,
        extra_fake_dir=args.extra_fake_dir, seed=args.seed,
    )
    val_clean_ds = AugmentedFFPPDataset(args.manifest, "val", image_size=image_size, mode="val_clean", seed=args.seed)
    val_occ_ds = AugmentedFFPPDataset(args.manifest, "val", image_size=image_size, mode="val_occluded", seed=args.seed + 1000)

    sampler = make_sampler_if_needed(train_ds.samples, args.hard_share)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=(sampler is None), sampler=sampler,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )
    val_clean_loader = DataLoader(
        val_clean_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )
    val_occ_loader = DataLoader(
        val_occ_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )

    print(f"Train: {len(train_ds)} | Val (clean/occluded): {len(val_clean_ds)}")

    # Evaluate untouched v2 baseline on both clean and occluded val slices
    v2_clean_l, val_y = collect_binary_logits(model, val_clean_loader, device, amp_dtype)
    v2_occ_l, val_oy = collect_binary_logits(model, val_occ_loader, device, amp_dtype)
    v2_clean_m = compute_metrics(v2_clean_l, val_y)
    v2_occ_m = compute_metrics(v2_occ_l, val_oy)
    print(f"\n[v2 baseline] clean={v2_clean_m}")
    print(f"[v2 baseline] occl ={v2_occ_m}\n")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))
    eps = args.label_smoothing

    best_score = -1e9
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_clean_m, best_occ_m = v2_clean_m, v2_occ_m
    history = [{"epoch": 0, "val_clean": v2_clean_m, "val_occluded": v2_occ_m}]

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [FF++ v3 Fine-Tune]")
        for images, labels in pbar:
            images = images.to(device, non_blocking=True)
            targets = (labels.to(device, non_blocking=True).unsqueeze(1)) * (1.0 - eps) + 0.5 * eps

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = model(images)
                loss = criterion(logits, targets)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            running_loss += float(loss.item()) * images.size(0)
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        train_loss = running_loss / len(train_ds)

        cl_l, cl_y = collect_binary_logits(model, val_clean_loader, device, amp_dtype)
        oc_l, oc_y = collect_binary_logits(model, val_occ_loader, device, amp_dtype)
        cm = compute_metrics(cl_l, cl_y)
        om = compute_metrics(oc_l, oc_y)
        elapsed = time.time() - t0

        sel = 0.45 * cm["roc_auc"] + 0.55 * om["roc_auc"] - 0.25 * om["real_fpr"] + 0.10 * om["fake_recall"]
        print(
            f"\nEpoch {epoch}/{args.epochs} ({elapsed:.1f}s) | loss={train_loss:.4f} | sel={sel:.4f}\n"
            f"  clean: {cm}\n"
            f"  occl : {om}"
        )
        history.append({"epoch": epoch, "train_loss": round(train_loss, 4), "val_clean": cm, "val_occluded": om, "sel": round(sel, 4)})

        if sel > best_score:
            best_score = sel
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_clean_m, best_occ_m = cm, om

    # Restore best epoch and fit temperature on a balanced clean + occluded val mix
    model.load_state_dict(best_state)
    model.to(device)
    cl_l, cl_y = collect_binary_logits(model, val_clean_loader, device, amp_dtype)
    oc_l, oc_y = collect_binary_logits(model, val_occ_loader, device, amp_dtype)
    temp = fit_binary_temperature(torch.cat([cl_l, oc_l]), torch.cat([cl_y, oc_y]))

    print(f"\nBest epoch: {best_epoch} | Fitted binary temperature T = {temp:.4f}")
    print(f"  [v3 clean T=1.00] {compute_metrics(cl_l, cl_y, temp=1.0)}")
    print(f"  [v3 clean T={temp:.2f}] {compute_metrics(cl_l, cl_y, temp=temp)}")
    print(f"  [v3 occl  T=1.00] {compute_metrics(oc_l, oc_y, temp=1.0)}")
    print(f"  [v3 occl  T={temp:.2f}] {compute_metrics(oc_l, oc_y, temp=temp)}")

    os.makedirs(os.path.dirname(args.out_ckpt), exist_ok=True)
    torch.save({
        "model_name": model_name,
        "image_size": image_size,
        "epoch": best_epoch,
        "model_state_dict": best_state,
        "temperature": temp,
        "val_metrics": best_clean_m,
        "val_occluded_metrics": best_occ_m,
        "base_checkpoint": args.init_ckpt,
    }, args.out_ckpt)
    print(f"Saved checkpoint -> {args.out_ckpt}")

    hist_path = args.out_ckpt.replace("_best.pt", "_history.json")
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump({"temperature": temp, "history": history}, f, indent=2)

    # Evaluate unseen FF++ test videos by manipulation method
    test_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    test_ds = FFPPDataset(args.manifest, "test", test_tf, return_meta=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    if device.type == "cuda":
        print("\n=== FF++ Unseen Test Videos (v3) ===")
        evaluate_test_by_method(model, test_loader, device, amp_dtype)

    if args.eval_photos:
        v2_model = timm.create_model(model_name, pretrained=False, num_classes=1)
        v2_model.load_state_dict(base_ckpt["model_state_dict"], strict=True)
        v2_model.to(device)
        eval_uncropped_photos(v2_model, model, temp, args.eval_photos, image_size, device)


if __name__ == "__main__":
    main()
