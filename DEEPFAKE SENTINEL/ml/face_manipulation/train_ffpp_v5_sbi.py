import argparse
import csv
import io
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageFilter
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms


# -----------------------------
# Reproducibility
# -----------------------------
def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -----------------------------
# Webcam-Grade Augmentations
# -----------------------------
class RandomJPEGCompression:
    def __init__(self, quality_range: Tuple[int, int] = (35, 95), p: float = 0.5):
        self.quality_range = quality_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        q = random.randint(*self.quality_range)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class RandomMotionBlur:
    def __init__(self, radius_range: Tuple[float, float] = (0.5, 2.2), p: float = 0.35):
        self.radius_range = radius_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        radius = random.uniform(*self.radius_range)
        return img.filter(ImageFilter.GaussianBlur(radius=radius))


class RandomGaussianNoise:
    def __init__(self, std_range: Tuple[float, float] = (0.01, 0.045), p: float = 0.35):
        self.std_range = std_range
        self.p = p

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return tensor
        std = random.uniform(*self.std_range)
        noise = torch.randn_like(tensor) * std
        return torch.clamp(tensor + noise, 0.0, 1.0)


def build_transforms(image_size: int = 256):
    train_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.04),
        RandomMotionBlur(radius_range=(0.5, 2.2), p=0.35),
        RandomJPEGCompression(quality_range=(35, 95), p=0.5),
        transforms.ToTensor(),
        RandomGaussianNoise(std_range=(0.01, 0.045), p=0.35),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.12), ratio=(0.3, 3.3), value="random"),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    eval_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train_tf, eval_tf


# -----------------------------
# Dataset Loader
# -----------------------------
def _resolve_path(raw_path: str, csv_dir: Path) -> str:
    p = raw_path.strip().replace("\\", "/")
    # Safeguard in case Colab prefix is still present in metadata.csv
    if p.startswith("/content/wilddeepfake_full/"):
        rel = p[len("/content/wilddeepfake_full/"):]
        return str((csv_dir / rel).resolve())
    path_obj = Path(p)
    if path_obj.is_absolute():
        return str(path_obj)
    # Handle paths relative to project root (e.g., "datasets/ffpp_c23_v3_full/images/...")
    if path_obj.exists():
        return str(path_obj.resolve())
    # Fallback: relative to the CSV's own folder
    return str((csv_dir / path_obj).resolve())


def load_metadata_rows(csv_paths: List[str], split: str) -> List[Tuple[str, int, str]]:
    rows: List[Tuple[str, int, str]] = []
    for csv_path in csv_paths:
        if not csv_path:
            continue
        p = Path(csv_path)
        if not p.exists():
            print(f"[WARN] Metadata CSV not found, skipping: {p}")
            continue
        csv_dir = p.parent
        count_for_csv = 0
        with p.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                row_split = (r.get("split") or "").strip().lower()
                if row_split != split:
                    continue
                fp_raw = r.get("filepath") or r.get("path") or ""
                if not fp_raw:
                    continue
                label = int(r["label"])
                method = (r.get("method") or "unknown").strip()
                resolved = _resolve_path(fp_raw, csv_dir)
                rows.append((resolved, label, method))
                count_for_csv += 1
        print(f"  Loaded {count_for_csv:6d} [{split:5s}] rows from {p}")
    return rows


class DeepfakeCropDataset(Dataset):
    def __init__(self, rows: List[Tuple[str, int, str]], transform=None):
        self.rows = rows
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        fp, label, _ = self.rows[idx]
        with Image.open(fp) as img:
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.float32)


# -----------------------------
# Model & BatchNorm Freezing
# -----------------------------
def build_model(model_name: str = "tf_efficientnetv2_s", dropout: float = 0.3) -> nn.Module:
    return timm.create_model(model_name, pretrained=False, num_classes=1, drop_rate=dropout)


def load_v4_checkpoint(ckpt_path: str, device: torch.device, dropout: float = 0.3) -> Tuple[nn.Module, str, int]:
    ckpt = torch.load(ckpt_path, map_location=device)
    model_name = ckpt.get("model_name", "tf_efficientnetv2_s")
    image_size = int(ckpt.get("image_size", 256))
    model = build_model(model_name=model_name, dropout=dropout).to(device)
    state_dict = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(
        f"Loaded checkpoint: {ckpt_path} | arch={model_name} | "
        f"image_size={image_size} | missing={len(missing)} | unexpected={len(unexpected)}"
    )
    return model, model_name, image_size


def freeze_batchnorm(model: nn.Module) -> None:
    """Keep BatchNorm running mean/var and affine params frozen during fine-tuning."""
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)):
            m.eval()
            if m.weight is not None:
                m.weight.requires_grad = False
            if m.bias is not None:
                m.bias.requires_grad = False


# -----------------------------
# Metrics & Temperature Scaling
# -----------------------------
def compute_binary_metrics(logits: np.ndarray, labels: np.ndarray, temp: float = 1.0) -> Dict[str, float]:
    scaled = logits / max(temp, 1e-4)
    probs = 1.0 / (1.0 + np.exp(-np.clip(scaled, -30, 30)))
    preds = (probs >= 0.5).astype(np.int64)
    y = labels.astype(np.int64)

    acc = float((preds == y).mean())
    tp = int(((preds == 1) & (y == 1)).sum())
    tn = int(((preds == 0) & (y == 0)).sum())
    fp = int(((preds == 1) & (y == 0)).sum())
    fn = int(((preds == 0) & (y == 1)).sum())
    recall_fake = tp / max(tp + fn, 1)
    recall_real = tn / max(tn + fp, 1)
    bal_acc = 0.5 * (recall_fake + recall_real)

    # Pure-numpy ROC AUC
    order = np.argsort(probs)
    y_sorted = y[order]
    n_pos = int(y_sorted.sum())
    n_neg = len(y_sorted) - n_pos
    if n_pos == 0 or n_neg == 0:
        auc = 0.5
    else:
        ranks = np.arange(1, len(y_sorted) + 1, dtype=np.float64)
        auc = float((ranks[y_sorted == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

    return {
        "acc": acc,
        "bal_acc": bal_acc,
        "auc": auc,
        "recall_fake": recall_fake,
        "recall_real": recall_real,
    }


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    logits_t = torch.tensor(logits, dtype=torch.float32)
    labels_t = torch.tensor(labels, dtype=torch.float32)
    log_temp = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_temp], lr=0.05, max_iter=50)

    def closure():
        opt.zero_grad()
        temp = torch.exp(log_temp).clamp(0.1, 10.0)
        loss = F.binary_cross_entropy_with_logits(logits_t / temp, labels_t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_temp).clamp(0.1, 10.0).item())


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    total_loss = 0.0
    n_samples = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x).squeeze(1)
        loss = F.binary_cross_entropy_with_logits(logits, y)
        bs = y.size(0)
        total_loss += loss.item() * bs
        n_samples += bs
        all_logits.append(logits.cpu().numpy())
        all_labels.append(y.cpu().numpy())

    logits_np = np.concatenate(all_logits)
    labels_np = np.concatenate(all_labels)
    metrics = compute_binary_metrics(logits_np, labels_np)
    metrics["loss"] = total_loss / max(n_samples, 1)
    return metrics, logits_np, labels_np


# -----------------------------
# Training Loop
# -----------------------------
def main():
    parser = argparse.ArgumentParser(description="Train EfficientNetV2-S v5_sbi with WildDeepfake + FF++ + FFHQ-SBI")
    parser.add_argument(
        "--wilddf-csv",
        type=str,
        default=r"C:\Users\vivek\Desktop\DEEPFAKE\data\wilddeepfake_full\metadata.csv",
    )
    parser.add_argument(
        "--ffpp-csv",
        type=str,
        default=r"C:\Users\vivek\Desktop\DEEPFAKE\datasets\ffpp_c23_v3_full\metadata.csv",
    )
    parser.add_argument(
        "--sbi-csv",
        type=str,
        default=r"C:\Users\vivek\Desktop\DEEPFAKE\datasets\ffhq_sbi\metadata.csv",
    )
    parser.add_argument(
        "--init-ckpt",
        type=str,
        default=r"C:\Users\vivek\Desktop\DEEPFAKE\ml\checkpoints\face_manipulation\effnetv2_s_ffpp_v4_sbi_best.pt",
    )
    parser.add_argument(
        "--out-ckpt",
        type=str,
        default=r"C:\Users\vivek\Desktop\DEEPFAKE\ml\checkpoints\face_manipulation\effnetv2_s_ffpp_v5_sbi_best.pt",
    )
    parser.add_argument("--image-size", type=int, default=0, help="0 = use image_size from v4 checkpoint")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if not Path(args.init_ckpt).exists():
        raise FileNotFoundError(f"v4 checkpoint not found: {args.init_ckpt}")

    model, model_name, ckpt_image_size = load_v4_checkpoint(args.init_ckpt, device, dropout=0.3)
    image_size = args.image_size if args.image_size > 0 else ckpt_image_size
    freeze_batchnorm(model)

    csv_list = [args.wilddf_csv, args.ffpp_csv, args.sbi_csv]
    print("\nLoading datasets...")
    train_rows = load_metadata_rows(csv_list, "train")
    val_rows = load_metadata_rows(csv_list, "val")
    test_rows = load_metadata_rows(csv_list, "test")

    if not train_rows or not val_rows:
        raise RuntimeError("Train or val split is empty. Check your --wilddf-csv / --ffpp-csv / --sbi-csv paths.")

    train_tf, eval_tf = build_transforms(image_size)
    train_ds = DeepfakeCropDataset(train_rows, transform=train_tf)
    val_ds = DeepfakeCropDataset(val_rows, transform=eval_tf)
    test_ds = DeepfakeCropDataset(test_rows, transform=eval_tf) if test_rows else None

    # Class-balanced sampler for train
    labels = np.array([r[1] for r in train_rows], dtype=np.int64)
    class_counts = np.bincount(labels, minlength=2)
    class_weights = 1.0 / np.maximum(class_counts, 1)
    sample_weights = class_weights[labels]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = (
        DataLoader(
            test_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )
        if test_ds
        else None
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    out_path = Path(args.out_ckpt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_acc_ckpt = out_path.with_name(out_path.stem + "_best_bal_acc.pt")
    last_ckpt = out_path.with_name(out_path.stem + "_last.pt")

    best_auc = -1.0
    best_bal_acc = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        freeze_batchnorm(model)  # Re-enforce eval mode on BN layers every epoch

        running_loss = 0.0
        seen = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            y_smooth = y * (1.0 - args.label_smoothing) + 0.5 * args.label_smoothing

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x).squeeze(1)
                loss = F.binary_cross_entropy_with_logits(logits, y_smooth)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * y.size(0)
            seen += y.size(0)

        scheduler.step()
        train_loss = running_loss / max(seen, 1)
        val_metrics, val_logits, val_labels = evaluate(model, val_loader, device)

        print(
            f"[Epoch {epoch:02d}/{args.epochs}] "
            f"train_loss={train_loss:.4f} | val_loss={val_metrics['loss']:.4f} | "
            f"val_auc={val_metrics['auc']:.4f} | val_bal_acc={val_metrics['bal_acc']:.4f} | "
            f"R_real={val_metrics['recall_real']:.3f} R_fake={val_metrics['recall_fake']:.3f}",
            flush=True,
        )

        epoch_temp = fit_temperature(val_logits, val_labels)
        payload = {
            "model_name": model_name,
            "image_size": image_size,
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "temperature": epoch_temp,
            "val_metrics": val_metrics,
            "base_checkpoint": args.init_ckpt,
        }

        # Always keep the latest epoch
        torch.save(payload, last_ckpt)

        if val_metrics["auc"] > best_auc:
            best_auc = val_metrics["auc"]
            torch.save(payload, out_path)
            print(f"  -> Saved BEST AUC ({out_path.name}) | T={epoch_temp:.3f}", flush=True)

        if val_metrics["bal_acc"] > best_bal_acc:
            best_bal_acc = val_metrics["bal_acc"]
            torch.save(payload, best_acc_ckpt)
            print(f"  -> Saved BEST BAL_ACC ({best_acc_ckpt.name}) | T={epoch_temp:.3f}", flush=True)

    if test_loader is not None:
        print("\nEvaluating saved checkpoints on test split...")
        for label, ckpt_file in [("BEST_AUC", out_path), ("BEST_BAL_ACC", best_acc_ckpt), ("LAST", last_ckpt)]:
            if not ckpt_file.exists():
                continue
            ck = torch.load(ckpt_file, map_location=device)
            model.load_state_dict(ck["model_state_dict"])
            t_val = ck.get("temperature", 1.0)
            test_metrics, test_logits, test_labels = evaluate(model, test_loader, device)
            cal_metrics = compute_binary_metrics(test_logits, test_labels, temp=t_val)
            print(
                f"[TEST {label:12s}] ep={ck['epoch']} | auc={test_metrics['auc']:.4f} | "
                f"bal_acc={cal_metrics['bal_acc']:.4f} | "
                f"R_real={cal_metrics['recall_real']:.3f} R_fake={cal_metrics['recall_fake']:.3f} | T={t_val:.3f}"
            )


if __name__ == "__main__":
    main()
