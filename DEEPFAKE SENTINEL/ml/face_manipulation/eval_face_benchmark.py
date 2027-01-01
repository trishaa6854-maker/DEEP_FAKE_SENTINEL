import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from ml.face_manipulation.face_detector import MediaPipeFaceDetector
from ml.face_manipulation.train_face_detector import IMAGENET_MEAN, IMAGENET_STD

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class EvalCSVDataset(Dataset):
    def __init__(self, rows: list[dict], image_size: int = 256):
        self.rows = rows
        self.image_size = image_size
        self.tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        with Image.open(r["filepath"]) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            if rgb.size != (self.image_size, self.image_size):
                rgb = rgb.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        return self.tf(rgb), int(r["label"]), r.get("method", "unknown")


def load_rows(csv_path: str | None, split: str) -> list[dict]:
    if not csv_path or not Path(csv_path).exists():
        return []
    out: list[dict] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("split") == split and Path(row["filepath"]).exists():
                out.append(row)
    return out


def load_model(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_name = ckpt.get("model_name", "tf_efficientnetv2_s.in21k_ft_in1k")
    image_size = int(ckpt.get("image_size", 256))
    temp = max(0.05, float(ckpt.get("temperature", 1.0)))
    model = timm.create_model(model_name, pretrained=False, num_classes=1)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device).eval()
    return model, image_size, temp, model_name


@torch.no_grad()
def collect_logits(model, rows: list[dict], image_size: int, batch_size: int, num_workers: int, device: torch.device, amp_dtype, desc: str):
    ds = EvalCSVDataset(rows, image_size=image_size)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    use_amp = device.type == "cuda"
    logits_all, labels_all, methods_all = [], [], []
    for images, labels, methods in tqdm(loader, desc=desc, leave=False):
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(images).view(-1)
        logits_all.append(out.float().cpu())
        labels_all.extend(int(x) for x in labels)
        methods_all.extend(methods)
    return torch.cat(logits_all, dim=0), torch.tensor(labels_all, dtype=torch.float32), methods_all


def compute_summary(logits: torch.Tensor, labels: torch.Tensor, temp: float = 1.0) -> dict:
    scaled = logits / temp
    probs = torch.sigmoid(scaled).numpy()
    y = labels.numpy()
    nll = float(F.binary_cross_entropy_with_logits(scaled, labels).item())
    real_m, fake_m = y == 0, y == 1
    auc = float(roc_auc_score(y, probs)) if (real_m.any() and fake_m.any()) else float("nan")

    conf = np.where(probs >= 0.5, probs, 1.0 - probs)
    correct = ((probs >= 0.5).astype(np.float64) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, 16)
    ece = 0.0
    for b in range(15):
        mask = (conf >= edges[b]) & (conf <= edges[b + 1]) if b == 0 else (conf > edges[b]) & (conf <= edges[b + 1])
        if mask.any():
            ece += float((mask.sum() / len(y)) * abs(correct[mask].mean() - conf[mask].mean()))

    return {
        "n": int(len(y)),
        "auc": round(auc, 4),
        "nll": round(nll, 4),
        "ece": round(ece, 4),
        "fpr_50": round(float((probs[real_m] >= 0.50).mean()), 4) if real_m.any() else float("nan"),
        "rec_50": round(float((probs[fake_m] >= 0.50).mean()), 4) if fake_m.any() else float("nan"),
        "fpr_60": round(float((probs[real_m] >= 0.60).mean()), 4) if real_m.any() else float("nan"),
        "rec_60": round(float((probs[fake_m] >= 0.60).mean()), 4) if fake_m.any() else float("nan"),
    }


def per_method_breakdown(logits: torch.Tensor, labels: torch.Tensor, methods: list[str], temp: float, thr: float = 0.60) -> dict:
    probs = torch.sigmoid(logits / temp).numpy()
    y = labels.numpy()
    buckets: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for m, yt, yp in zip(methods, y, probs):
        buckets[m].append((int(yt), float(yp)))

    out = {}
    for m in sorted(buckets.keys()):
        pairs = buckets[m]
        correct = sum(1 for yt, yp in pairs if (1 if yp >= thr else 0) == yt)
        tag = "spec" if pairs[0][0] == 0 else "rec"
        out[m] = {"n": len(pairs), "metric": tag, "rate_60": round(correct / max(1, len(pairs)), 4)}
    return out


def band_label(score: float) -> str:
    if score >= 0.60:
        return "FLAG >=0.60"
    if score >= 0.35:
        return "GRAY 0.35-0.60"
    return "LOW  <0.35"


@torch.no_grad()
def eval_photos(models_info: list[tuple[str, torch.nn.Module, int, float]], photos_dir: str, device: torch.device) -> list[dict]:
    pdir = Path(photos_dir)
    if not pdir.exists():
        print(f"\n[eval_photos] Folder not found (skipping): {photos_dir}")
        return []
    photos = sorted(p for p in pdir.rglob("*") if p.suffix.lower() in IMG_EXTS)
    if not photos:
        print(f"\n[eval_photos] No images found in {photos_dir} (skipping).")
        return []

    det = MediaPipeFaceDetector(min_detection_confidence=0.5, margin=0.25)
    tfs = {
        sz: transforms.Compose([
            transforms.Resize((sz, sz), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
        for sz in {info[2] for info in models_info}
    }

    print(f"\n=== Real Phone Photos Check ({photos_dir}, {len(photos)} file(s)) ===")
    results = []
    try:
        for p in photos:
            try:
                with Image.open(p) as im:
                    rgb = ImageOps.exif_transpose(im).convert("RGB")
            except Exception as exc:
                print(f"  {p.name}: could not open ({exc})")
                continue

            faces = det.detect_and_crop(rgb)
            if not faces:
                print(f"  {p.name}: no face detected")
                results.append({"file": p.name, "faces": 0})
                continue

            largest = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            entry = {"file": p.name, "faces": len(faces), "det_conf": largest.confidence, "scores": {}}
            parts = []
            for label, mdl, sz, temp in models_info:
                x = tfs[sz](largest.crop.convert("RGB")).unsqueeze(0).to(device)
                logit = mdl(x).view(-1)
                raw = float(torch.sigmoid(logit).item())
                cal = float(torch.sigmoid(logit / temp).item())
                entry["scores"][label] = {"raw": round(raw, 4), "cal": round(cal, 4), "temp": round(temp, 4)}
                if abs(temp - 1.0) > 1e-3:
                    parts.append(f"{label}_raw={raw:.4f} | {label}_cal(T={temp:.2f})={cal:.4f} [{band_label(cal)}]")
                else:
                    parts.append(f"{label}={raw:.4f} [{band_label(raw)}]")
            print(f"  {p.name} (det={largest.confidence:.2f}): " + "  ||  ".join(parts))
            results.append(entry)
    finally:
        det.close()

    return results


def print_summary_line(tag: str, m: dict):
    print(
        f"  {tag:20s} | n={m['n']:5d} | AUC={m['auc']:.4f} | NLL={m['nll']:.4f} | ECE={m['ece']:.4f} "
        f"| FPR@0.5={m['fpr_50']:.4f} Rec@0.5={m['rec_50']:.4f} "
        f"| FPR@0.6={m['fpr_60']:.4f} Rec@0.6={m['rec_60']:.4f}"
    )


def main():
    ap = argparse.ArgumentParser(description="Unified side-by-side benchmark for Sentinel-Face checkpoints.")
    ap.add_argument("--v2-ckpt", default="ml/checkpoints/face_manipulation/effnetv2_s_ffpp_v2_best.pt")
    ap.add_argument("--cand-ckpt", default=None, help="Candidate checkpoint (e.g. effnetv2_s_ffpp_v4_sbi_wilddf_best.pt)")
    ap.add_argument("--ffpp-manifest", default="datasets/ffpp_c23_v2/metadata_grouped.csv")
    ap.add_argument("--wilddf-manifest", default="datasets/wilddeepfake_sub/metadata.csv")
    ap.add_argument("--cdfpp-manifest", default="datasets/celebdf_pp_eval/metadata.csv")
    ap.add_argument("--sbi-manifest", default="datasets/ffhq_sbi/metadata.csv")
    ap.add_argument("--eval-photos", default="")
    ap.add_argument("--only-photos", action="store_true", help="Skip dataset CSVs and score only --eval-photos")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--out-json", default="outputs/face_benchmark.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"Device: {device} | AMP: {amp_dtype if device.type == 'cuda' else 'fp32'}")

    models_info = []
    v2_model, v2_sz, v2_t, _ = load_model(args.v2_ckpt, device)
    models_info.append(("v2", v2_model, v2_sz, v2_t))
    print(f"Loaded v2   : {args.v2_ckpt} (size={v2_sz}, T={v2_t:.4f})")

    if args.cand_ckpt and Path(args.cand_ckpt).exists():
        c_model, c_sz, c_t, _ = load_model(args.cand_ckpt, device)
        models_info.append(("cand", c_model, c_sz, c_t))
        print(f"Loaded cand : {args.cand_ckpt} (size={c_sz}, T={c_t:.4f})")
    elif args.cand_ckpt:
        print(f"WARNING: Candidate checkpoint not found, scoring v2 only: {args.cand_ckpt}")

    report: dict = {"device": str(device), "splits": {}, "photos": []}

    if not args.only_photos:
        suites = [
            ("ffpp_test", args.ffpp_manifest, "test", True),
            ("wilddf_test", args.wilddf_manifest, "test", False),
            ("cdfpp_test", args.cdfpp_manifest, "test", True),
            ("sbi_val", args.sbi_manifest, "val", False),
        ]
        for s_name, csv_path, sp, show_methods in suites:
            rows = load_rows(csv_path, sp)
            if not rows:
                print(f"\n[{s_name}] Missing or empty (skipping): {csv_path} ({sp})")
                continue
            print(f"\n=== Benchmark: {s_name} ({len(rows)} crops) ===")
            split_out = {}
            for label, mdl, sz, temp in models_info:
                logits, labels, methods = collect_logits(
                    mdl, rows, sz, args.batch_size, args.num_workers, device, amp_dtype, f"{label}:{s_name}"
                )
                m_raw = compute_summary(logits, labels, temp=1.0)
                print_summary_line(f"{label} (T=1.00)", m_raw)
                split_out[f"{label}_raw"] = m_raw
                if abs(temp - 1.0) > 1e-3:
                    m_cal = compute_summary(logits, labels, temp=temp)
                    print_summary_line(f"{label} (T={temp:.2f})", m_cal)
                    split_out[f"{label}_cal"] = m_cal
                if show_methods:
                    use_t = temp if abs(temp - 1.0) > 1e-3 else 1.0
                    bd = per_method_breakdown(logits, labels, methods, temp=use_t, thr=0.60)
                    split_out[f"{label}_methods_60"] = bd
                    print(f"    Per-method ({label}, thr=0.60, T={use_t:.2f}):")
                    for meth, info in bd.items():
                        print(f"      {meth:28s} ({info['metric']:4s}): {info['rate_60']*100:5.1f}%  (n={info['n']})")
            report["splits"][s_name] = split_out

    if args.eval_photos:
        report["photos"] = eval_photos(models_info, args.eval_photos, device)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved benchmark report -> {out_path}")


if __name__ == "__main__":
    main()