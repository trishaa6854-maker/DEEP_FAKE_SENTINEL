from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

_FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def crop_face_rgb(bgr_frame: np.ndarray, pad: float = 0.25) -> Image.Image:
    """Crop the largest face with padding; fall back to center square crop."""
    h, w = bgr_frame.shape[:2]
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    faces = _FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    if len(faces) > 0:
        x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
        dx, dy = int(fw * pad), int(fh * pad)
        x1, y1 = max(0, x - dx), max(0, y - dy)
        x2, y2 = min(w, x + fw + dx), min(h, y + fh + dy)
        crop = bgr_frame[y1:y2, x1:x2]
    else:
        side = min(h, w)
        y1, x1 = (h - side) // 2, (w - side) // 2
        crop = bgr_frame[y1 : y1 + side, x1 : x1 + side]

    return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))


def load_v5_backbone(ckpt_path: Path, device: str) -> tuple[nn.Module, int, int]:
    """Load timm EfficientNetV2 backbone from v5_sbi checkpoint (classifier removed)."""
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model_name = ckpt.get("model_name", "tf_efficientnetv2_s") if isinstance(ckpt, dict) else "tf_efficientnetv2_s"
    img_size = int(ckpt.get("image_size", 256)) if isinstance(ckpt, dict) else 256

    state = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt if isinstance(ckpt, dict) else ckpt
    clean_state = {
        k.replace("module.", ""): v
        for k, v in state.items()
        if not k.replace("module.", "").startswith("classifier")
    }

    model = timm.create_model(model_name, pretrained=False, num_classes=0)
    missing, unexpected = model.load_state_dict(clean_state, strict=False)
    feat_dim = int(model.num_features)

    print(
        f"[v5_sbi] Loaded {model_name} from {ckpt_path.name} "
        f"(img_size={img_size}, feat_dim={feat_dim}, missing={len(missing)}, unexpected={len(unexpected)})"
    )
    model.to(device).eval()
    return model, feat_dim, img_size


def load_clip_backbone(ckpt_path: Path, device: str) -> tuple[nn.Module, transforms.Compose, int]:
    """Load local CLIP ViT-B/16 visual encoder for full-frame 512-dim scene embeddings."""
    if not ckpt_path.exists():
        raise FileNotFoundError(f"CLIP checkpoint not found: {ckpt_path}")

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt if isinstance(ckpt, dict) else ckpt

    # Strip common prefixes so visual encoder weights match
    visual_state = {}
    for k, v in state.items():
        kc = k.replace("module.", "")
        for prefix in ("clip.visual.", "visual.", "backbone.visual.", "image_encoder."):
            if kc.startswith(prefix):
                visual_state[kc[len(prefix):]] = v
                break

    model = timm.create_model("vit_base_patch16_clip_224.openai", pretrained=False, num_classes=0)
    if visual_state:
        missing, unexpected = model.load_state_dict(visual_state, strict=False)
        print(f"[CLIP] Loaded visual weights from {ckpt_path.name} (missing={len(missing)}, unexpected={len(unexpected)})")
    else:
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"[CLIP] Loaded raw state_dict from {ckpt_path.name} (missing={len(missing)}, unexpected={len(unexpected)})")

    feat_dim = int(model.num_features)
    model.to(device).eval()
    clip_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711]),
    ])
    return model, clip_tf, feat_dim


def sample_frames_dual(video_path: Path, num_frames: int = 32) -> tuple[list[Image.Image], list[Image.Image]]:
    """Return (face_crops, full_frames) sampled evenly across the video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [], []

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return [], []

    indices = np.linspace(0, max(total - 1, 0), num=min(num_frames, total), dtype=int)
    face_crops: list[Image.Image] = []
    full_frames: list[Image.Image] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            continue
        face_crops.append(crop_face_rgb(frame, pad=0.25))
        full_frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    cap.release()
    return face_crops, full_frames


@torch.inference_mode()
def extract_video_embeddings(
    v5_model: nn.Module,
    v5_tf: transforms.Compose,
    clip_model: nn.Module | None,
    clip_tf: transforms.Compose | None,
    video_path: Path,
    device: str,
    num_frames: int = 32,
) -> np.ndarray | None:
    face_crops, full_frames = sample_frames_dual(video_path, num_frames=num_frames)
    if not face_crops:
        return None

    face_batch = torch.stack([v5_tf(img) for img in face_crops]).to(device)
    v5_feats = v5_model(face_batch).cpu().numpy().astype(np.float32)  # [T, 1280]

    if clip_model is not None and clip_tf is not None:
        scene_batch = torch.stack([clip_tf(img) for img in full_frames]).to(device)
        clip_feats = clip_model(scene_batch).cpu().numpy().astype(np.float32)  # [T, D_clip]
        return np.concatenate([v5_feats, clip_feats], axis=1)  # [T, 1280 + D_clip]

    return v5_feats


def extract_source_id(video_stem: str) -> str:
    """Group FF++ videos like '000' and '000_003' by primary source ID '000'."""
    return video_stem.split("_")[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract dual-backbone (face v5_sbi + full CLIP) embeddings for VideoGRU.")
    parser.add_argument("--real-dirs", type=Path, nargs="+", required=True, help="One or more folders of real videos")
    parser.add_argument("--fake-dirs", type=Path, nargs="+", required=True, help="One or more folders of fake videos")
    parser.add_argument(
        "--v5-ckpt",
        type=Path,
        default=Path(r"C:\Users\vivek\Desktop\DEEPFAKE\ml\checkpoints\face_manipulation\effnetv2_s_ffpp_v5_sbi_best_bal_acc.pt"),
    )
    parser.add_argument(
        "--clip-ckpt",
        type=Path,
        default=Path(r"C:\Users\vivek\Desktop\DEEPFAKE\ml\checkpoints\image_detection\clip_vit_b16_v2_best.pt"),
    )
    parser.add_argument("--no-clip", action="store_true", help="Disable CLIP branch (face-only v5_sbi)")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(r"C:\Users\vivek\Desktop\DEEPFAKE\ml\data\video_gru_embeddings_dual"),
    )
    parser.add_argument("--num-frames", type=int, default=32)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    v5_model, v5_dim, img_size = load_v5_backbone(args.v5_ckpt, device)
    v5_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    clip_model = clip_tf = None
    total_dim = v5_dim
    if not args.no_clip:
        clip_model, clip_tf, clip_dim = load_clip_backbone(args.clip_ckpt, device)
        total_dim += clip_dim

    print(f"Device: {device} | Total Embedding Dim: {total_dim} | Frames/Video: {args.num_frames}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    manifest: list[dict] = []

    groups = [(0, d) for d in args.real_dirs] + [(1, d) for d in args.fake_dirs]
    idx_global = 0
    for label, folder in groups:
        if not folder.exists():
            print(f"[WARN] Folder not found: {folder}")
            continue
        videos = sorted(p for p in folder.rglob("*") if p.suffix.lower() in exts)
        print(f"Processing {len(videos)} videos from {folder} (label={label})...")
        for vp in videos:
            emb = extract_video_embeddings(
                v5_model, v5_tf, clip_model, clip_tf, vp, device, num_frames=args.num_frames
            )
            if emb is None:
                print(f"  [SKIP] Could not read frames: {vp.name}")
                continue
            out_name = f"lbl{label}_{folder.name}_{idx_global:05d}_{vp.stem}.npy"
            np.save(str(args.out_dir / out_name), emb)
            manifest.append({
                "file": out_name,
                "label": label,
                "folder": folder.name,
                "source_id": extract_source_id(vp.stem),
                "num_frames": int(emb.shape[0]),
                "dim": int(emb.shape[1]),
            })
            idx_global += 1

    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Done! Saved {len(manifest)} embeddings (dim={total_dim}) and manifest to {args.out_dir}")


if __name__ == "__main__":
    main()
