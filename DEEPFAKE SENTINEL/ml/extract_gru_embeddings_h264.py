from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

# Allow importing backend modules cleanly
BACKEND_ROOT = Path(r"C:\Users\vivek\Desktop\DEEPFAKE\Deep-Fake-Sentinel-main\backend")
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.detectors.manager import inference_manager  # noqa: E402


FAKE_SUBDIRS = [
    "Deepfakes",
    "DeepFakeDetection",
    "Face2Face",
    "FaceShifter",
    "FaceSwap",
    "NeuralTextures",
]


def reencode_h264(src: Path, dst: Path, crf: int, max_width: int = 640) -> bool:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src),
        "-vf",
        f"scale='min({max_width},iw)':-2",
        "-c:v",
        "libx264",
        "-crf",
        str(crf),
        "-preset",
        "fast",
        "-an",
        str(dst),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return res.returncode == 0 and dst.exists() and dst.stat().st_size > 1024


def extract_source_id(video_path: Path, subset: str) -> str:
    """Best-effort source identity extraction for leak-free train/val splits."""
    stem = video_path.stem
    if subset == "original":
        return f"orig_{stem.split('_')[0]}"
    # FF++ manipulated clips are usually named <target>_<source>.mp4
    return stem.split("_")[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path(r"C:\Users\vivek\Desktop\DEEPFAKE\datasets\ffpp_c23_raw"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(r"C:\Users\vivek\Desktop\DEEPFAKE\ml\data\video_gru_embeddings_dual_v2"),
    )
    parser.add_argument("--num-frames", type=int, default=32)
    parser.add_argument("--h264-prob", type=float, default=0.5, help="Fraction of videos to H.264 re-encode")
    parser.add_argument("--limit-per-class", type=int, default=0, help="0 = process all videos")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    emb_dir = args.out_dir / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)
    meta_path = args.out_dir / "metadata.jsonl"

    # Collect video paths
    real_videos = sorted((args.raw_dir / "original").rglob("*.mp4"))
    fake_videos = []
    for sub in FAKE_SUBDIRS:
        sub_dir = args.raw_dir / sub
        if sub_dir.exists():
            fake_videos.extend([(p, sub) for p in sorted(sub_dir.rglob("*.mp4"))])

    if args.limit_per_class > 0:
        real_videos = rng.sample(real_videos, min(args.limit_per_class, len(real_videos)))
        fake_videos = rng.sample(fake_videos, min(args.limit_per_class, len(fake_videos)))

    items = [(p, "original", 0) for p in real_videos] + [(p, sub, 1) for p, sub in fake_videos]
    print(f"Found {len(real_videos)} real + {len(fake_videos)} fake = {len(items)} videos.")

    # Ensure GRU backbones are initialized once
    inference_manager._init_gru_backbones()

    saved = 0
    skipped = 0
    with tempfile.TemporaryDirectory() as tmpdir, meta_path.open("w", encoding="utf-8") as mf:
        tmp_dir = Path(tmpdir)
        for idx, (vid_path, subset, label) in enumerate(tqdm(items, desc="Extracting dual v2")):
            use_h264 = rng.random() < args.h264_prob
            crf = rng.randint(32, 38) if use_h264 else None
            target_path = vid_path

            if use_h264:
                tmp_vid = tmp_dir / f"{idx}.mp4"
                ok = reencode_h264(vid_path, tmp_vid, crf=crf, max_width=640)
                if not ok:
                    skipped += 1
                    continue
                target_path = tmp_vid

            emb: Optional[np.ndarray] = inference_manager._extract_v5_embeddings(
                target_path,
                num_frames=args.num_frames,
                min_face_ratio=0.25,
                min_face_frames=4,
            )

            if use_h264 and target_path.exists():
                target_path.unlink()

            if emb is None or emb.size == 0:
                skipped += 1
                continue

            out_name = f"{subset}_{vid_path.stem}{'_h264' if use_h264 else ''}.npy"
            out_npy = emb_dir / out_name
            np.save(out_npy, emb.astype(np.float16))

            record = {
                "file": out_name,
                "label": label,
                "subset": subset,
                "source_id": extract_source_id(vid_path, subset),
                "compressed": use_h264,
                "crf": crf,
                "num_frames": int(emb.shape[0]),
            }
            mf.write(json.dumps(record) + "\n")
            saved += 1

    print(f"Done! Saved: {saved} | Skipped (insufficient faces / error): {skipped}")
    print(f"Metadata written to: {meta_path}")


if __name__ == "__main__":
    main()
