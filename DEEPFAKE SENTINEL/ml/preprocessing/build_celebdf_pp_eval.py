import argparse
import csv
import io
import json
import os
import random
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image, ImageOps
from tqdm import tqdm

from ml.face_manipulation.face_detector import MediaPipeFaceDetector


def sanitize(text: str, max_len: int = 48) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("_")
    return (cleaned[:max_len] or "item")


def parse_label_map(schema) -> dict[int, str]:
    meta = schema.metadata or {}
    raw_hf = meta.get(b"huggingface")
    if raw_hf:
        try:
            info = json.loads(raw_hf.decode("utf-8"))
            names = info.get("info", {}).get("features", {}).get("label", {}).get("names")
            if isinstance(names, list) and names:
                return {i: str(n).strip().lower() for i, n in enumerate(names)}
        except Exception:
            pass
    return {0: "real", 1: "fs", 2: "fr", 3: "efs", 4: "fe"}


def classify_label(raw_label, label_map: dict[int, str]) -> str | None:
    if isinstance(raw_label, str):
        name = raw_label.strip().lower()
    else:
        try:
            name = label_map.get(int(raw_label), "")
        except (TypeError, ValueError):
            return None

    if "real" in name:
        return "real"
    if name in ("fs", "faceswap", "face_swap") or "swap" in name:
        return "fs"
    if name in ("fr", "facereenact", "face_reenact") or "reenact" in name:
        return "fr"
    return None


def decode_image_field(img_field) -> tuple[Image.Image | None, str]:
    raw_bytes = None
    raw_path = ""
    if isinstance(img_field, dict):
        raw_bytes = img_field.get("bytes")
        raw_path = str(img_field.get("path") or "")
    elif isinstance(img_field, (bytes, bytearray)):
        raw_bytes = bytes(img_field)

    if not raw_bytes:
        return None, raw_path
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            return ImageOps.exif_transpose(im).convert("RGB"), raw_path
    except Exception:
        return None, raw_path


def parse_path_meta(raw_path: str, cls_name: str, shard_idx: int) -> tuple[str, str]:
    norm = raw_path.replace("\\", "/")
    parts = [p for p in norm.split("/") if p]
    if len(parts) >= 2:
        video_id = sanitize(parts[-2], 40)
    else:
        video_id = f"shard{shard_idx}"

    sub_method = ""
    if cls_name != "real" and len(parts) >= 3:
        candidate = sanitize(parts[-3], 32)
        if candidate.lower() not in ("test", "val", "validation", "train", "fake", "fs", "fr"):
            sub_method = candidate

    if cls_name == "real":
        method = "cdfpp_real"
    elif sub_method:
        method = f"cdfpp_{cls_name}_{sub_method}"
    else:
        method = f"cdfpp_{cls_name}"
    return method, video_id


def main():
    ap = argparse.ArgumentParser(description="Build balanced eval-only slice from gated kd13/celeb-df-pp test shards.")
    ap.add_argument("--repo-id", default="kd13/celeb-df-pp")
    ap.add_argument("--out-dir", default="datasets/celebdf_pp_eval")
    ap.add_argument("--real-target", type=int, default=1000)
    ap.add_argument("--fs-target", type=int, default=500, help="FaceSwap fake quota")
    ap.add_argument("--fr-target", type=int, default=500, help="FaceReenact fake quota")
    ap.add_argument("--max-per-video", type=int, default=10)
    ap.add_argument("--max-shards", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--image-size", type=int, default=256)
    ap.add_argument("--jpeg-quality", type=int, default=94)
    ap.add_argument("--use-mediapipe", action="store_true", help="Crop largest face first if shards contain full frames")
    ap.add_argument("--previews", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    img_dir = out_dir / "images"
    prev_dir = out_dir / "preview"
    img_dir.mkdir(parents=True, exist_ok=True)
    prev_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "metadata.csv"

    print(f"Listing Parquet shards in {args.repo_id}...")
    api = HfApi()
    try:
        all_files = api.list_repo_files(repo_id=args.repo_id, repo_type="dataset")
    except Exception as exc:
        msg = str(exc)
        if "gated" in type(exc).__name__.lower() or "401" in msg or "403" in msg:
            raise SystemExit(
                f"Access denied to gated repo {args.repo_id}.\n"
                "1. Accept the terms at https://huggingface.co/datasets/kd13/celeb-df-pp\n"
                "2. Log in with your HF token: hf auth login  (or set HF_TOKEN env var)\n"
                f"Original error: {exc}"
            ) from exc
        raise

    test_shards = sorted(
        f for f in all_files
        if f.endswith(".parquet") and ("/test-" in f or f.startswith("test-") or "/test/" in f)
    )
    if not test_shards:
        sample_files = [f for f in all_files if f.endswith(".parquet")][:10]
        raise SystemExit(f"No test Parquet shards found in {args.repo_id}. Sample parquet files: {sample_files}")

    rng.shuffle(test_shards)
    selected_shards = test_shards[: args.max_shards]
    print(f"Found {len(test_shards)} test shards -> scanning up to {len(selected_shards)}")

    quotas = {"real": args.real_target, "fs": args.fs_target, "fr": args.fr_target}
    counts = {"real": 0, "fs": 0, "fr": 0}
    video_counts: Counter[tuple[str, str]] = Counter()
    seen_raw_labels: Counter[str] = Counter()
    sample_sizes: list[tuple[int, int]] = []
    rows: list[list] = []
    previews_saved = 0
    schema_printed = False
    tmp_dir = tempfile.mkdtemp(prefix="cdfpp_")

    detector = MediaPipeFaceDetector(min_detection_confidence=0.5, margin=0.25) if args.use_mediapipe else None
    total_target = sum(quotas.values())
    pbar = tqdm(total=total_target, desc="Building Celeb-DF++ eval slice")

    try:
        for shard_idx, repo_file in enumerate(selected_shards):
            if all(counts[k] >= quotas[k] for k in quotas):
                break
            try:
                local_pq = hf_hub_download(
                    repo_id=args.repo_id,
                    filename=repo_file,
                    repo_type="dataset",
                    local_dir=tmp_dir,
                )
            except Exception as exc:
                msg = str(exc)
                if "gated" in type(exc).__name__.lower() or "401" in msg or "403" in msg:
                    raise SystemExit(
                        f"Gated download blocked for {repo_file}. Accept terms on HF and run `hf auth login`.\n"
                        f"Error: {exc}"
                    ) from exc
                print(f"WARNING: Failed to download {repo_file}: {exc}")
                continue

            try:
                pf = pq.ParquetFile(local_pq)
                col_names = pf.schema_arrow.names
                label_map = parse_label_map(pf.schema_arrow)
                if not schema_printed:
                    print(f"\nColumns: {col_names} | Label map: {label_map}", flush=True)
                    schema_printed = True
                if "image" not in col_names or "label" not in col_names:
                    raise SystemExit(f"Expected 'image' and 'label' columns, got {col_names}")

                for batch in pf.iter_batches(batch_size=args.batch_size, columns=["image", "label"]):
                    if all(counts[k] >= quotas[k] for k in quotas):
                        break
                    items = batch.to_pylist()
                    rng.shuffle(items)

                    for item in items:
                        raw_lbl = item.get("label")
                        seen_raw_labels[str(raw_lbl)] += 1
                        cls_name = classify_label(raw_lbl, label_map)
                        if cls_name is None or counts[cls_name] >= quotas[cls_name]:
                            continue

                        rgb, raw_path = decode_image_field(item.get("image"))
                        if rgb is None:
                            continue

                        if len(sample_sizes) < 200:
                            sample_sizes.append(rgb.size)

                        method, video_id = parse_path_meta(raw_path, cls_name, shard_idx)
                        vkey = (cls_name, video_id)
                        if video_counts[vkey] >= args.max_per_video:
                            continue

                        if detector is not None:
                            faces = detector.detect_and_crop(rgb)
                            if not faces:
                                continue
                            rgb = max(
                                faces,
                                key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                            ).crop

                        if rgb.size != (args.image_size, args.image_size):
                            rgb = rgb.resize((args.image_size, args.image_size), Image.Resampling.BILINEAR)

                        idx_num = counts[cls_name]
                        fname = f"test_{cls_name}_{idx_num:04d}_{video_id}.jpg"
                        save_path = img_dir / fname
                        rgb.save(save_path, format="JPEG", quality=args.jpeg_quality)

                        if previews_saved < args.previews:
                            rgb.save(prev_dir / f"preview_{previews_saved:02d}_{cls_name}.jpg", format="JPEG", quality=92)
                            previews_saved += 1

                        label_int = 0 if cls_name == "real" else 1
                        rows.append([str(save_path), label_int, method, video_id, "test"])
                        counts[cls_name] += 1
                        video_counts[vkey] += 1
                        pbar.update(1)

                        if all(counts[k] >= quotas[k] for k in quotas):
                            break
            finally:
                try:
                    os.remove(local_pq)
                except OSError:
                    pass
    finally:
        pbar.close()
        if detector is not None:
            detector.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filepath", "label", "method", "video_id", "split"])
        w.writerows(rows)

    print(f"\nRaw labels observed: {dict(seen_raw_labels)}")
    if sample_sizes:
        med_w = int(np.median([s[0] for s in sample_sizes]))
        med_h = int(np.median([s[1] for s in sample_sizes]))
        print(f"Median decoded image size (pre-resize): {med_w}x{med_h}")
        if max(med_w, med_h) > 400 and not args.use_mediapipe:
            print("NOTE: Images look large - inspect preview/ and re-run with --use-mediapipe if they are full frames.")

    print(f"Collected -> Real={counts['real']} | FS={counts['fs']} | FR={counts['fr']} | Total={len(rows)}")
    print("Top methods:", dict(Counter(r[2] for r in rows).most_common(12)))
    print(f"Manifest saved -> {manifest_path}")
    print(f"Previews saved -> {prev_dir}")


if __name__ == "__main__":
    main()