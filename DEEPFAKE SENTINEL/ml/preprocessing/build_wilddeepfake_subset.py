import argparse
import csv
import hashlib
import io
import os
import random
import re
import shutil
import tarfile
import tempfile
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image
from tqdm import tqdm

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def sanitize(text: str, max_len: int = 36) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("_")
    return cleaned[:max_len] or "seq"


def frame_sort_key(member_name: str):
    stem = Path(member_name).stem
    return (0, int(stem)) if stem.isdigit() else (1, stem)


def extract_sampled_frames(
    tar_path: str,
    folder_tag: str,
    label: int,
    target_split: str,
    out_img_dir: Path,
    image_size: int,
    jpeg_quality: int,
    frames_per_seq: int,
    val_ratio: float,
    max_frames_left: int,
    rng: random.Random,
) -> list[list]:
    rows: list[list] = []
    if max_frames_left <= 0:
        return rows

    shard_name = sanitize(Path(tar_path).name.replace(".tar.gz", ""), 16)
    with tarfile.open(tar_path, "r:gz") as tf:
        seqs: dict[str, list[tarfile.TarInfo]] = {}
        for m in tf.getmembers():
            if not m.isfile():
                continue
            if Path(m.name).suffix.lower() not in IMG_EXTS:
                continue
            seq_key = os.path.dirname(m.name).replace("\\", "/").lstrip("./") or "root"
            seqs.setdefault(seq_key, []).append(m)

        seq_keys = list(seqs.keys())
        rng.shuffle(seq_keys)

        for seq_key in seq_keys:
            if len(rows) >= max_frames_left:
                break
            members = sorted(seqs[seq_key], key=lambda m: frame_sort_key(m.name))
            k = min(frames_per_seq, len(members), max_frames_left - len(rows))
            idxs = np.linspace(0, len(members) - 1, k, dtype=int) if k > 1 else [len(members) // 2]

            split = (
                "test"
                if target_split == "test"
                else ("val" if rng.random() < val_ratio else "train")
            )
            seq_hash = hashlib.md5(seq_key.encode("utf-8", errors="ignore")).hexdigest()[:6]
            safe_seq = f"{sanitize(seq_key, 30)}_{seq_hash}"
            video_id = f"{folder_tag}_s{shard_name}_{safe_seq}"

            for idx in sorted(set(int(i) for i in idxs)):
                m = members[idx]
                fobj = tf.extractfile(m)
                if fobj is None:
                    continue
                try:
                    with Image.open(io.BytesIO(fobj.read())) as im:
                        rgb = im.convert("RGB")
                    if rgb.size != (image_size, image_size):
                        rgb = rgb.resize((image_size, image_size), Image.Resampling.BILINEAR)
                except Exception:
                    continue

                stem = sanitize(Path(m.name).stem, 16)
                fname = f"{split}_{folder_tag}_s{shard_name}_{safe_seq}_{stem}.jpg"
                save_path = out_img_dir / fname
                rgb.save(save_path, format="JPEG", quality=jpeg_quality)
                method = "wilddf_real" if label == 0 else "wilddf_fake"
                rows.append([str(save_path), label, method, video_id, split])

    return rows


def main():
    ap = argparse.ArgumentParser(description="Build a scaled, balanced subset of xingjunm/WildDeepfake.")
    ap.add_argument("--repo-id", default="xingjunm/WildDeepfake")
    ap.add_argument("--out-dir", default="datasets/wilddeepfake_sub")
    ap.add_argument("--train-per-class", type=int, default=30000, help="Total train+val frames per class")
    ap.add_argument("--test-per-class", type=int, default=5000, help="Total test frames per class")
    ap.add_argument("--frames-per-seq", type=int, default=10, help="Max evenly spaced frames per face sequence")
    ap.add_argument("--val-ratio", type=float, default=0.12)
    ap.add_argument("--image-size", type=int, default=256)
    ap.add_argument("--jpeg-quality", type=int, default=95)
    ap.add_argument("--max-shards-per-folder", type=int, default=500)
    ap.add_argument("--max-download-gb", type=float, default=0.0, help="Total shard download cap in GB (0 = no cap)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "metadata.csv"

    print(f"Fetching shard listing and sizes from {args.repo_id}...")
    api = HfApi()
    info = api.repo_info(repo_id=args.repo_id, repo_type="dataset", files_metadata=True)
    all_shards = [
        (s.rfilename, int(getattr(s, "size", 0) or 0))
        for s in (info.siblings or [])
        if s.rfilename.endswith(".tar.gz")
    ]

    total_budget = int(args.max_download_gb * (1024 ** 3)) if args.max_download_gb > 0 else 0
    total_downloaded = 0
    all_rows: list[list] = []
    tmp_dir = tempfile.mkdtemp(prefix="wilddf_")

    order = [
        ("real_test", 0, "test", args.test_per_class),
        ("fake_test", 1, "test", args.test_per_class),
        ("real_train", 0, "train", args.train_per_class),
        ("fake_train", 1, "train", args.train_per_class),
    ]
    train_budget_each = None

    try:
        for folder_tag, label, target_split, target_count in order:
            if target_split == "train" and train_budget_each is None and total_budget > 0:
                rem = max(0, total_budget - total_downloaded)
                train_budget_each = rem // 2
                print(
                    f"\nRemaining download budget after test splits: {rem / (1024**3):.2f} GB "
                    f"(~{train_budget_each / (1024**3):.2f} GB per train class)"
                )

            shards = [
                (f, sz) for f, sz in all_shards
                if f"/{folder_tag}/" in f or f.startswith(f"{folder_tag}/")
            ]
            if not shards:
                print(f"WARNING: No shards found for '{folder_tag}'. Skipping.")
                continue
            rng.shuffle(shards)
            selected = shards[: args.max_shards_per_folder]

            folder_cap = (
                int(total_budget * 0.10)
                if (total_budget > 0 and target_split == "test")
                else (train_budget_each or 0)
            )
            folder_downloaded = 0
            collected = 0
            print(f"\n[{folder_tag}] {len(shards)} shards available -> scanning up to {len(selected)} for {target_count} crops")

            pbar = tqdm(total=target_count, desc=f"Sampling {folder_tag}")
            for repo_file, est_sz in selected:
                if collected >= target_count:
                    break
                if total_budget > 0:
                    if folder_downloaded > 0 and est_sz > 0 and (folder_downloaded + est_sz > folder_cap):
                        continue
                    if total_downloaded >= total_budget or (folder_downloaded >= folder_cap and folder_cap > 0):
                        break

                try:
                    local_tar = hf_hub_download(
                        repo_id=args.repo_id,
                        filename=repo_file,
                        repo_type="dataset",
                        local_dir=tmp_dir,
                    )
                except Exception as exc:
                    print(f"\nWARNING: Skipped {repo_file} ({exc})")
                    continue

                actual_sz = os.path.getsize(local_tar) if os.path.exists(local_tar) else est_sz
                folder_downloaded += actual_sz
                total_downloaded += actual_sz

                try:
                    new_rows = extract_sampled_frames(
                        tar_path=local_tar,
                        folder_tag=folder_tag,
                        label=label,
                        target_split=target_split,
                        out_img_dir=img_dir,
                        image_size=args.image_size,
                        jpeg_quality=args.jpeg_quality,
                        frames_per_seq=args.frames_per_seq,
                        val_ratio=args.val_ratio,
                        max_frames_left=target_count - collected,
                        rng=rng,
                    )
                    all_rows.extend(new_rows)
                    collected += len(new_rows)
                    pbar.update(len(new_rows))
                except Exception as exc:
                    print(f"\nWARNING: Failed to read {repo_file} ({exc})")
                finally:
                    try:
                        os.remove(local_tar)
                    except OSError:
                        pass
            pbar.close()
            print(f"  [{folder_tag}] downloaded {folder_downloaded / (1024**3):.2f} GB | saved {collected} crops")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filepath", "label", "method", "video_id", "split"])
        w.writerows(all_rows)

    print(f"\nTotal downloaded: {total_downloaded / (1024**3):.2f} GB | Saved {len(all_rows)} crops -> {manifest_path}")
    for sp in ("train", "val", "test"):
        r_n = sum(1 for r in all_rows if r[4] == sp and r[1] == 0)
        f_n = sum(1 for r in all_rows if r[4] == sp and r[1] == 1)
        print(f"  [{sp:5s}] Real={r_n} | Fake={f_n} | Total={r_n + f_n}")


if __name__ == "__main__":
    main()