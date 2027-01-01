import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm

from ml.face_manipulation.face_detector import MediaPipeFaceDetector

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def make_pseudo_source(img_rgb: np.ndarray, rng: random.Random, boost: float = 1.0) -> np.ndarray:
    """Create a mildly shifted/recolored/resampled pseudo-source from the exact same real face."""
    h, w = img_rgb.shape[:2]
    sf = h / 256.0
    src = img_rgb.copy()

    if rng.random() < 0.90:
        hsv = cv2.cvtColor(src, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(-5.0 * boost, 5.0 * boost)) % 180.0
        hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(1.0 - 0.16 * boost, 1.0 + 0.16 * boost), 0, 255)
        hsv[..., 2] = np.clip(hsv[..., 2] * rng.uniform(1.0 - 0.12 * boost, 1.0 + 0.12 * boost), 0, 255)
        src = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    if rng.random() < 0.85:
        gains = np.array(
            [rng.uniform(1.0 - 0.08 * boost, 1.0 + 0.08 * boost) for _ in range(3)],
            dtype=np.float32,
        )
        bias = rng.uniform(-10.0 * boost, 10.0 * boost)
        src = np.clip(src.astype(np.float32) * gains + bias, 0, 255).astype(np.uint8)

    freq_mode = rng.choice(["downscale", "blur", "sharpen", "none"])
    if freq_mode == "downscale":
        scale = rng.uniform(0.45, 0.85)
        nw, nh = max(32, int(w * scale)), max(32, int(h * scale))
        interp_up = rng.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC])
        src = cv2.resize(src, (nw, nh), interpolation=cv2.INTER_AREA)
        src = cv2.resize(src, (w, h), interpolation=interp_up)
    elif freq_mode == "blur":
        sigma = rng.uniform(0.4, 1.4) * sf
        src = cv2.GaussianBlur(src, (0, 0), sigmaX=sigma)
    elif freq_mode == "sharpen":
        blurred = cv2.GaussianBlur(src, (0, 0), sigmaX=1.0 * sf).astype(np.float32)
        amt = rng.uniform(0.35, 1.05)
        src = np.clip(src.astype(np.float32) * (1.0 + amt) - blurred * amt, 0, 255).astype(np.uint8)

    if rng.random() < 0.90:
        tx = rng.uniform(-4.5 * boost * sf, 4.5 * boost * sf)
        ty = rng.uniform(-4.5 * boost * sf, 4.5 * boost * sf)
        angle = rng.uniform(-2.5 * boost, 2.5 * boost)
        scale = rng.uniform(0.96, 1.04)
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
        mat[0, 2] += tx
        mat[1, 2] += ty
        src = cv2.warpAffine(
            src,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

    return src


def make_face_blend_mask(
    h: int,
    w: int,
    rel_box: tuple[float, float, float, float],
    rng: random.Random,
) -> np.ndarray:
    """Create a feathered, elastically deformed blend mask inside the tight MediaPipe face box."""
    sf = h / 256.0
    nx1, ny1, nx2, ny2 = rel_box
    bw = max(24.0 * sf, (nx2 - nx1) * w)
    bh = max(24.0 * sf, (ny2 - ny1) * h)
    cx = (nx1 + nx2) * 0.5 * w
    cy_base = (ny1 + ny2) * 0.5 * h

    mode = rng.choices(["full", "lower", "mid"], weights=[0.55, 0.25, 0.20], k=1)[0]
    if mode == "full":
        cy = cy_base + bh * rng.uniform(-0.04, 0.05)
        rx = bw * rng.uniform(0.38, 0.49)
        ry = bh * rng.uniform(0.42, 0.52)
    elif mode == "lower":
        cy = (ny1 + 0.68 * (ny2 - ny1)) * h
        rx = bw * rng.uniform(0.34, 0.46)
        ry = bh * rng.uniform(0.24, 0.36)
    else:
        cy = (ny1 + 0.48 * (ny2 - ny1)) * h
        rx = bw * rng.uniform(0.36, 0.48)
        ry = bh * rng.uniform(0.30, 0.42)

    num_pts = rng.randint(12, 18)
    angles = np.linspace(0.0, 2.0 * math.pi, num_pts, endpoint=False)
    pts = [
        [int(round(cx + math.cos(a) * rx * rng.uniform(0.90, 1.08))),
         int(round(cy + math.sin(a) * ry * rng.uniform(0.90, 1.08)))]
        for a in angles
    ]

    mask = np.zeros((h, w), dtype=np.float32)
    cv2.fillPoly(mask, [np.array(pts, dtype=np.int32)], 1.0)

    if rng.random() < 0.85:
        grid_s = 8
        amp = rng.uniform(4.0 * sf, 12.0 * sf)
        dx = cv2.resize(
            np.array([[rng.uniform(-amp, amp) for _ in range(grid_s)] for _ in range(grid_s)], dtype=np.float32),
            (w, h),
            interpolation=cv2.INTER_CUBIC,
        )
        dy = cv2.resize(
            np.array([[rng.uniform(-amp, amp) for _ in range(grid_s)] for _ in range(grid_s)], dtype=np.float32),
            (w, h),
            interpolation=cv2.INTER_CUBIC,
        )
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        mask = cv2.remap(
            mask,
            gx + dx,
            gy + dy,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )

    base_k = rng.choice([11, 15, 19, 25, 31])
    ksize = max(5, int(round(base_k * sf)) | 1)
    mask = cv2.GaussianBlur(mask, (ksize, ksize), sigmaX=0)
    peak = rng.uniform(0.68, 1.0)
    return np.clip(mask * peak, 0.0, 1.0)


def generate_sbi(
    real_rgb: np.ndarray,
    rel_box: tuple[float, float, float, float],
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = real_rgb.shape[:2]
    for boost in (1.0, 1.5, 2.0):
        src = make_pseudo_source(real_rgb, rng, boost=boost)
        tgt = real_rgb
        if rng.random() < 0.5:
            src, tgt = tgt, src
        mask = make_face_blend_mask(h, w, rel_box, rng)
        m3 = mask[..., None]
        blended = m3 * src.astype(np.float32) + (1.0 - m3) * tgt.astype(np.float32)
        blended_u8 = np.clip(blended, 0, 255).astype(np.uint8)
        mad = float(np.mean(np.abs(blended_u8.astype(np.float32) - real_rgb.astype(np.float32))))
        if mad >= 1.5 or boost == 2.0:
            return blended_u8, mask
    return real_rgb.copy(), np.zeros((h, w), dtype=np.float32)


def extract_pil_image(item: dict) -> Image.Image | None:
    if "image" in item and isinstance(item["image"], Image.Image):
        return item["image"]
    for v in item.values():
        if isinstance(v, Image.Image):
            return v
    return None


def save_state(state_path: Path, scanned: int, saved_pairs: int) -> None:
    state_path.write_text(json.dumps({"scanned": scanned, "saved_pairs": saved_pairs}), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Build resumable paired real + Self-Blended Image (SBI) face dataset.")
    ap.add_argument("--hf-dataset", default="Ryan-sjtu/ffhq512-caption")
    ap.add_argument("--hf-config", default=None)
    ap.add_argument("--hf-split", default="train")
    ap.add_argument("--local-dir", default=None, help="Optional local folder of real-only portraits instead of HF streaming")
    ap.add_argument("--out-dir", default="datasets/ffhq_sbi")
    ap.add_argument("--max-pairs", type=int, default=35000)
    ap.add_argument("--image-size", type=int, default=384)
    ap.add_argument("--min-face-px", type=int, default=96)
    ap.add_argument("--val-ratio", type=float, default=0.10)
    ap.add_argument("--jpeg-quality", type=int, default=95)
    ap.add_argument("--previews", type=int, default=8)
    ap.add_argument("--max-retries", type=int, default=20)
    ap.add_argument("--resume", action="store_true", help="Resume from datasets/ffhq_sbi/resume_state.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    img_dir = out_dir / "images"
    prev_dir = out_dir / "preview"
    img_dir.mkdir(parents=True, exist_ok=True)
    prev_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "metadata.csv"
    state_path = out_dir / "resume_state.json"

    scanned = 0
    saved_pairs = 0
    if args.resume and state_path.exists():
        st = json.loads(state_path.read_text(encoding="utf-8"))
        scanned = int(st.get("scanned", 0))
        saved_pairs = int(st.get("saved_pairs", 0))
        print(f"Resuming from scanned={scanned}, saved_pairs={saved_pairs}")

    write_header = not (args.resume and manifest_path.exists() and manifest_path.stat().st_size > 0)
    csv_file = manifest_path.open("a" if not write_header else "w", newline="", encoding="utf-8")
    writer = csv.writer(csv_file)
    if write_header:
        writer.writerow(["filepath", "label", "method", "video_id", "split"])
        csv_file.flush()

    detector = MediaPipeFaceDetector(min_detection_confidence=0.5, margin=0.25)
    pbar = tqdm(total=args.max_pairs, initial=saved_pairs, desc="Building paired real + SBI")

    def process_pil(pil_rgb: Image.Image) -> bool:
        nonlocal saved_pairs
        faces = detector.detect_and_crop(pil_rgb)
        if not faces:
            return False

        largest = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        x1, y1, x2, y2 = largest.bbox
        rx1, ry1, rx2, ry2 = getattr(largest, "raw_bbox", largest.bbox)
        cw, ch = x2 - x1, y2 - y1
        if cw < args.min_face_px or ch < args.min_face_px:
            return False

        rel_box = (
            max(0.0, (rx1 - x1) / max(1, cw)),
            max(0.0, (ry1 - y1) / max(1, ch)),
            min(1.0, (rx2 - x1) / max(1, cw)),
            min(1.0, (ry2 - y1) / max(1, ch)),
        )

        pair_rng = random.Random(args.seed + saved_pairs)
        crop_resized = largest.crop.resize((args.image_size, args.image_size), Image.Resampling.BILINEAR)
        real_arr = np.asarray(crop_resized, dtype=np.uint8)
        fake_arr, mask = generate_sbi(real_arr, rel_box, pair_rng)

        split = "val" if pair_rng.random() < args.val_ratio else "train"
        pair_id = f"sbi_{saved_pairs:06d}"

        real_path = img_dir / f"{split}_real_{pair_id}.jpg"
        fake_path = img_dir / f"{split}_sbi_{pair_id}.jpg"

        Image.fromarray(real_arr).save(real_path, format="JPEG", quality=args.jpeg_quality)
        Image.fromarray(fake_arr).save(fake_path, format="JPEG", quality=args.jpeg_quality)

        writer.writerow([str(real_path), 0, "ffhq_real", pair_id, split])
        writer.writerow([str(fake_path), 1, "ffhq_sbi", pair_id, split])

        if saved_pairs < args.previews:
            mask_rgb = np.repeat((mask * 255.0).clip(0, 255).astype(np.uint8)[..., None], 3, axis=2)
            strip = np.hstack([real_arr, mask_rgb, fake_arr])
            Image.fromarray(strip).save(prev_dir / f"preview_{saved_pairs:02d}.jpg", format="JPEG", quality=92)

        saved_pairs += 1
        pbar.update(1)
        if saved_pairs % 50 == 0 or saved_pairs >= args.max_pairs:
            csv_file.flush()
            save_state(state_path, scanned, saved_pairs)
        return True

    try:
        if args.local_dir:
            files = sorted(p for p in Path(args.local_dir).rglob("*") if p.suffix.lower() in IMG_EXTS)
            random.Random(args.seed).shuffle(files)
            for p in files[scanned:]:
                if saved_pairs >= args.max_pairs:
                    break
                scanned += 1
                try:
                    with Image.open(p) as im:
                        process_pil(ImageOps.exif_transpose(im).convert("RGB"))
                except Exception:
                    continue
        else:
            from datasets import load_dataset

            retries = 0
            printed_schema = False
            while saved_pairs < args.max_pairs:
                try:
                    kwargs = {"split": args.hf_split, "streaming": True}
                    stream = (
                        load_dataset(args.hf_dataset, args.hf_config, **kwargs)
                        if args.hf_config
                        else load_dataset(args.hf_dataset, **kwargs)
                    )
                    if scanned > 0:
                        stream = stream.skip(scanned)

                    for item in stream:
                        if saved_pairs >= args.max_pairs:
                            break
                        if not printed_schema:
                            print("HF stream columns:", list(item.keys()), flush=True)
                            printed_schema = True
                        scanned += 1
                        im = extract_pil_image(item)
                        if im is None:
                            continue
                        try:
                            rgb = ImageOps.exif_transpose(im).convert("RGB")
                        except Exception:
                            continue
                        if process_pil(rgb):
                            retries = 0
                    break
                except KeyboardInterrupt:
                    print("\nInterrupted - progress saved; rerun with --resume to continue.")
                    break
                except Exception as exc:
                    retries += 1
                    save_state(state_path, scanned, saved_pairs)
                    csv_file.flush()
                    if retries > args.max_retries:
                        raise RuntimeError(f"Aborted after {args.max_retries} network retries: {exc}") from exc
                    print(f"\n[Stream blip] {type(exc).__name__}: retrying in 15s ({retries}/{args.max_retries})...", flush=True)
                    time.sleep(15)
    finally:
        save_state(state_path, scanned, saved_pairs)
        csv_file.flush()
        csv_file.close()
        pbar.close()
        detector.close()

    counts = {"train": [0, 0], "val": [0, 0]}
    with manifest_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] in counts:
                counts[r["split"]][int(r["label"])] += 1

    print(f"\nScanned {scanned} images -> saved {saved_pairs} pairs total.")
    print(f"  [train] Real={counts['train'][0]} | SBI Fake={counts['train'][1]}")
    print(f"  [val  ] Real={counts['val'][0]} | SBI Fake={counts['val'][1]}")
    print(f"Manifest -> {manifest_path}")
    print(f"Previews -> {prev_dir}")


if __name__ == "__main__":
    main()