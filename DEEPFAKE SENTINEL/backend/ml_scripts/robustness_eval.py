from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Callable, Dict, Any, List

import cv2
import numpy as np
from PIL import Image, ImageEnhance


def degrade_image(image: Image.Image, perturbation: str) -> Image.Image:
    """Applies a single real-world degradation to simulate social-media/messaging pipelines."""
    if perturbation == "clean":
        return image.copy()

    if perturbation.startswith("jpeg_q"):
        quality = int(perturbation.replace("jpeg_q", ""))
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")

    if perturbation == "blur_k5":
        arr = np.asarray(image.convert("RGB"))
        blurred = cv2.GaussianBlur(arr, (5, 5), 0)
        return Image.fromarray(blurred)

    if perturbation == "downscale_50":
        w, h = image.size
        small = image.resize((max(1, w // 2), max(1, h // 2)), Image.Resampling.BILINEAR)
        return small.resize((w, h), Image.Resampling.BILINEAR)

    if perturbation == "brightness_dark":
        return ImageEnhance.Brightness(image.convert("RGB")).enhance(0.65)

    if perturbation == "center_crop_80":
        w, h = image.size
        cw, ch = int(w * 0.8), int(h * 0.8)
        left = (w - cw) // 2
        top = (h - ch) // 2
        return image.crop((left, top, left + cw, top + ch)).resize((w, h), Image.Resampling.BILINEAR)

    raise ValueError(f"Unknown perturbation: {perturbation}")


def run_stress_test(
    image_paths: List[str | Path],
    labels: List[int],  # 0 = real, 1 = fake
    predict_fn: Callable[[Image.Image], float],
    perturbations: List[str] | None = None,
    threshold: float = 0.5,
    out_json: str | Path | None = "results/robustness_report.json",
) -> Dict[str, Any]:
    """
    Evaluates a detector callable `predict_fn(PIL.Image) -> float [0, 1]`
    across real-world degradations and logs accuracy & score drift.
    """
    if perturbations is None:
        perturbations = [
            "clean",
            "jpeg_q75",
            "jpeg_q50",
            "blur_k5",
            "downscale_50",
            "brightness_dark",
            "center_crop_80",
        ]

    report: Dict[str, Any] = {}
    clean_scores: List[float] = []

    for mode in perturbations:
        correct = 0
        scores: List[float] = []

        for path, label in zip(image_paths, labels):
            img = Image.open(path).convert("RGB")
            degraded = degrade_image(img, mode)
            prob = float(predict_fn(degraded))
            scores.append(prob)
            pred = 1 if prob >= threshold else 0
            if pred == label:
                correct += 1

        if mode == "clean":
            clean_scores = scores

        mean_drift = (
            float(np.mean([abs(s - c) for s, c in zip(scores, clean_scores)]))
            if clean_scores
            else 0.0
        )
        acc = correct / max(1, len(labels))
        report[mode] = {
            "accuracy": round(acc, 4),
            "mean_score_drift_vs_clean": round(mean_drift, 4),
            "num_samples": len(labels),
        }
        print(f"[{mode:16s}] acc={acc:.3f} | drift={mean_drift:.4f}")

    if out_json is not None:
        out_p = Path(out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved robustness report to {out_p}")

    return report

def reencode_video_h264(
    input_path: str | Path,
    output_path: str | Path,
    crf: int = 36,
    max_width: int = 640,
) -> Path:
    """Re-encodes a video with aggressive H.264 compression to simulate WhatsApp/social media."""
    import subprocess

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-vf",
        f"scale='min({max_width},iw)':-2",
        "-c:v",
        "libx264",
        "-crf",
        str(crf),
        "-preset",
        "fast",
        "-an",
        str(out_p),
    ]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return out_p
