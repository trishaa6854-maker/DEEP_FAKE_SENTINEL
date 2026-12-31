from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, Any

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageEnhance


def compute_ela_and_noise(
    image_path: str | Path,
    output_heatmap_path: str | Path | None = None,
    jpeg_quality: int = 90,
    scale_factor: float = 15.0,
) -> Dict[str, Any]:
    """
    Computes Error Level Analysis (ELA) and a high-pass noise-residual score
    to detect non-AI tampering (splicing, copy-move, heavy retouching).
    """
    original = Image.open(image_path).convert("RGB")

    # 1. Re-compress in memory at known JPEG quality
    buffer = io.BytesIO()
    original.save(buffer, "JPEG", quality=jpeg_quality)
    buffer.seek(0)
    recompressed = Image.open(buffer).convert("RGB")

    # 2. Pixel-wise absolute difference
    ela_diff = ImageChops.difference(original, recompressed)
    ela_np = np.asarray(ela_diff, dtype=np.float32)

    # Mean & 95th-percentile error intensity (0–1 heuristic)
    mean_err = float(np.mean(ela_np))
    p95_err = float(np.percentile(ela_np, 95))
    # High localized spike relative to global mean often indicates spliced regions
    spike_ratio = p95_err / (mean_err + 1e-5)

    # 3. Noise residual (Laplacian variance across tiles to spot uneven compression/blur)
    gray = cv2.cvtColor(np.asarray(original), cv2.COLOR_RGB2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    h, w = gray.shape
    tile_vars = []
    th, tw = max(1, h // 4), max(1, w // 4)
    for y in range(0, h - th + 1, th):
        for x in range(0, w - tw + 1, tw):
            tile_vars.append(float(np.var(laplacian[y : y + th, x : x + tw])))
    noise_inconsistency = float(
        np.std(tile_vars) / (np.mean(tile_vars) + 1e-5)
    ) if tile_vars else 0.0

    # Combine into a bounded heuristic score [0, 1] (NOT a calibrated probability)
    raw_score = 0.5 * min(spike_ratio / 6.0, 1.0) + 0.5 * min(noise_inconsistency / 2.5, 1.0)
    tampering_score = round(float(np.clip(raw_score, 0.0, 1.0)), 4)

    # 4. Generate visual heatmap overlay
    enhanced = ImageEnhance.Brightness(ela_diff).enhance(scale_factor)
    heatmap_gray = cv2.cvtColor(np.asarray(enhanced), cv2.COLOR_RGB2GRAY)
    heatmap_color = cv2.applyColorMap(heatmap_gray, cv2.COLORMAP_INFERNO)

    saved_path = None
    if output_heatmap_path is not None:
        out_p = Path(output_heatmap_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_p), heatmap_color)
        saved_path = str(out_p)

    return {
        "score": tampering_score,
        "mean_ela_error": round(mean_err, 3),
        "p95_ela_error": round(p95_err, 3),
        "spike_ratio": round(spike_ratio, 3),
        "noise_inconsistency": round(noise_inconsistency, 3),
        "heatmap_path": saved_path,
        "note": "Heuristic CV indicator (not a calibrated probability).",
    }
