from __future__ import annotations

from typing import Any, Dict, List

import numpy as np


def analyze_identity_consistency(
    frame_embeddings: np.ndarray,
    timestamps_sec: List[float] | None = None,
    face_dim: int = 1280,
    drop_threshold: float = 0.25,
) -> Dict[str, Any]:
    """
    Computes frame-to-frame cosine similarity on the face embedding branch
    to localize sudden identity shifts / face-swap transitions.
    """
    if frame_embeddings is None or frame_embeddings.ndim != 2 or frame_embeddings.shape[0] < 2:
        return {
            "status": "skipped",
            "min_similarity": None,
            "mean_similarity": None,
            "max_drop": None,
            "anomalies": [],
        }

    # Slice the face branch (1280-dim v5_sbi) if dual (2048-dim) embeddings are passed
    feats = frame_embeddings[:, : min(face_dim, frame_embeddings.shape[1])].astype(np.float32)
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    feats_norm = feats / np.maximum(norms, 1e-8)

    sims = np.sum(feats_norm[:-1] * feats_norm[1:], axis=1)  # shape (T-1,)
    anomalies: List[Dict[str, Any]] = []

    for i in range(len(sims)):
        sim = float(sims[i])
        prev_sim = float(sims[i - 1]) if i > 0 else float(np.median(sims))
        drop = prev_sim - sim
        if drop >= drop_threshold:
            ts = (
                round(float(timestamps_sec[i + 1]), 2)
                if timestamps_sec and len(timestamps_sec) > i + 1
                else None
            )
            anomalies.append(
                {
                    "frame_index": i + 1,
                    "timestamp_sec": ts,
                    "similarity": round(sim, 4),
                    "drop": round(drop, 4),
                }
            )

    return {
        "status": "ok",
        "min_similarity": round(float(np.min(sims)), 4),
        "mean_similarity": round(float(np.mean(sims)), 4),
        "max_drop": round(float(np.max(np.median(sims) - sims)), 4),
        "anomalies": anomalies,
    }
