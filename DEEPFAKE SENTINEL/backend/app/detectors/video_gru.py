from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import torch

from ml_scripts.train_video_gru import VideoGRU


class VideoGRUPredictor:
    def __init__(self, checkpoint_path: str | Path, device: Optional[str] = None) -> None:
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.checkpoint_path = Path(checkpoint_path)
        self.model: Optional[VideoGRU] = None

        if self.checkpoint_path.exists():
            ckpt = torch.load(self.checkpoint_path, map_location=self.device)
            input_dim = ckpt.get("input_dim", 1792)
            self.model = VideoGRU(input_dim=input_dim).to(self.device)
            state = ckpt.get("model_state", ckpt.get("model_state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt; self.model.load_state_dict(state)
            self.model.eval()

    def predict(self, frame_embeddings: np.ndarray, max_seq_len: int = 32) -> Dict[str, Any]:
        """
        frame_embeddings: numpy array of shape (num_frames, emb_dim).
        Returns probability score [0, 1] or None if checkpoint not loaded yet.
        """
        if self.model is None or frame_embeddings.size == 0:
            return {
                "score": None,
                "status": "unavailable",
                "num_frames_used": 0,
            }

        emb = frame_embeddings.astype(np.float32)
        t, d = emb.shape
        if t >= max_seq_len:
            idx = np.linspace(0, t - 1, max_seq_len, dtype=int)
            emb = emb[idx]
            used = max_seq_len
        else:
            pad = np.zeros((max_seq_len - t, d), dtype=np.float32)
            emb = np.concatenate([emb, pad], axis=0)
            used = t

        tensor = torch.from_numpy(emb).unsqueeze(0).to(self.device)
        with torch.no_grad():
            prob = float(torch.sigmoid(self.model(tensor)).item())

        return {
            "score": round(prob, 4),
            "status": "ok",
            "num_frames_used": used,
        }
