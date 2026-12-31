from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torchaudio
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification


class AudioSpoofDetector:
    """
    Audio Sentinel: extracts 16kHz mono audio via FFmpeg, chunks it into
    fixed-duration windows, filters out short/silent tail chunks, and scores
    each active chunk for synthetic/cloned speech.
    """

    def __init__(
        self,
        model_name: str = "MelodyMachine/Deepfake-audio-detection-V2",
        device: Optional[str] = None,
        sample_rate: int = 16000,
        chunk_seconds: float = 4.0,
        min_chunk_seconds: float = 3.5,
        silence_rms_threshold: float = 0.0005,
    ) -> None:
        self.model_name = model_name
        self.sample_rate = sample_rate
        self.chunk_seconds = chunk_seconds
        self.min_chunk_seconds = min_chunk_seconds
        self.silence_rms_threshold = silence_rms_threshold
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.feature_extractor = None
        self.model = None
        self.fake_label_idx: Optional[int] = None

    def _lazy_load(self) -> None:
        if self.model is not None:
            return
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(self.model_name)
        self.model = AutoModelForAudioClassification.from_pretrained(
            self.model_name
        ).to(self.device)
        self.model.eval()

        # Infer which output index corresponds to "fake" / "spoof"
        id2label = getattr(self.model.config, "id2label", {}) or {}
        for idx, label in id2label.items():
            lower = str(label).lower()
            if any(k in lower for k in ("fake", "spoof", "synthetic", "ai")):
                self.fake_label_idx = int(idx)
                break
        if self.fake_label_idx is None:
            self.fake_label_idx = 1 if self.model.config.num_labels > 1 else 0

    @staticmethod
    def extract_audio_wav(input_path: str | Path, out_wav: str | Path, sr: int = 16000) -> bool:
        """Uses FFmpeg to extract a 16kHz mono PCM WAV from video or audio."""
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(input_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sr),
            "-f",
            "wav",
            str(out_wav),
        ]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return result.returncode == 0 and Path(out_wav).exists() and Path(out_wav).stat().st_size > 44

    def _score_segment(self, segment: np.ndarray) -> float:
        inputs = self.feature_extractor(
            segment,
            sampling_rate=self.sample_rate,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0]
            return float(probs[self.fake_label_idx].item())

    def predict(self, media_path: str | Path) -> Dict[str, Any]:
        """
        Accepts a video (.mp4/.mov) or audio (.wav/.mp3/.m4a) file path.
        Returns overall score [0, 1] + timestamp-aligned chunk scores.
        """
        try:
            self._lazy_load()
        except Exception as exc:
            return {
                "score": None,
                "status": "unavailable",
                "error": f"Failed to load audio model: {exc}",
                "chunks": [],
            }

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "extracted.wav"
            ok = self.extract_audio_wav(media_path, wav_path, sr=self.sample_rate)
            if not ok:
                return {
                    "score": None,
                    "status": "no_audio_track",
                    "chunks": [],
                }

            waveform, sr = torchaudio.load(str(wav_path))
            if sr != self.sample_rate:
                waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)
            audio = waveform.mean(dim=0).numpy()  # mono 1D float32

        if audio.size == 0:
            return {"score": None, "status": "empty_audio", "chunks": []}

        chunk_len = int(self.chunk_seconds * self.sample_rate)
        min_chunk_len = int(self.min_chunk_seconds * self.sample_rate)
        chunks: List[Dict[str, Any]] = []

        for start_idx in range(0, len(audio), chunk_len):
            end_idx = min(start_idx + chunk_len, len(audio))
            segment = audio[start_idx:end_idx]

            # Skip short trailing chunks that destabilize the classifier
            if len(segment) < min_chunk_len:
                continue

            # Skip only true digital silence (keep quiet real speech)
            rms = float(np.sqrt(np.mean(segment ** 2)))
            if rms < self.silence_rms_threshold:
                continue

            fake_prob = self._score_segment(segment)
            chunks.append(
                {
                    "start_sec": round(start_idx / self.sample_rate, 2),
                    "end_sec": round(end_idx / self.sample_rate, 2),
                    "score": round(fake_prob, 4),
                    "rms": round(rms, 4),
                }
            )

        # Fallback for short clips (< 3.5s total) as long as they have >= 0.5s of non-silent audio
        if not chunks and self.sample_rate // 2 <= len(audio) < chunk_len:
            rms = float(np.sqrt(np.mean(audio ** 2)))
            if rms >= self.silence_rms_threshold:
                fake_prob = self._score_segment(audio)
                chunks.append(
                    {
                        "start_sec": 0.0,
                        "end_sec": round(len(audio) / self.sample_rate, 2),
                        "score": round(fake_prob, 4),
                        "rms": round(rms, 4),
                    }
                )

        if not chunks:
            return {"score": None, "status": "too_short_or_silent", "chunks": []}

        # Aggregate with median to prevent a single noisy chunk from dominating
        chunk_scores = [c["score"] for c in chunks]
        overall_score = round(float(np.mean(chunk_scores)), 4)

        return {
            "score": overall_score,
            "status": "ok",
            "model_name": self.model_name,
            "chunks": chunks,
            "note": "Mean audio spoofing score across active non-silent chunks.",
        }