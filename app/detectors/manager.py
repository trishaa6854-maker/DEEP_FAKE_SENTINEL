from __future__ import annotations

import asyncio
import inspect
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from PIL import Image

from app.core.config import settings
from app.detectors.audio_spoof import AudioSpoofDetector
from app.detectors.tampering_ela import compute_ela_and_noise
from app.detectors.uncertainty import evaluate_evidence
from app.detectors.video_gru import VideoGRUPredictor

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CANDIDATE_ML_DIRS = [
    getattr(settings, "ML_DIR", None),
    _REPO_ROOT.parent / "ml",
    _REPO_ROOT / "ml",
]
ML_DIR = next(
    (Path(p) for p in _CANDIDATE_ML_DIRS if p and (Path(p) / "inference" / "image_sentinel.py").exists()),
    _REPO_ROOT.parent / "ml",
)
ML_ROOT = ML_DIR.parent

if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from ml.inference.image_sentinel import ImageSentinel


def _resolve_device() -> str:
    pref = getattr(settings, "DEVICE", "auto").lower()
    if pref == "cpu":
        return "cpu"
    if pref == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


class InferenceManager:
    def __init__(self):
        self.gpu_semaphore = asyncio.Semaphore(1)
        self.device = _resolve_device()
        self.ai_model_name = "Sentinel-Vision v2"
        self.ai_model_version = "v2.0"
        self.face_model_name = "Sentinel-Face v5_sbi"
        self.face_model_version = "v5_sbi (T=1.046)"

        init_kwargs = {
            "image_ckpt": str(ML_DIR / "checkpoints" / "image_detection" / "clip_vit_b16_v2_best.pt"),
            "face_ckpt": str(ML_DIR / "checkpoints" / "face_manipulation" / "effnetv2_s_ffpp_v5_sbi_best_bal_acc.pt"),
            "image_threshold": settings.THRESHOLD_AI_SUSPICIOUS,
            "face_threshold": settings.THRESHOLD_FACE_SUSPICIOUS,
        }

        sig = inspect.signature(ImageSentinel.__init__)
        if "device" in sig.parameters:
            init_kwargs["device"] = self.device
        if "face_detector_ckpt" in sig.parameters:
            init_kwargs["face_detector_ckpt"] = str(
                ML_DIR / "checkpoints" / "face_detection" / "blaze_face_short_range.tflite"
            )

        self.sentinel = ImageSentinel(**init_kwargs)
        warmup = Image.new("RGB", (256, 256), color=(128, 128, 128))
        self.sentinel.analyze(warmup, include_gradcam=True, encode_base64=False)

        # New ML modules (safe/lazy loaded so missing checkpoints won't crash startup)
        gru_ckpt = ML_DIR / "checkpoints" / "video_gru_best_v2.pt"
        self.video_gru = VideoGRUPredictor(checkpoint_path=gru_ckpt, device=self.device)
        audio_dir = ML_DIR / "checkpoints" / "audio_detection" / "deepfake_audio_v2"
        self.audio_spoof = AudioSpoofDetector(
            model_name="MelodyMachine/Deepfake-audio-detection-V2",
            device=self.device,
        )

    def _init_gru_backbones(self) -> None:
        """Lazy-load v5_sbi (face) + CLIP ViT-B/16 (full-frame) backbones matching train embeddings."""
        if hasattr(self, "_v5_gru_backbone"):
            return

        import cv2
        import timm
        from torchvision import transforms

        device = torch.device(self.device)
        self._gru_device = device
        self._face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

        # 1. Face branch: v5_sbi (1280-dim)
        v5_ckpt_path = ML_DIR / "checkpoints" / "face_manipulation" / "effnetv2_s_ffpp_v5_sbi_best_bal_acc.pt"
        if v5_ckpt_path.exists():
            ckpt = torch.load(str(v5_ckpt_path), map_location="cpu", weights_only=False)
            model_name = ckpt.get("model_name", "tf_efficientnetv2_s") if isinstance(ckpt, dict) else "tf_efficientnetv2_s"
            img_size = int(ckpt.get("image_size", 256)) if isinstance(ckpt, dict) else 256
            state = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt if isinstance(ckpt, dict) else ckpt
            clean_state = {
                k.replace("module.", ""): v
                for k, v in state.items()
                if not k.replace("module.", "").startswith("classifier")
            }
            v5_model = timm.create_model(model_name, pretrained=False, num_classes=0)
            v5_model.load_state_dict(clean_state, strict=False)
            v5_model.to(device).eval()

            self._v5_gru_backbone = v5_model
            self._v5_gru_tf = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        else:
            self._v5_gru_backbone = None
            self._v5_gru_tf = None

        # 2. Scene branch: CLIP ViT-B/16 via open_clip encode_image (512-dim, matches video_gru_best_v2.pt)
        clip_ckpt_path = ML_DIR / "checkpoints" / "image_detection" / "clip_vit_b16_v2_best.pt"
        if clip_ckpt_path.exists():
            import open_clip

            clip_model, _, clip_tf = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
            c_state = torch.load(str(clip_ckpt_path), map_location="cpu", weights_only=False)
            if isinstance(c_state, dict):
                c_state = c_state.get("model_state_dict") or c_state.get("state_dict") or c_state
            c_state = {
                k.replace("module.", ""): v
                for k, v in c_state.items()
                if not k.startswith(("classifier.", "head."))
            }
            clip_model.load_state_dict(c_state, strict=False)
            clip_model.to(device).eval()

            self._clip_gru_backbone = clip_model
            self._clip_gru_tf = clip_tf
        else:
            self._clip_gru_backbone = None
            self._clip_gru_tf = None

    def _crop_face_rgb(self, bgr_frame: np.ndarray, pad: float = 0.25) -> Optional[Image.Image]:
        """Crop the largest detected face with padding; return None if no face is found."""
        import cv2

        h, w = bgr_frame.shape[:2]
        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
        faces = self._face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

        if len(faces) == 0:
            return None

        x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
        dx, dy = int(fw * pad), int(fh * pad)
        x1, y1 = max(0, x - dx), max(0, y - dy)
        x2, y2 = min(w, x + fw + dx), min(h, y + fh + dy)
        crop = bgr_frame[y1:y2, x1:x2]
        return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

    def _extract_v5_embeddings(
        self,
        video_path: str | Path,
        num_frames: int = 32,
        min_face_ratio: float = 0.25,
        min_face_frames: int = 4,
    ) -> Optional[np.ndarray]:
        """Extract (T, 1792) dual-backbone embeddings with face-presence gating for VideoGRU."""
        self._init_gru_backbones()
        if self._v5_gru_backbone is None or self._clip_gru_backbone is None:
            return None

        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return None
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            return None

        indices = np.linspace(0, max(total - 1, 0), num=min(num_frames, total), dtype=int)
        face_crops = []
        full_frames = []
        sampled = 0
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                continue
            sampled += 1
            face_crop = self._crop_face_rgb(frame, pad=0.25)
            if face_crop is None:
                continue
            face_crops.append(face_crop)
            full_frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        cap.release()
        if sampled == 0 or len(face_crops) < min_face_frames or (len(face_crops) / sampled) < min_face_ratio:
            return None

        face_batch = torch.stack([self._v5_gru_tf(img) for img in face_crops]).to(self._gru_device)
        scene_batch = torch.stack([self._clip_gru_tf(img) for img in full_frames]).to(self._gru_device)
        with torch.inference_mode():
            v5_feats = self._v5_gru_backbone(face_batch).cpu().numpy().astype(np.float32)
            clip_feats = self._clip_gru_backbone.encode_image(scene_batch).cpu().numpy().astype(np.float32)
        return np.concatenate([v5_feats, clip_feats], axis=1)

    def _run_sync(self, image: Image.Image, include_gradcam: bool = True) -> dict:
        rgb = image.convert("RGB")
        w, h = rgb.size
        res = self.sentinel.analyze(rgb, include_gradcam=include_gradcam, encode_base64=False)

        ai_score = float(res["whole_image"]["fake_prob"])
        faces = res.get("faces", [])
        face_score = max((float(f["fake_prob"]) for f in faces), default=0.0)

        norm_faces = []
        for idx, f in enumerate(faces):
            x1, y1, x2, y2 = f["bbox"]
            norm_faces.append(
                {
                    "id": f"face-{idx + 1}",
                    "x": round(max(0.0, x1 / max(w, 1)), 4),
                    "y": round(max(0.0, y1 / max(h, 1)), 4),
                    "width": round(max(0.0, (x2 - x1) / max(w, 1)), 4),
                    "height": round(max(0.0, (y2 - y1) / max(h, 1)), 4),
                    "score": float(f["fake_prob"]),
                }
            )

        face_for_eval = face_score if norm_faces else None
        assessment = evaluate_evidence(
            vision_v2=ai_score,
            face_v5_sbi=face_for_eval,
        )

        return {
            "detector_outputs": [
                {
                    "model_name": self.ai_model_name,
                    "model_version": self.ai_model_version,
                    "task": "ai_generation",
                    "raw_score": round(ai_score, 4),
                    "threshold": settings.THRESHOLD_AI_SUSPICIOUS,
                },
                {
                    "model_name": self.face_model_name,
                    "model_version": self.face_model_version,
                    "task": "face_manipulation",
                    "raw_score": round(face_score, 4),
                    "threshold": settings.THRESHOLD_FACE_SUSPICIOUS,
                },
            ],
            "faces": norm_faces,
            "faces_detected": len(norm_faces),
            "combined_gradcam": res.get("combined_gradcam"),
            "assessment": assessment,
        }

    def _run_image_forensics_sync(
        self,
        image_path: str | Path,
        vision_v2_score: Optional[float] = None,
        face_v5_sbi_score: Optional[float] = None,
        ela_out_path: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        ela_res = compute_ela_and_noise(
            image_path=image_path,
            output_heatmap_path=ela_out_path,
        )
        assessment = evaluate_evidence(
            vision_v2=vision_v2_score,
            face_v5_sbi=face_v5_sbi_score,
            tampering_ela=ela_res.get("score"),
        )
        return {
            "detectors": {
                "vision_v2": vision_v2_score,
                "face_v5_sbi": face_v5_sbi_score,
                "video_gru": None,
                "audio_spoof": None,
                "tampering_ela": ela_res,
            },
            "assessment": assessment,
            "artifacts": {
                "ela_heatmap_path": ela_res.get("heatmap_path"),
            },
        }


    def _analyze_keyframes_fallback(self, video_path, max_frames: int = 8):
        """Fallback for faceless/low-face videos using clip_vit_b16_v2_best.pt (vision_v2)."""
        import cv2
        import numpy as np
        from PIL import Image

        cap = cv2.VideoCapture(str(video_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        if total <= 0:
            cap.release()
            return {"score": None, "status": "unreadable_video", "num_frames_used": 0, "source": "vision_v2_fallback"}

        indices = np.linspace(0, max(total - 1, 0), num=min(max_frames, total), dtype=int)
        scores = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            # Calls your existing CLIP ViT-B/16 v2 image sentinel
            if hasattr(self, "sentinel") and self.sentinel is not None:
                res = self.sentinel.analyze(pil_img)
                if isinstance(res, dict):
                    val = res.get("whole_image", {}).get("fake_prob", res.get("overall_fake_prob"))
                    if isinstance(val, dict):
                        val = val.get("score")
                    if val is not None:
                        scores.append(float(val))
        cap.release()

        if not scores:
            return {"score": None, "status": "no_keyframes_scored", "num_frames_used": 0, "source": "vision_v2_fallback"}

        avg_score = round(sum(scores) / len(scores), 4)
        return {
            "score": avg_score,
            "status": "ok_fallback",
            "num_frames_used": len(scores),
            "source": "vision_v2_fallback",
        }

    def _run_video_forensics_sync(
        self,
        video_path: str | Path,
        vision_v2_score: Optional[float] = None,
        face_v5_sbi_score: Optional[float] = None,
        frame_embeddings: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        gru_res: Dict[str, Any] = {"score": None, "status": "skipped", "num_frames_used": 0}
        if frame_embeddings is None or frame_embeddings.size == 0:
            frame_embeddings = self._extract_v5_embeddings(video_path, num_frames=32)
        if frame_embeddings is None or frame_embeddings.size == 0:
            gru_res = {"score": None, "status": "insufficient_faces", "num_frames_used": 0}
            fallback = self._analyze_keyframes_fallback(video_path, max_frames=16)
            if vision_v2_score is None and fallback.get("score") is not None:
                vision_v2_score = fallback["score"]
            gru_res["vision_v2_fallback"] = fallback
        else:
            gru_res = self.video_gru.predict(frame_embeddings)

        audio_res = self.audio_spoof.predict(video_path)
        assessment = evaluate_evidence(
            vision_v2=vision_v2_score,
            face_v5_sbi=face_v5_sbi_score,
            video_gru=gru_res.get("score"),
            audio_spoof=audio_res.get("score"),
        )
        return {
            "detectors": {
                "vision_v2": vision_v2_score,
                "face_v5_sbi": face_v5_sbi_score,
                "video_gru": gru_res,
                "audio_spoof": audio_res,
                "tampering_ela": None,
            },
            "assessment": assessment,
            "artifacts": {
                "audio_chunks": audio_res.get("chunks", []),
            },
        }

    def _run_audio_forensics_sync(self, audio_path: str | Path) -> Dict[str, Any]:
        audio_res = self.audio_spoof.predict(audio_path)
        assessment = evaluate_evidence(audio_spoof=audio_res.get("score"))
        return {
            "detectors": {
                "vision_v2": None,
                "face_v5_sbi": None,
                "video_gru": None,
                "audio_spoof": audio_res,
                "tampering_ela": None,
            },
            "assessment": assessment,
            "artifacts": {
                "audio_chunks": audio_res.get("chunks", []),
            },
        }

    async def analyze_image(self, image: Image.Image, include_gradcam: bool = True) -> dict:
        async with self.gpu_semaphore:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(None, self._run_sync, image, include_gradcam)

    async def analyze_image_forensics(
        self,
        image_path: str | Path,
        vision_v2_score: Optional[float] = None,
        face_v5_sbi_score: Optional[float] = None,
        ela_out_path: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        async with self.gpu_semaphore:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                None,
                self._run_image_forensics_sync,
                image_path,
                vision_v2_score,
                face_v5_sbi_score,
                ela_out_path,
            )

    async def analyze_video_forensics(
        self,
        video_path: str | Path,
        vision_v2_score: Optional[float] = None,
        face_v5_sbi_score: Optional[float] = None,
        frame_embeddings: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        async with self.gpu_semaphore:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                None,
                self._run_video_forensics_sync,
                video_path,
                vision_v2_score,
                face_v5_sbi_score,
                frame_embeddings,
            )

    async def analyze_audio_forensics(self, audio_path: str | Path) -> Dict[str, Any]:
        async with self.gpu_semaphore:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(None, self._run_audio_forensics_sync, audio_path)


inference_manager = InferenceManager()