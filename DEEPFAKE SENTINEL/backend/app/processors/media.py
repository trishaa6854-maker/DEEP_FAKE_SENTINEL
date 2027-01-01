from datetime import datetime, timezone
import hashlib
import io
import json
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np
from PIL import ExifTags, Image

try:
    import c2pa
except ImportError:
    c2pa = None

SKIP_EXIF_TAGS = {"MakerNote", "UserComment", "JPEGThumbnail", "PrintImageMatching"}

MIME_TO_SUFFIX = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/webm": ".webm",
    "video/x-msvideo": ".avi",
    "video/x-matroska": ".mkv",
    "audio/wav": ".wav",
    "audio/mpeg": ".mp3",
    "audio/mp4": ".m4a",
    "audio/flac": ".flac",
    "audio/ogg": ".ogg",
    "audio/aac": ".aac",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="ignore").strip("\x00 ")
        return text[:300] if text else f"<bytes len={len(value)}>"
    if isinstance(value, str):
        return value[:300]
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value[:32]]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in list(value.items())[:50]}
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value)[:300]


def extract_image_metadata(image_bytes: bytes) -> dict[str, Any]:
    with Image.open(io.BytesIO(image_bytes)) as img:
        meta: dict[str, Any] = {
            "format": img.format,
            "mode": img.mode,
            "width": img.width,
            "height": img.height,
            "exif_present": False,
            "software": None,
            "camera_make": None,
            "camera_model": None,
            "datetime_original": None,
            "exif": {},
            "exif_note": "EXIF metadata can be stripped, re-encoded, or altered.",
        }
        raw_exif = img.getexif()
        if raw_exif:
            meta["exif_present"] = True
            exif_dict: dict[str, Any] = {}
            for tag_id, val in raw_exif.items():
                tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                if tag_name in SKIP_EXIF_TAGS:
                    continue
                safe_val = _json_safe(val)
                exif_dict[tag_name] = safe_val
                if tag_name == "Software":
                    meta["software"] = str(safe_val)
                elif tag_name == "Make":
                    meta["camera_make"] = str(safe_val)
                elif tag_name == "Model":
                    meta["camera_model"] = str(safe_val)
                elif tag_name == "DateTimeOriginal":
                    meta["datetime_original"] = str(safe_val)
            meta["exif"] = exif_dict
        return meta


def inspect_c2pa(file_path: Path) -> tuple[str, dict[str, Any]]:
    """Return (status, details) where status is 'verified', 'invalid', or 'missing'."""
    if not file_path.exists():
        return "missing", {"checked": False, "reason": "File not found."}
    if c2pa is None:
        return "missing", {"checked": False, "reason": "c2pa-python is not installed."}

    try:
        raw_manifest = None
        if hasattr(c2pa, "Reader"):
            with c2pa.Reader(str(file_path)) as reader:
                raw_manifest = reader.json()
        elif hasattr(c2pa, "read_file"):
            raw_manifest = c2pa.read_file(str(file_path))
        else:
            return "missing", {"checked": False, "reason": "Unsupported c2pa-python API."}

        if not raw_manifest:
            return "missing", {"checked": True, "reason": "No C2PA manifest found."}

        manifest = json.loads(raw_manifest) if isinstance(raw_manifest, str) else raw_manifest
        active_label = manifest.get("active_manifest")
        if not active_label:
            return "missing", {"checked": True, "reason": "No active C2PA manifest found."}

        validation_state = manifest.get("validation_state")
        validation_status = manifest.get("validation_status") or []
        if (
            (isinstance(validation_state, str) and validation_state.lower() == "invalid")
            or len(validation_status) > 0
        ):
            return "invalid", {
                "checked": True,
                "active_manifest": active_label,
                "validation_state": validation_state,
                "validation_status": _json_safe(validation_status),
            }

        active_manifest = (manifest.get("manifests") or {}).get(active_label, {})
        return "verified", {
            "checked": True,
            "active_manifest": active_label,
            "validation_state": validation_state,
            "claim_generator": active_manifest.get("claim_generator"),
            "title": active_manifest.get("title"),
        }
    except Exception as exc:
        msg = str(exc).lower()
        if any(
            k in msg
            for k in ("manifest not found", "no jumb", "manifestnotfound", "no manifest", "not found")
        ):
            return "missing", {"checked": True, "reason": "No C2PA manifest present."}
        return "invalid", {"checked": True, "error": str(exc)[:300]}


def inspect_c2pa_bytes(content: bytes, mime_type: str) -> tuple[str, dict[str, Any]]:
    suffix = MIME_TO_SUFFIX.get(mime_type, ".bin")
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)
        return inspect_c2pa(tmp_path)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def build_provenance(
    sha256_hash: str,
    uploaded_at: str,
    processed_at: str,
    exif: dict[str, Any],
    c2pa_status: str,
    c2pa_details: dict[str, Any],
) -> dict[str, Any]:
    return {
        "sha256": sha256_hash,
        "uploaded_at": uploaded_at,
        "processed_at": processed_at,
        "exif": exif,
        "c2pa_status": c2pa_status,
        "c2pa_details": c2pa_details,
    }


def probe_video_duration(video_path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(proc.stdout)
    return float(info.get("format", {}).get("duration", 0.0))


def has_audio_stream(media_path: Path) -> bool:
    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-select_streams", "a:0",
        "-show_entries", "stream=codec_type",
        "-of", "json",
        str(media_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return False
    try:
        info = json.loads(proc.stdout or "{}")
        return bool(info.get("streams"))
    except json.JSONDecodeError:
        return False


def extract_16_frames(video_path: Path, out_dir: Path, num_frames: int = 16) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    duration = probe_video_duration(video_path)
    if duration <= 0:
        raise ValueError("Video duration is invalid or zero.")

    fps = num_frames / duration
    output_pattern = str(out_dir / "frame_%03d.jpg")
    cmd = [
        "ffmpeg",
        "-i", str(video_path),
        "-vf", f"fps={fps:.4f}",
        "-vframes", str(num_frames),
        "-q:v", "2",
        output_pattern,
        "-y",
    ]
    subprocess.run(cmd, capture_output=True, check=True)

    extracted = []
    for idx, frame_path in enumerate(sorted(out_dir.glob("frame_*.jpg"))):
        ts = round((idx / num_frames) * duration, 2)
        extracted.append({"frame_index": idx, "timestamp_sec": ts, "path": frame_path})
    return extracted


def extract_mono_audio(
    input_path: Path,
    output_wav_path: Path,
    sample_rate: int = 16000,
) -> Path | None:
    """Extract mono 16-bit PCM WAV at sample_rate. Returns None if no audio track exists."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg not found on PATH.")

    if not has_audio_stream(input_path):
        return None

    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-i", str(input_path),
        "-vn",
        "-ac", "1",
        "-ar", str(sample_rate),
        "-acodec", "pcm_s16le",
        str(output_wav_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg audio extraction failed: {proc.stderr[-500:]}")
    if not output_wav_path.exists() or output_wav_path.stat().st_size <= 44:
        return None
    return output_wav_path


def chunk_wav(
    wav_path: Path,
    chunk_seconds: float = 4.0,
    overlap_seconds: float = 1.0,
) -> list[dict[str, Any]]:
    """Slice mono 16-bit WAV into timestamped float32 chunks in [-1, 1]."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if n_frames == 0:
        return []

    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1)

    chunk_len = max(1, int(chunk_seconds * sr))
    step_len = max(1, int((chunk_seconds - overlap_seconds) * sr))

    chunks: list[dict[str, Any]] = []
    if len(audio) <= chunk_len:
        chunks.append({
            "start_sec": 0.0,
            "end_sec": round(len(audio) / sr, 3),
            "sample_rate": sr,
            "samples": audio,
        })
        return chunks

    start = 0
    while start < len(audio):
        end = min(start + chunk_len, len(audio))
        chunks.append({
            "start_sec": round(start / sr, 3),
            "end_sec": round(end / sr, 3),
            "sample_rate": sr,
            "samples": audio[start:end],
        })
        if end == len(audio):
            break
        start += step_len

    return chunks