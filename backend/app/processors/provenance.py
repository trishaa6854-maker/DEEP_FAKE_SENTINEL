from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any, Dict

from PIL import ExifTags, Image


def inspect_provenance(file_bytes: bytes, filename: str = "") -> Dict[str, Any]:
    """
    Lightweight pre-ML Media Provenance Sentinel.
    Checks SHA-256 hash, EXIF metadata, and C2PA / Content Credentials markers.
    """
    sha256_hash = hashlib.sha256(file_bytes).hexdigest()
    result: Dict[str, Any] = {
        "sha256_hash": sha256_hash,
        "exif_present": False,
        "software": None,
        "camera_make": None,
        "c2pa_present": False,
        "c2pa_status": "not_found",
        "c2pa_hint": None,
    }

    # 1. Basic EXIF inspection (images)
    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            result["format"] = img.format
            result["width"] = img.width
            result["height"] = img.height
            exif = img.getexif()
            if exif:
                result["exif_present"] = True
                for tag_id, val in exif.items():
                    tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                    if tag_name == "Software":
                        result["software"] = str(val)
                    elif tag_name == "Make":
                        result["camera_make"] = str(val)
    except Exception:
        pass

    # 2. Fast binary C2PA / JUMBF Content Credentials marker scan
    lower_bytes = file_bytes.lower()
    if b"c2pa" in lower_bytes or b"urn:uuid:d8fec3d6-1b0e-483c-9297-5828877ec481" in lower_bytes:
        result["c2pa_present"] = True
        result["c2pa_status"] = "marker_detected"
        result["c2pa_hint"] = "C2PA/JUMBF manifest marker found in file bytes (signature not yet cryptographically verified)."

    # Optional: full cryptographic verification if c2pa-python is installed
    if result["c2pa_present"]:
        try:
            import c2pa  # type: ignore

            ext = Path(filename).suffix.lower() or ".jpg"
            reader = c2pa.Reader.from_stream(io.BytesIO(file_bytes), format=ext.lstrip("."))
            manifest_json = reader.json()
            if manifest_json:
                result["c2pa_status"] = "manifest_parsed"
        except ImportError:
            pass
        except Exception as exc:
            result["c2pa_status"] = "verification_error"
            result["c2pa_hint"] = f"C2PA marker present but could not verify: {exc}"

    return result
