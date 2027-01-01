import hashlib
from fastapi import HTTPException, UploadFile

ALLOWED_MIMES = {
    "image": {"image/jpeg", "image/png", "image/webp"},
    "video": {"video/mp4", "video/quicktime", "video/webm", "video/x-msvideo", "video/x-matroska"},
    "audio": {"audio/wav", "audio/mpeg", "audio/mp4", "audio/flac", "audio/ogg", "audio/aac"},
}


def detect_mime_from_header(header: bytes) -> str | None:
    """Inspect binary magic bytes instead of trusting file extensions."""
    # Images
    if header.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return "image/webp"

    # RIFF containers (WAV audio / AVI video)
    if len(header) >= 12 and header[:4] == b"RIFF":
        subtype = header[8:12]
        if subtype == b"WAVE":
            return "audio/wav"
        if subtype == b"AVI ":
            return "video/x-msvideo"

    # ISO BMFF containers (MP4, MOV, M4A/M4B/M4P)
    if len(header) >= 12 and header[4:8] == b"ftyp":
        brand = header[8:12]
        if brand == b"qt  ":
            return "video/quicktime"
        if brand in (b"M4A ", b"M4B ", b"M4P "):
            return "audio/mp4"
        return "video/mp4"

    # Matroska / WebM (EBML header)
    if header.startswith(b"\x1a\x45\xdf\xa3"):
        if b"webm" in header[:64].lower():
            return "video/webm"
        return "video/x-matroska"

    # Audio formats
    if header.startswith(b"fLaC"):
        return "audio/flac"
    if header.startswith(b"OggS"):
        return "audio/ogg"
    if header.startswith(b"ID3"):
        return "audio/mpeg"
    if len(header) >= 2 and header[0] == 0xFF:
        if header[1] in (0xF1, 0xF9):
            return "audio/aac"
        if header[1] in (0xFB, 0xF3, 0xF2):
            return "audio/mpeg"

    return None


async def validate_and_hash_upload(
    file: UploadFile, expected_kind: str, max_bytes: int
) -> tuple[bytes, str, str]:
    if expected_kind not in ALLOWED_MIMES:
        raise ValueError(f"Unsupported expected_kind: {expected_kind}")

    # Stream in 1 MB chunks so oversized uploads fail early before buffering everything
    chunks: list[bytes] = []
    total = 0
    hasher = hashlib.sha256()

    while chunk := await file.read(1024 * 1024):
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(status_code=413, detail="File exceeds maximum allowed size.")
        hasher.update(chunk)
        chunks.append(chunk)

    if total == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    content = b"".join(chunks)
    detected_mime = detect_mime_from_header(content[:64])
    allowed = ALLOWED_MIMES[expected_kind]

    if detected_mime not in allowed:
        raise HTTPException(
            status_code=415,
            detail=f"Invalid file signature. Expected {expected_kind}, detected {detected_mime or 'unknown binary'}.",
        )

    return content, hasher.hexdigest(), detected_mime