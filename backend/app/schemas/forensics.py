from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


class ForensicAssessment(str, Enum):
    NO_STRONG_INDICATORS = "No strong manipulation indicators detected"
    SUSPICIOUS_INDICATORS = "Suspicious manipulation indicators detected"
    INCONCLUSIVE = "Inconclusive \u2014 insufficient or conflicting evidence"


_LEGACY_ASSESSMENT_MAP = {
    "no strong manipulation indicators detected": ForensicAssessment.NO_STRONG_INDICATORS,
    "suspicious manipulation indicators detected": ForensicAssessment.SUSPICIOUS_INDICATORS,
    "inconclusive - insufficient or conflicting evidence": ForensicAssessment.INCONCLUSIVE,
    "inconclusive \u2014 insufficient or conflicting evidence": ForensicAssessment.INCONCLUSIVE,
}


def _normalize_assessment(value: Any) -> Any:
    if isinstance(value, ForensicAssessment) or not isinstance(value, str):
        return value
    cleaned = (
        value.replace("├óΓé¼ΓÇ¥", "\u2014")
        .replace("ΓÇö", "\u2014")
        .strip()
        .rstrip(".")
        .lower()
    )
    return _LEGACY_ASSESSMENT_MAP.get(cleaned, value)


C2PAStatus = Literal["verified", "invalid", "missing"]


class JobStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class DetectorOutput(BaseModel):
    model_name: str
    model_version: str
    task: str
    raw_score: float = Field(..., ge=0.0, le=1.0)
    threshold: Optional[float] = None
    temperature: Optional[float] = None
    note: Optional[str] = None
    heatmap_url: Optional[str] = None


class FrameTimelinePoint(BaseModel):
    frame_index: int
    timestamp_sec: float
    raw_score: float = Field(..., ge=0.0, le=1.0)
    vision_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    face_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    has_face: Optional[bool] = None


class AudioTimelinePoint(BaseModel):
    start_sec: float
    end_sec: float
    score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    note: Optional[str] = None


class ProvenanceInfo(BaseModel):
    sha256: str
    uploaded_at: str
    processed_at: str
    exif: Dict[str, Any] = Field(default_factory=dict)
    c2pa_status: C2PAStatus = "missing"
    c2pa_details: Dict[str, Any] = Field(default_factory=dict)


class DetectorEntry(BaseModel):
    score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    version: str
    temperature: Optional[float] = None
    note: Optional[str] = None


class DetectorsContract(BaseModel):
    vision_v2: DetectorEntry
    face_v5_sbi: DetectorEntry
    video_gru: DetectorEntry
    audio_spoof: DetectorEntry
    tampering_ela: DetectorEntry


class AssessmentContract(BaseModel):
    label: ForensicAssessment
    disagreement_flag: bool = False
    reasons: List[str] = Field(default_factory=list)

    @field_validator("label", mode="before")
    @classmethod
    def _coerce_label(cls, v: Any) -> Any:
        return _normalize_assessment(v)


class ArtifactsContract(BaseModel):
    gradcam_url: Optional[str] = None
    ela_heatmap_url: Optional[str] = None
    frame_timeline: List[FrameTimelinePoint] = Field(default_factory=list)
    audio_timeline: List[AudioTimelinePoint] = Field(default_factory=list)


class ForensicReportSchema(BaseModel):
    # Existing fields (kept for full backwards compatibility)
    analysis_id: str
    created_at: datetime
    media_type: str
    sha256_hash: str
    metadata: Dict[str, Any]
    final_assessment: ForensicAssessment
    confidence_note: str
    detector_outputs: List[DetectorOutput]
    frame_timeline: Optional[List[FrameTimelinePoint]] = None
    agreement_summary: str
    limitations: List[str]
    heatmap_url: Optional[str] = None
    faces: List[Dict[str, Any]] = Field(default_factory=list)

    # New 6-feature shared API response contract fields (optional for old DB records)
    job_id: Optional[str] = None
    provenance: Optional[ProvenanceInfo] = None
    detectors: Optional[DetectorsContract] = None
    assessment: Optional[AssessmentContract] = None
    artifacts: Optional[ArtifactsContract] = None
    ela_heatmap_url: Optional[str] = None
    audio_timeline: Optional[List[AudioTimelinePoint]] = None
    disagreement_flag: bool = False
    disagreement_reasons: List[str] = Field(default_factory=list)

    @field_validator("final_assessment", mode="before")
    @classmethod
    def _coerce_assessment(cls, v: Any) -> Any:
        return _normalize_assessment(v)


class ClaudeExplanationResponse(BaseModel):
    explanation: str
    model: str


class JobStatusResponse(BaseModel):
    job_id: str
    status: JobStatus
    progress: str
    sha256_hash: str | None = None
    error: str | None = None
    result: dict | None = None