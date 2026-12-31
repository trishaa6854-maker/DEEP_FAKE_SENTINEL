from __future__ import annotations

from typing import Dict, Any, List, Optional


SUSPICIOUS_THRESHOLD = 0.65
CLEAN_THRESHOLD = 0.35
DISAGREEMENT_GAP = 0.35


def evaluate_evidence(
    vision_v2: Optional[float] = None,
    face_v5_sbi: Optional[float] = None,
    video_gru: Optional[float] = None,
    audio_spoof: Optional[float] = None,
    tampering_ela: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Aggregates independent module outputs without naively averaging unrelated tasks.
    Returns calibrated forensic wording + disagreement flag + reasons.
    """
    scores: Dict[str, float] = {}
    if vision_v2 is not None:
        scores["vision_v2"] = float(vision_v2)
    if face_v5_sbi is not None:
        scores["face_v5_sbi"] = float(face_v5_sbi)
    if video_gru is not None:
        scores["video_gru"] = float(video_gru)
    if audio_spoof is not None:
        scores["audio_spoof"] = float(audio_spoof)
    if tampering_ela is not None:
        scores["tampering_ela"] = float(tampering_ela)

    if not scores:
        return {
            "label": "Inconclusive — insufficient or conflicting evidence",
            "confidence_band": "low",
            "disagreement_flag": False,
            "reasons": ["No detector scores were available for assessment."],
        }

    reasons: List[str] = []
    disagreement_flag = False

    # Core visual conflict check: whole-image vs face-manipulation detector
    if vision_v2 is not None and face_v5_sbi is not None:
        gap = abs(vision_v2 - face_v5_sbi)
        if gap >= DISAGREEMENT_GAP:
            disagreement_flag = True
            reasons.append(
                f"Conflict between whole-image detector (vision_v2={vision_v2:.2f}) "
                f"and face detector (face_v5_sbi={face_v5_sbi:.2f})."
            )

    # Audio vs video conflict check
    visual_anchor = video_gru if video_gru is not None else face_v5_sbi
    if audio_spoof is not None and visual_anchor is not None:
        if abs(audio_spoof - visual_anchor) >= DISAGREEMENT_GAP:
            disagreement_flag = True
            reasons.append(
                f"Cross-modal mismatch between audio ({audio_spoof:.2f}) "
                f"and visual ({visual_anchor:.2f}) detectors."
            )

    # Collect strong signals
    suspicious_modules = [k for k, v in scores.items() if v >= SUSPICIOUS_THRESHOLD]
    clean_modules = [k for k, v in scores.items() if v <= CLEAN_THRESHOLD]
    uncertain_modules = [k for k, v in scores.items() if CLEAN_THRESHOLD < v < SUSPICIOUS_THRESHOLD]

    if suspicious_modules:
        reasons.append(f"Elevated manipulation indicators in: {', '.join(suspicious_modules)}.")
    if uncertain_modules:
        reasons.append(f"Borderline/ambiguous scores in: {', '.join(uncertain_modules)}.")

    if disagreement_flag:
        label = "Inconclusive — insufficient or conflicting evidence"
        confidence_band = "low"
    elif suspicious_modules:
        label = "Suspicious manipulation indicators detected"
        confidence_band = "high" if len(suspicious_modules) >= 2 else "medium"
    elif len(clean_modules) == len(scores):
        label = "No strong manipulation indicators detected"
        confidence_band = "high" if len(clean_modules) >= 2 else "medium"
    else:
        label = "Inconclusive — insufficient or conflicting evidence"
        confidence_band = "low"

    return {
        "label": label,
        "confidence_band": confidence_band,
        "disagreement_flag": disagreement_flag,
        "reasons": reasons,
    }
