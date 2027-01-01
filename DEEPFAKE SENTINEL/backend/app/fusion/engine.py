from typing import Any

from app.core.config import settings
from app.schemas.forensics import AssessmentContract, DetectorOutput, ForensicAssessment


def _metadata_note(metadata: dict[str, Any]) -> str:
    if metadata.get("frames_sampled"):
        return f"Sampled {metadata['frames_sampled']} video frames."
    if metadata.get("media_kind") == "audio":
        return "Audio-only media analyzed (visual detectors not applicable)."
    if not metadata.get("exif_present"):
        return (
            "EXIF metadata absent (common in screenshots, messaging apps, "
            "social-media exports, and synthetic images)."
        )
    return f"EXIF metadata present (Software: {metadata.get('software') or 'None'})."


def _is_valid_score(score: float | None) -> bool:
    return score is not None


def fuse_multimodal_evidence(
    outputs: list[DetectorOutput] | None = None,
    metadata: dict[str, Any] | None = None,
    *,
    vision_score: float | None = None,
    face_score: float | None = None,
    video_gru_score: float | None = None,
    audio_spoof_score: float | None = None,
    ela_score: float | None = None,
    faces_detected: int | None = None,
    c2pa_status: str | None = None,
) -> dict[str, Any]:
    """
    Evidence-based multi-modal fusion with explicit conflict & uncertainty handling.
    Never averages detector scores; unloaded detectors (score=None) are excluded.
    """
    meta = dict(metadata or {})

    if outputs:
        by_task = {o.task: float(o.raw_score) for o in outputs}
        if vision_score is None:
            if "ai_generation" in by_task:
                vision_score = by_task["ai_generation"]
            elif "video_ai_generation_agg" in by_task:
                vision_score = by_task["video_ai_generation_agg"]
        if face_score is None:
            if "face_manipulation" in by_task:
                face_score = by_task["face_manipulation"]
            elif "video_face_manipulation_agg" in by_task:
                face_score = by_task["video_face_manipulation_agg"]
        if video_gru_score is None and "video_temporal_gru" in by_task:
            video_gru_score = by_task["video_temporal_gru"]
        if audio_spoof_score is None and "audio_spoof" in by_task:
            audio_spoof_score = by_task["audio_spoof"]
        if ela_score is None and "tampering_ela" in by_task:
            ela_score = by_task["tampering_ela"]

    if faces_detected is None:
        default_faces = 1 if (face_score is not None and face_score > 0.0) else 0
        faces_detected = int(meta.get("faces_detected", default_faces))
    else:
        faces_detected = int(faces_detected)

    c2pa_state = (c2pa_status or meta.get("c2pa_status") or "missing").lower()
    meta_msg = _metadata_note(meta)
    low_floor = settings.THRESHOLD_INCONCLUSIVE_LOW
    gap_limit = settings.THRESHOLD_DISAGREEMENT_GAP

    # Build active neural detector map (face detector is active only if >= 1 face detected)
    active_neural: dict[str, tuple[float, float]] = {}
    if _is_valid_score(vision_score):
        active_neural["vision_v2"] = (float(vision_score), settings.THRESHOLD_AI_SUSPICIOUS)
    if faces_detected > 0 and _is_valid_score(face_score):
        active_neural["face_v5_sbi"] = (float(face_score), settings.THRESHOLD_FACE_SUSPICIOUS)
    if _is_valid_score(video_gru_score):
        active_neural["video_gru"] = (
            float(video_gru_score),
            settings.THRESHOLD_VIDEO_GRU_SUSPICIOUS,
        )
    if _is_valid_score(audio_spoof_score):
        active_neural["audio_spoof"] = (
            float(audio_spoof_score),
            settings.THRESHOLD_AUDIO_SUSPICIOUS,
        )

    flagged_neural = {k: v[0] for k, v in active_neural.items() if v[0] >= v[1]}
    low_neural = {k: v[0] for k, v in active_neural.items() if v[0] < low_floor}
    gray_neural = {
        k: v[0] for k, v in active_neural.items() if low_floor <= v[0] < v[1]
    }
    ela_flagged = _is_valid_score(ela_score) and float(ela_score) >= settings.THRESHOLD_ELA_SUSPICIOUS

    reasons: list[str] = []
    disagreement = False

    # Case 0: No active neural detector produced a score (e.g., audio-only while model unloaded)
    if not active_neural:
        reasons.append("No trained neural detector is currently active for this media modality.")
        if ela_flagged:
            reasons.append(
                f"Only the uncalibrated ELA/noise heuristic flagged anomalies ({float(ela_score):.2f})."
            )
        if c2pa_state == "invalid":
            reasons.append("C2PA provenance manifest is present but failed validation.")
        return {
            "final_assessment": ForensicAssessment.INCONCLUSIVE,
            "agreement_summary": "Insufficient detector coverage to reach a reliable assessment.",
            "confidence_note": f"No neural detectors were available for this input. {meta_msg}",
            "disagreement_flag": False,
            "reasons": reasons,
            "assessment": AssessmentContract(
                label=ForensicAssessment.INCONCLUSIVE,
                disagreement_flag=False,
                reasons=reasons,
            ),
        }

    # --- Conflict checks ---
    # 1. Existing monotonic face-vs-whole-image rule
    if "face_v5_sbi" in flagged_neural and "vision_v2" in low_neural:
        disagreement = True
        reasons.append(
            f"Face detector flagged ({flagged_neural['face_v5_sbi']:.2f}) while "
            f"whole-image AI detector remained low ({low_neural['vision_v2']:.2f}). "
            "Can reflect eyewear/glare/compression or a localized face edit."
        )

    # 2. Temporal GRU vs frame-level visual detectors
    visual_frame_low = [
        k for k in ("vision_v2", "face_v5_sbi") if k in low_neural
    ]
    visual_frame_flagged = [
        k for k in ("vision_v2", "face_v5_sbi") if k in flagged_neural
    ]
    if "video_gru" in flagged_neural and visual_frame_low and not visual_frame_flagged:
        disagreement = True
        low_desc = ", ".join(f"{k}={low_neural[k]:.2f}" for k in visual_frame_low)
        reasons.append(
            f"Temporal Video GRU flagged ({flagged_neural['video_gru']:.2f}) while "
            f"frame-level detector(s) stayed low ({low_desc})."
        )
    elif "video_gru" in low_neural and visual_frame_flagged:
        disagreement = True
        flag_desc = ", ".join(f"{k}={flagged_neural[k]:.2f}" for k in visual_frame_flagged)
        reasons.append(
            f"Frame-level detector(s) flagged ({flag_desc}) while "
            f"temporal Video GRU stayed low ({low_neural['video_gru']:.2f})."
        )

    # 3. Cross-modal audio vs visual conflict
    visual_active = {k: v for k, v in active_neural.items() if k != "audio_spoof"}
    if visual_active and "audio_spoof" in active_neural:
        vis_flagged = any(k in flagged_neural for k in visual_active)
        vis_all_low = all(k in low_neural for k in visual_active)
        if "audio_spoof" in flagged_neural and vis_all_low:
            disagreement = True
            reasons.append(
                f"Audio spoof detector flagged ({flagged_neural['audio_spoof']:.2f}) while "
                "visual detectors remained low (possible voice-over/dubbed audio swap or conflict)."
            )
        elif vis_flagged and "audio_spoof" in low_neural:
            disagreement = True
            vis_desc = ", ".join(
                f"{k}={flagged_neural[k]:.2f}" for k in visual_active if k in flagged_neural
            )
            reasons.append(
                f"Visual detector(s) flagged ({vis_desc}) while audio spoof detector "
                f"remained low ({low_neural['audio_spoof']:.2f})."
            )

    # 4. Wide neural spread where one detector is flagged and another sits near zero
    if len(active_neural) >= 2 and not disagreement:
        scores_only = [v[0] for v in active_neural.values()]
        spread = max(scores_only) - min(scores_only)
        # Keep existing behavior where full-scene AI flag + low face score alone is allowed
        full_scene_only = (
            set(flagged_neural.keys()) == {"vision_v2"}
            and set(low_neural.keys()) == {"face_v5_sbi"}
        )
        if spread >= gap_limit and flagged_neural and low_neural and not full_scene_only:
            disagreement = True
            reasons.append(
                f"Significant score divergence across active detectors (spread: {spread:.2f})."
            )

    # 5. Uncalibrated ELA heuristic flags while all neural detectors stay below suspicion
    if ela_flagged and not flagged_neural:
        disagreement = True
        reasons.append(
            f"Uncalibrated ELA/noise heuristic flagged possible tampering ({float(ela_score):.2f}) "
            "without corroboration from neural detectors (may reflect re-encoding or sharp edges)."
        )

    # 6. Provenance (C2PA) conflicts
    if c2pa_state == "verified" and flagged_neural:
        disagreement = True
        flag_desc = ", ".join(f"{k}={s:.2f}" for k, s in flagged_neural.items())
        reasons.append(
            f"C2PA manifest verified, but neural detector(s) flagged anomalies ({flag_desc})."
        )
    elif c2pa_state == "invalid" and not flagged_neural:
        disagreement = True
        reasons.append(
            "C2PA manifest failed validation while neural detectors remained below suspicion threshold."
        )

    score_summary = ", ".join(f"{k}: {v[0]:.2f}" for k, v in active_neural.items())
    if ela_score is not None:
        score_summary += f", ela (heuristic): {float(ela_score):.2f}"
    peak = max(v[0] for v in active_neural.values())

    # Route conflicts to INCONCLUSIVE
    if disagreement:
        return {
            "final_assessment": ForensicAssessment.INCONCLUSIVE,
            "agreement_summary": f"Conflicting forensic signals detected ({score_summary}). Manual review recommended.",
            "confidence_note": f"{' '.join(reasons)} {meta_msg}",
            "disagreement_flag": True,
            "reasons": reasons,
            "assessment": AssessmentContract(
                label=ForensicAssessment.INCONCLUSIVE,
                disagreement_flag=True,
                reasons=reasons,
            ),
        }

    # Consistent suspicious indicators
    if len(flagged_neural) >= 2:
        reasons.append(
            f"Multiple neural detectors exceeded suspicion thresholds ({', '.join(f'{k}={v:.2f}' for k, v in flagged_neural.items())})."
        )
        if ela_flagged:
            reasons.append(
                f"Uncalibrated ELA/noise heuristic also elevated ({float(ela_score):.2f}), offering secondary corroboration."
            )
        return {
            "final_assessment": ForensicAssessment.SUSPICIOUS_INDICATORS,
            "agreement_summary": f"Multiple detectors flagged anomalies ({score_summary}).",
            "confidence_note": (
                f"Independent detectors exceed suspicion thresholds (peak neural score: {peak:.2f}). "
                f"Model scores represent anomaly indicators, not absolute proof. {meta_msg}"
            ),
            "disagreement_flag": False,
            "reasons": reasons,
            "assessment": AssessmentContract(
                label=ForensicAssessment.SUSPICIOUS_INDICATORS,
                disagreement_flag=False,
                reasons=reasons,
            ),
        }

    if len(flagged_neural) == 1:
        only_name, only_score = next(iter(flagged_neural.items()))
        if only_name == "vision_v2":
            face_ctx = "no face detected" if faces_detected == 0 else f"face_v5_sbi: {active_neural['face_v5_sbi'][0]:.2f}"
            if faces_detected > 0 and "face_v5_sbi" in low_neural:
                reasons.append(
                    f"Whole-image AI detector flagged ({only_score:.2f}) while face score stayed low ({face_ctx}); "
                    "common for full-scene synthetic images rather than face swaps."
                )
            else:
                reasons.append(
                    f"Whole-image AI detector exceeded suspicion threshold ({only_score:.2f}; {face_ctx})."
                )
            note = (
                f"Whole-image indicators exceed suspicion threshold (peak score: {peak:.2f}). "
                f"A low face score is common for full-scene AI images rather than face swaps. {meta_msg}"
            )
        else:
            reasons.append(f"{only_name} exceeded suspicion threshold ({only_score:.2f}).")
            note = f"Detector indicators exceed suspicion threshold (peak score: {peak:.2f}). {meta_msg}"

        if ela_flagged:
            reasons.append(
                f"Uncalibrated ELA/noise heuristic also elevated ({float(ela_score):.2f})."
            )
        return {
            "final_assessment": ForensicAssessment.SUSPICIOUS_INDICATORS,
            "agreement_summary": f"{only_name} flagged anomalies ({score_summary}).",
            "confidence_note": note,
            "disagreement_flag": False,
            "reasons": reasons,
            "assessment": AssessmentContract(
                label=ForensicAssessment.SUSPICIOUS_INDICATORS,
                disagreement_flag=False,
                reasons=reasons,
            ),
        }

    # Gray-zone uncertainty band
    if gray_neural:
        gray_desc = ", ".join(f"{k}={v:.2f}" for k, v in gray_neural.items())
        reasons.append(
            f"Score(s) fall inside the gray-zone uncertainty band ({gray_desc})."
        )
        return {
            "final_assessment": ForensicAssessment.INCONCLUSIVE,
            "agreement_summary": f"Scores fall inside the gray-zone uncertainty band ({score_summary}).",
            "confidence_note": (
                "Compression artifacts, eyewear occlusion, heavy filtering, or lighting "
                f"may be obscuring forensic cues. {meta_msg}"
            ),
            "disagreement_flag": False,
            "reasons": reasons,
            "assessment": AssessmentContract(
                label=ForensicAssessment.INCONCLUSIVE,
                disagreement_flag=False,
                reasons=reasons,
            ),
        }

    # All active detectors below gray-zone floor
    if faces_detected == 0 and "vision_v2" in active_neural:
        reasons.append("No face detected; facial manipulation check was skipped.")
        reasons.append("Active detector(s) remained below suspicion and uncertainty thresholds.")
        agreement = f"Whole-image detector remained below suspicion threshold ({score_summary}; no face detected)."
        note = (
            "No strong AI-generation indicators observed. Facial analysis was skipped because "
            f"no face was detected. Absence of indicators does not prove authenticity. {meta_msg}"
        )
    else:
        reasons.append("All active detectors remained below suspicion and uncertainty thresholds.")
        agreement = f"All active detectors remained below suspicion threshold ({score_summary})."
        note = (
            "No strong manipulation indicators observed. Absence of indicators does not prove "
            f"authenticity. {meta_msg}"
        )

    if c2pa_state == "verified":
        reasons.append("C2PA provenance manifest verified (contextual signal, not proof alone).")

    return {
        "final_assessment": ForensicAssessment.NO_STRONG_INDICATORS,
        "agreement_summary": agreement,
        "confidence_note": note,
        "disagreement_flag": False,
        "reasons": reasons,
        "assessment": AssessmentContract(
            label=ForensicAssessment.NO_STRONG_INDICATORS,
            disagreement_flag=False,
            reasons=reasons,
        ),
    }


def fuse_evidence(
    outputs: list[DetectorOutput], metadata: dict[str, Any]
) -> tuple[ForensicAssessment, str, str]:
    """Legacy tuple interface kept for backwards compatibility."""
    res = fuse_multimodal_evidence(outputs=outputs, metadata=metadata)
    return (
        res["final_assessment"],
        res["agreement_summary"],
        res["confidence_note"],
    )
