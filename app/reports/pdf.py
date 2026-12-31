from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from app.core.config import settings
from app.schemas.forensics import ForensicAssessment, ForensicReportSchema


def _pdf_text(value: Any) -> str:
    """XML-escape dynamic text and normalize legacy encoding artifacts for ReportLab."""
    text = str(value) if value is not None else "—"
    text = text.replace("├óΓé¼ΓÇ¥", "\u2014").replace("ΓÇö", "\u2014")
    cleaned = "".join(
        ch if (ch in ("\n", "\t") or 32 <= ord(ch) <= 0xFFFF) else ""
        for ch in text
    )
    return escape(cleaned).replace("\n", "<br/>")


def _fmt_score(score: float | None) -> str:
    return f"{score:.4f}" if score is not None else "N/A"


def _resolve_heatmap_path(url: str | None) -> Path | None:
    if not url:
        return None
    filename = Path(url).name
    if not filename:
        return None
    candidate = settings.HEATMAP_DIR / filename
    return candidate if candidate.is_file() else None


def _fit_image(path: Path, max_w: float, max_h: float) -> RLImage | None:
    try:
        img_reader = ImageReader(str(path))
        iw, ih = img_reader.getSize()
        if iw <= 0 or ih <= 0:
            return None
        scale = min(max_w / iw, max_h / ih)
        return RLImage(str(path), width=iw * scale, height=ih * scale)
    except Exception:
        return None


def _assessment_palette(label: ForensicAssessment) -> tuple[colors.Color, colors.Color, colors.Color]:
    if label == ForensicAssessment.SUSPICIOUS_INDICATORS:
        return (
            colors.HexColor("#FEF2F2"),
            colors.HexColor("#DC2626"),
            colors.HexColor("#991B1B"),
        )
    if label == ForensicAssessment.INCONCLUSIVE:
        return (
            colors.HexColor("#FFFBEB"),
            colors.HexColor("#D97706"),
            colors.HexColor("#92400E"),
        )
    return (
        colors.HexColor("#F0FDF4"),
        colors.HexColor("#16A34A"),
        colors.HexColor("#166534"),
    )


def build_pdf_report(report: ForensicReportSchema, pdf_path: Path) -> Path:
    pdf_path = Path(pdf_path)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    margin_lr = 16 * mm
    usable_w = A4[0] - (2 * margin_lr)

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=margin_lr,
        rightMargin=margin_lr,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"Sentinel Core Report - {report.analysis_id[:8]}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "SentinelTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=15,
        leading=18,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=2,
    )
    subtitle_style = ParagraphStyle(
        "SentinelSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#475569"),
        spaceAfter=10,
    )
    section_style = ParagraphStyle(
        "SentinelSection",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=10.5,
        leading=13,
        textColor=colors.HexColor("#1E293B"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "SentinelBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#1E293B"),
    )
    cell_style = ParagraphStyle(
        "SentinelCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        leading=10.5,
        textColor=colors.HexColor("#1E293B"),
    )
    cell_bold_style = ParagraphStyle(
        "SentinelCellBold",
        parent=cell_style,
        fontName="Helvetica-Bold",
    )
    header_cell_style = ParagraphStyle(
        "SentinelHeaderCell",
        parent=cell_style,
        fontName="Helvetica-Bold",
        textColor=colors.white,
    )
    note_style = ParagraphStyle(
        "SentinelNote",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=7.5,
        leading=10,
        textColor=colors.HexColor("#475569"),
        spaceAfter=3,
    )

    story: list[Any] = []

    # 1. Header
    story.append(Paragraph("SENTINEL CORE \u2014 FORENSIC ANALYSIS REPORT", title_style))
    story.append(
        Paragraph(
            f"Multi-modal forensic indicator report &nbsp;|&nbsp; Generated { _pdf_text(report.created_at.isoformat()) }",
            subtitle_style,
        )
    )

    # 2. Case Metadata & Integrity
    meta_rows = [
        [Paragraph("Analysis ID", cell_bold_style), Paragraph(_pdf_text(report.analysis_id), cell_style)],
        [Paragraph("Media Type", cell_bold_style), Paragraph(_pdf_text(report.media_type), cell_style)],
        [Paragraph("SHA-256 Hash", cell_bold_style), Paragraph(_pdf_text(report.sha256_hash), cell_style)],
    ]
    if report.job_id and report.job_id != report.analysis_id:
        meta_rows.insert(
            1,
            [Paragraph("Job ID", cell_bold_style), Paragraph(_pdf_text(report.job_id), cell_style)],
        )
    meta_table = Table(meta_rows, colWidths=[34 * mm, usable_w - 34 * mm])
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(meta_table)
    story.append(Spacer(1, 6))

    # 3. Final Assessment & Conflict Status
    bg_col, border_col, txt_col = _assessment_palette(report.final_assessment)
    assess_heading_style = ParagraphStyle(
        "AssessHeading",
        parent=body_style,
        fontName="Helvetica-Bold",
        fontSize=10.5,
        leading=13,
        textColor=txt_col,
        spaceAfter=3,
    )

    disagreement_flag = bool(
        report.disagreement_flag
        or (report.assessment is not None and report.assessment.disagreement_flag)
    )
    reasons = list(report.disagreement_reasons or [])
    if not reasons and report.assessment is not None:
        reasons = list(report.assessment.reasons or [])

    assess_lines = [
        Paragraph(_pdf_text(report.final_assessment.value), assess_heading_style),
        Paragraph(
            f"<b>Disagreement Flag:</b> {'YES \u2014 conflicting evidence (manual review recommended)' if disagreement_flag else 'No'}",
            body_style,
        ),
        Spacer(1, 2),
        Paragraph(f"<b>Agreement Summary:</b> {_pdf_text(report.agreement_summary)}", body_style),
        Spacer(1, 2),
        Paragraph(f"<b>Confidence Note:</b> {_pdf_text(report.confidence_note)}", body_style),
    ]
    if reasons:
        assess_lines.append(Spacer(1, 3))
        assess_lines.append(Paragraph("<b>Key Reasons:</b>", body_style))
        for reason in reasons:
            assess_lines.append(Paragraph(f"\u2022 {_pdf_text(reason)}", cell_style))

    assess_box = Table([[assess_lines]], colWidths=[usable_w])
    assess_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg_col),
                ("BOX", (0, 0), (-1, -1), 1.0, border_col),
                ("LINEBEFORE", (0, 0), (0, -1), 3.0, border_col),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(assess_box)

    # 4. Provenance (C2PA + EXIF)
    story.append(Paragraph("Provenance &amp; Metadata", section_style))
    prov = report.provenance
    exif_src = (prov.exif if prov and prov.exif else None) or report.metadata.get("exif") or {}
    c2pa_status = prov.c2pa_status if prov else str(report.metadata.get("c2pa_status", "missing"))
    c2pa_details = prov.c2pa_details if prov else (report.metadata.get("c2pa_details") or {})

    c2pa_summary = c2pa_status.upper()
    if c2pa_details.get("claim_generator"):
        c2pa_summary += f" (generator: {c2pa_details['claim_generator']})"
    elif c2pa_details.get("reason"):
        c2pa_summary += f" ({c2pa_details['reason']})"
    elif c2pa_details.get("error"):
        c2pa_summary += f" ({c2pa_details['error']})"

    exif_parts = []
    for key in ("Make", "Model", "Software", "DateTimeOriginal"):
        val = exif_src.get(key)
        if val:
            exif_parts.append(f"{key}: {val}")
    if not exif_parts:
        if report.metadata.get("software"):
            exif_parts.append(f"Software: {report.metadata['software']}")
        if report.metadata.get("camera_make"):
            exif_parts.append(f"Make: {report.metadata['camera_make']}")
    exif_text = "; ".join(exif_parts) if exif_parts else "No camera/software EXIF tags present."

    prov_rows = [
        [Paragraph("C2PA Status", cell_bold_style), Paragraph(_pdf_text(c2pa_summary), cell_style)],
        [Paragraph("EXIF Summary", cell_bold_style), Paragraph(_pdf_text(exif_text), cell_style)],
    ]
    if prov:
        prov_rows.append(
            [
                Paragraph("Timestamps", cell_bold_style),
                Paragraph(
                    _pdf_text(f"Uploaded: {prov.uploaded_at} | Processed: {prov.processed_at}"),
                    cell_style,
                ),
            ]
        )
    if report.metadata.get("frames_sampled"):
        prov_rows.append(
            [
                Paragraph("Video Sampling", cell_bold_style),
                Paragraph(
                    _pdf_text(
                        f"Frames sampled: {report.metadata.get('frames_sampled')} | "
                        f"Frames with faces: {report.metadata.get('frames_with_faces', 0)}"
                    ),
                    cell_style,
                ),
            ]
        )

    prov_table = Table(prov_rows, colWidths=[34 * mm, usable_w - 34 * mm])
    prov_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F8FAFC")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(prov_table)

    # 5. Detector Outputs Table
    story.append(Paragraph("Detector Outputs", section_style))
    det_header = [
        Paragraph("Detector", header_cell_style),
        Paragraph("Score", header_cell_style),
        Paragraph("Version", header_cell_style),
        Paragraph("Temp", header_cell_style),
        Paragraph("Notes", header_cell_style),
    ]
    det_rows: list[list[Any]] = [det_header]

    if report.detectors is not None:
        contract_items = [
            ("vision_v2", report.detectors.vision_v2),
            ("face_v5_sbi", report.detectors.face_v5_sbi),
            ("video_gru", report.detectors.video_gru),
            ("audio_spoof", report.detectors.audio_spoof),
            ("tampering_ela", report.detectors.tampering_ela),
        ]
        for det_id, entry in contract_items:
            temp_str = f"{entry.temperature}" if entry.temperature is not None else "—"
            det_rows.append(
                [
                    Paragraph(_pdf_text(det_id), cell_bold_style),
                    Paragraph(_pdf_text(_fmt_score(entry.score)), cell_style),
                    Paragraph(_pdf_text(entry.version), cell_style),
                    Paragraph(_pdf_text(temp_str), cell_style),
                    Paragraph(_pdf_text(entry.note or "—"), cell_style),
                ]
            )
    else:
        for d in report.detector_outputs:
            temp_str = f"{d.temperature}" if d.temperature is not None else "—"
            det_rows.append(
                [
                    Paragraph(_pdf_text(f"{d.model_name} [{d.task}]"), cell_bold_style),
                    Paragraph(_pdf_text(_fmt_score(d.raw_score)), cell_style),
                    Paragraph(_pdf_text(d.model_version), cell_style),
                    Paragraph(_pdf_text(temp_str), cell_style),
                    Paragraph(_pdf_text(d.note or "—"), cell_style),
                ]
            )

    det_table = Table(
        det_rows,
        colWidths=[28 * mm, 20 * mm, 34 * mm, 14 * mm, usable_w - 96 * mm],
        repeatRows=1,
    )
    det_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(det_table)

    # 6. Visual Artifacts (Grad-CAM + ELA Heatmaps)
    gradcam_url = (report.artifacts.gradcam_url if report.artifacts else None) or report.heatmap_url
    ela_url = (report.artifacts.ela_heatmap_url if report.artifacts else None) or report.ela_heatmap_url
    gradcam_path = _resolve_heatmap_path(gradcam_url)
    ela_path = _resolve_heatmap_path(ela_url)

    visuals: list[tuple[str, RLImage]] = []
    img_max_w = (usable_w / 2) - 8 * mm
    img_max_h = 62 * mm
    if gradcam_path:
        rl_cam = _fit_image(gradcam_path, img_max_w, img_max_h)
        if rl_cam:
            visuals.append(("Grad-CAM Attribution Overlay", rl_cam))
    if ela_path:
        rl_ela = _fit_image(ela_path, img_max_w, img_max_h)
        if rl_ela:
            visuals.append(("ELA / Tampering Heatmap (Heuristic)", rl_ela))

    if visuals:
        story.append(Paragraph("Visual Evidence Heatmaps", section_style))
        if len(visuals) == 2:
            img_rows = [
                [
                    Paragraph(visuals[0][0], cell_bold_style),
                    Paragraph(visuals[1][0], cell_bold_style),
                ],
                [visuals[0][1], visuals[1][1]],
            ]
            img_table = Table(img_rows, colWidths=[usable_w / 2, usable_w / 2])
        else:
            img_rows = [
                [Paragraph(visuals[0][0], cell_bold_style)],
                [visuals[0][1]],
            ]
            img_table = Table(img_rows, colWidths=[usable_w])
        img_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("ALIGN", (0, 1), (-1, 1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(img_table)

    # 7. Video Frame Timeline
    frame_timeline = (
        report.artifacts.frame_timeline
        if (report.artifacts and report.artifacts.frame_timeline)
        else report.frame_timeline
    ) or []
    if frame_timeline:
        story.append(Paragraph("Video Frame Timeline", section_style))
        ft_rows: list[list[Any]] = [
            [
                Paragraph("Frame", header_cell_style),
                Paragraph("Time (s)", header_cell_style),
                Paragraph("Combined", header_cell_style),
                Paragraph("Vision", header_cell_style),
                Paragraph("Face", header_cell_style),
                Paragraph("Face Seen", header_cell_style),
            ]
        ]
        for pt in frame_timeline[:24]:
            has_face_str = (
                "Yes" if pt.has_face is True else ("No" if pt.has_face is False else "—")
            )
            ft_rows.append(
                [
                    Paragraph(str(pt.frame_index), cell_style),
                    Paragraph(f"{pt.timestamp_sec:.2f}", cell_style),
                    Paragraph(_fmt_score(pt.raw_score), cell_style),
                    Paragraph(_fmt_score(pt.vision_score), cell_style),
                    Paragraph(_fmt_score(pt.face_score), cell_style),
                    Paragraph(has_face_str, cell_style),
                ]
            )
        ft_table = Table(
            ft_rows,
            colWidths=[16 * mm, 24 * mm, 26 * mm, 26 * mm, 26 * mm, usable_w - 118 * mm],
            repeatRows=1,
        )
        ft_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#334155")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        story.append(ft_table)

    # 8. Audio Chunk Timeline
    audio_timeline = (
        report.artifacts.audio_timeline
        if (report.artifacts and report.artifacts.audio_timeline)
        else report.audio_timeline
    ) or []
    if audio_timeline:
        story.append(Paragraph("Audio Chunk Timeline", section_style))
        at_rows: list[list[Any]] = [
            [
                Paragraph("Start (s)", header_cell_style),
                Paragraph("End (s)", header_cell_style),
                Paragraph("Score", header_cell_style),
                Paragraph("Note", header_cell_style),
            ]
        ]
        for chunk in audio_timeline[:25]:
            at_rows.append(
                [
                    Paragraph(f"{chunk.start_sec:.2f}", cell_style),
                    Paragraph(f"{chunk.end_sec:.2f}", cell_style),
                    Paragraph(_fmt_score(chunk.score), cell_style),
                    Paragraph(_pdf_text(chunk.note or "—"), cell_style),
                ]
            )
        at_table = Table(
            at_rows,
            colWidths=[24 * mm, 24 * mm, 24 * mm, usable_w - 72 * mm],
            repeatRows=1,
        )
        at_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#334155")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        story.append(at_table)

    # 9. Limitations & Interpretation Disclaimer
    story.append(Paragraph("Limitations &amp; Forensic Disclaimer", section_style))
    for item in report.limitations:
        story.append(Paragraph(f"\u2022 {_pdf_text(item)}", note_style))
    story.append(
        Paragraph(
            "\u2022 Absence of detected anomalies does not prove authenticity; "
            "uncalibrated heuristics (such as ELA) and prototype scores are not probabilities.",
            note_style,
        )
    )

    doc.build(story)
    return pdf_path