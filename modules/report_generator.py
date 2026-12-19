"""PDF forensic screening report generator using ReportLab."""

from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import Any

import numpy as np
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

import config


def _array_to_rl_image(arr: np.ndarray, max_width: float = 2.9 * inch, max_height: float = 2.4 * inch) -> RLImage:
    """Convert an RGB/grayscale numpy array to a scaled ReportLab Image flowable."""
    pil_img = Image.fromarray(arr.astype(np.uint8))
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)
    w, h = pil_img.size
    scale = min(max_width / max(w, 1), max_height / max(h, 1))
    return RLImage(buf, width=w * scale, height=h * scale)


def generate_pdf_report(
    file_name: str,
    analysis_result: dict[str, Any],
    analyzed_at: datetime | None = None,
) -> bytes:
    """Generate a downloadable PDF screening report in memory.

    Uploaded documents are processed in memory and are not permanently stored.
    """
    timestamp = analyzed_at or datetime.now(timezone.utc)
    timestamp_str = timestamp.strftime("%Y-%m-%d %H:%M:%S UTC")

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title=f"{config.PROJECT_NAME} Forensic Report",
    )

    styles = getSampleStyleSheet()
    navy = colors.HexColor("#0F294A")
    blue_accent = colors.HexColor("#1E40AF")
    light_bg = colors.HexColor("#F1F5F9")
    border_col = colors.HexColor("#CBD5E1")
    warn_bg = colors.HexColor("#FEF3C7")
    warn_border = colors.HexColor("#D97706")

    title_style = ParagraphStyle(
        "DocuTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.white,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "DocuSub",
        parent=styles["Normal"],
        fontSize=10,
        textColor=colors.HexColor("#DBEAFE"),
    )
    section_style = ParagraphStyle(
        "DocuSection",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=navy,
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "DocuBody",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#1E293B"),
    )
    small_style = ParagraphStyle(
        "DocuSmall",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#334155"),
    )

    story: list[Any] = []

    # Header banner
    header_table = Table(
        [
            [Paragraph(f"<b>{config.PROJECT_NAME}</b>", title_style)],
            [Paragraph(f"{config.PROJECT_SUBTITLE} — Forensic Screening Report", subtitle_style)],
        ],
        colWidths=[7.0 * inch],
    )
    header_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), navy),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                ("TOPPADDING", (0, 0), (0, 0), 12),
                ("BOTTOMPADDING", (0, 1), (0, 1), 12),
            ]
        )
    )
    story.append(header_table)
    story.append(Spacer(1, 12))

    # Summary metadata table
    prep = analysis_result["artifacts"]["preprocessing"]
    orig_w, orig_h = prep["original_size"]
    score = analysis_result.get("suspiciousness_score")
    score_text = f"{score:.2f} / 100 (Synthetic ML Score)" if score is not None else "N/A (Model not trained)"
    cls_label = analysis_result.get("classification_label", "Unavailable")

    summary_rows = [
        ["Analysis Date & Time", timestamp_str],
        ["Uploaded File Name", file_name],
        ["Original Image Dimensions", f"{orig_w} x {orig_h} px"],
        ["Screening Result", Paragraph(f"<b>{cls_label}</b>", body_style)],
        ["Suspiciousness Score", score_text],
    ]
    summary_table = Table(summary_rows, colWidths=[2.1 * inch, 4.9 * inch])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), light_bg),
                ("TEXTCOLOR", (0, 0), (0, -1), navy),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                ("GRID", (0, 0), (-1, -1), 0.5, border_col),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(summary_table)
    story.append(Spacer(1, 8))

    # Score note
    if analysis_result.get("score_interpretation_note"):
        story.append(Paragraph(analysis_result["score_interpretation_note"], small_style))
        story.append(Spacer(1, 6))

    # Forensic observations
    story.append(Paragraph("Image-Forensics Observations", section_style))
    observations = analysis_result.get("observations", [])
    if observations:
        for obs in observations:
            story.append(Paragraph(f"• {obs}", body_style))
            story.append(Spacer(1, 3))
    else:
        story.append(Paragraph("No model observations available.", body_style))

    # Visualizations (Original vs ELA Heatmap)
    story.append(Paragraph("Visual Forensic Screening (Original vs. ELA Heatmap)", section_style))
    orig_rl = _array_to_rl_image(prep["resized_rgb"])
    ela_rl = _array_to_rl_image(analysis_result["artifacts"]["ela"]["ela_heatmap_rgb"])

    vis_table = Table(
        [
            [
                Paragraph("<b>Normalized Input Document</b>", small_style),
                Paragraph("<b>Error Level Analysis (ELA) Heatmap</b>", small_style),
            ],
            [orig_rl, ela_rl],
        ],
        colWidths=[3.5 * inch, 3.5 * inch],
    )
    vis_table.setStyle(
        TableStyle(
            [
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BOX", (0, 0), (-1, -1), 0.5, border_col),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, border_col),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(vis_table)
    story.append(Spacer(1, 8))

    # Key extracted forensic metrics table
    story.append(Paragraph("Extracted Forensic Feature Summary", section_style))
    features = analysis_result.get("features", {})
    selected_keys = [
        ("ELA Mean Intensity", "ela_mean"),
        ("ELA Block Inconsistency", "ela_block_inconsistency"),
        ("Noise Mean Residual", "noise_mean"),
        ("Noise Block Inconsistency", "noise_block_inconsistency"),
        ("Laplacian Variance (Sharpness)", "laplacian_variance"),
        ("Edge Density", "edge_density"),
        ("Image Entropy", "image_entropy"),
        ("ORB Copy-Move Matches", "copy_move_match_count"),
    ]
    feat_rows = [["Forensic Metric", "Measured Value"]]
    for label, key in selected_keys:
        val = features.get(key, 0.0)
        feat_rows.append([label, f"{val:.4f}"])

    feat_table = Table(feat_rows, colWidths=[3.8 * inch, 3.2 * inch])
    feat_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), blue_accent),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, border_col),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_bg]),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(feat_table)
    story.append(Spacer(1, 12))

    # Limitations & Disclaimer box
    story.append(Paragraph("Important Limitations & Legal Disclaimer", section_style))
    disclaimer_items = (
        f"<b>Limitations:</b> ELA highlights compression differences rather than definitive edits "
        f"(sharp text, PNG-to-JPEG conversions, and prior saves affect results). ORB copy-move "
        f"matching is heuristic and can produce false positives on repeated fonts, lines, or logos. "
        f"The machine learning classifier was trained exclusively on synthetic document images.<br/><br/>"
        f"<b>Disclaimer:</b> {config.DISCLAIMER_TEXT}"
    )
    disc_table = Table([[Paragraph(disclaimer_items, small_style)]], colWidths=[7.0 * inch])
    disc_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), warn_bg),
                ("BOX", (0, 0), (-1, -1), 1.0, warn_border),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(disc_table)

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()
