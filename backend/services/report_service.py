"""
Downloadable PDF inspection report generator using ReportLab.
Includes inspection details, scores table, explainability visualization,
video timestamps (when applicable), priority triage rule, model info,
and clear uncertainty / prototype limitations.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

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

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def _resolve_output_path(url_path: str | None) -> Path | None:
    if not url_path:
        return None
    rel = url_path.lstrip("/")
    p = ROOT_DIR / rel
    return p if p.exists() else None


def generate_pdf_report(record: dict, model_metadata: dict) -> Path:
    reports_dir = ROOT_DIR / "outputs" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    iid = record["inspection_id"]
    pdf_path = reports_dir / f"{iid}_report.pdf"

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        rightMargin=0.6 * inch,
        leftMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleCustom",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=4,
    )
    sub_style = ParagraphStyle(
        "SubCustom",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#475569"),
        spaceAfter=10,
    )
    h2_style = ParagraphStyle(
        "H2Custom",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#1e293b"),
        spaceBefore=10,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "BodyCustom",
        parent=styles["Normal"],
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#1e293b"),
    )
    warn_style = ParagraphStyle(
        "WarnCustom",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#92400e"),
        backColor=colors.HexColor("#fef3c7"),
        borderPadding=6,
    )

    story = []
    story.append(Paragraph("RailwayInspectionAI — Track Surface Inspection Report", title_style))
    story.append(
        Paragraph(
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  Inspection ID: {iid}",
            sub_style,
        )
    )

    # Summary Table
    is_video = record["input_type"] == "video"
    if is_video:
        rows = [
            ["Input Type", "Video (Frame-Based Classification)"],
            ["Filename", record["filename"]],
            ["Inspection Timestamp", record["timestamp"]],
            ["Duration / FPS", f"{record['duration_sec']:.2f} s  @  {record['fps']:.2f} FPS"],
            ["Sampled Frames", f"{record['sampled_frames_count']} / {record['total_video_frames']} (interval={record['sample_interval_frames']})"],
            ["Dominant Class", record["dominant_class"]],
            ["Mean Confidence", f"{record['mean_confidence']*100:.2f}%"],
            ["Uncertain Frames", str(record["uncertain_frames_count"])],
            ["Screening Priority", record["overall_priority"]],
            ["Processing Time", f"{record['processing_time_sec']:.2f} s"],
        ]
        priority_reason = record["priority_reason"]
    else:
        rows = [
            ["Input Type", "Image Classification"],
            ["Filename", record["filename"]],
            ["Inspection Timestamp", record["timestamp"]],
            ["Predicted Defect Class", f"{record['predicted_class']} (Index {record['predicted_class_index']})"],
            ["Model Confidence", f"{record['confidence_percentage']:.2f}%"],
            ["Prediction Status", record["status"]],
            ["Top-1 vs Top-2 Margin", f"{record['top2_margin']*100:.2f}%"],
            ["Screening Priority", record["priority"]],
            ["Processing Time", f"{record['processing_time_ms']:.1f} ms"],
        ]
        priority_reason = record["priority_reason"]

    tbl = Table(rows, colWidths=[2.1 * inch, 4.9 * inch])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#0f172a")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(Paragraph("1. Inspection Summary", h2_style))
    story.append(tbl)
    story.append(Spacer(1, 6))
    story.append(Paragraph(f"<b>Priority Rationale:</b> {priority_reason}", body_style))

    # Image-specific sections: Scores + Grad-CAM
    if not is_video:
        story.append(Paragraph("2. Seven-Class Confidence Scores", h2_style))
        s_rows = [["Index", "Defect Class", "Score (0–1)", "Percentage"]]
        for sc in sorted(record["scores"], key=lambda x: -x["score"]):
            s_rows.append([str(sc["class_index"]), sc["class_name"], f"{sc['score']:.4f}", f"{sc['percentage']:.2f}%"])
        s_tbl = Table(s_rows, colWidths=[0.8 * inch, 2.7 * inch, 1.75 * inch, 1.75 * inch])
        s_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                    ("ALIGN", (0, 0), (0, -1), "CENTER"),
                    ("ALIGN", (2, 0), (-1, -1), "RIGHT"),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ]
            )
        )
        story.append(s_tbl)

        story.append(Paragraph("3. Input Image & Explainable AI (Grad-CAM)", h2_style))
        orig_p = _resolve_output_path(record.get("image_url"))
        ov_p = _resolve_output_path(record.get("overlay_url"))
        imgs_row = []
        captions = []
        if orig_p:
            imgs_row.append(RLImage(str(orig_p), width=3.2 * inch, height=2.2 * inch, kind="proportional"))
            captions.append("Original Uploaded Image")
        if ov_p:
            imgs_row.append(RLImage(str(ov_p), width=3.2 * inch, height=2.2 * inch, kind="proportional"))
            captions.append("YOLO26 Grad-CAM Overlay")
        if imgs_row:
            img_tbl = Table([imgs_row, captions], colWidths=[3.5 * inch] * len(imgs_row))
            img_tbl.setStyle(
                TableStyle(
                    [
                        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                        ("FONTSIZE", (0, 1), (-1, 1), 8),
                        ("TEXTCOLOR", (0, 1), (-1, 1), colors.HexColor("#475569")),
                    ]
                )
            )
            story.append(img_tbl)
            story.append(Spacer(1, 4))
        story.append(Paragraph(record.get("gradcam_note", ""), body_style))

    else:
        # Video class distribution + timestamp table (up to 40 sampled frames)
        story.append(Paragraph("2. Frame-Level Class Distribution", h2_style))
        d_rows = [["Defect Class", "Sampled Frame Count", "Note"]]
        for cls_name, cnt in sorted(record["class_frame_counts"].items(), key=lambda x: -x[1]):
            d_rows.append([cls_name, str(cnt), "Repeated frames do NOT imply distinct defects"])
        d_tbl = Table(d_rows, colWidths=[2.0 * inch, 1.8 * inch, 3.2 * inch])
        d_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ]
            )
        )
        story.append(d_tbl)

        story.append(Paragraph("3. Sampled Frame Timeline (first 40 entries)", h2_style))
        f_rows = [["Frame", "Timestamp", "Predicted Class", "Conf (%)", "Status", "Priority"]]
        for fr in record["frames"][:40]:
            f_rows.append([
                str(fr["frame_number"]),
                fr["timestamp_formatted"],
                fr["predicted_class"],
                f"{fr['confidence_percentage']:.1f}%",
                "Uncertain" if fr["is_uncertain"] else "OK",
                fr["priority"],
            ])
        f_tbl = Table(f_rows, colWidths=[0.7 * inch, 0.9 * inch, 1.45 * inch, 0.85 * inch, 1.1 * inch, 0.9 * inch])
        f_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.8),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
                ]
            )
        )
        story.append(f_tbl)

    # Model info
    story.append(Paragraph("4. Model Information", h2_style))
    m_rows = [
        ["Model", model_metadata.get("model_name", "YOLO26n Classification")],
        ["Base Weights", model_metadata.get("base_weights", "yolo26n-cls.pt")],
        ["Ultralytics / PyTorch", f"{model_metadata.get('ultralytics_version', 'N/A')} / {model_metadata.get('torch_version', 'N/A')}"],
        ["Trained On", model_metadata.get("trained_at", "N/A")],
        ["Image Size / Epochs", f"{model_metadata.get('img_size', 224)}px / {model_metadata.get('epochs_completed', 'N/A')} epochs"],
        ["Training Device", model_metadata.get("device_info", "CPU")],
    ]
    m_tbl = Table(m_rows, colWidths=[2.1 * inch, 4.9 * inch])
    m_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
            ]
        )
    )
    story.append(m_tbl)

    # Limitations & Disclaimer
    story.append(Paragraph("5. Uncertainty, Scope & Limitations", h2_style))
    disc = (
        "<b>IMPORTANT NOTICE:</b> This report is generated by a prototype computer-vision classifier trained on "
        "a small, imbalanced set of frame-extracted railway track recordings (including single-recording classes "
        "such as Cracks and Grooves). It performs <b>image/frame-level classification only</b> — it does NOT "
        "provide certified bounding-box localization, defect dimensions, temporal object tracking, or structural "
        "safety approval. Priority levels are transparent screening rules, not certified railway risk assessments. "
        "All flagged results must be verified by a qualified railway inspection engineer."
    )
    story.append(Paragraph(disc, warn_style))

    doc.build(story)
    return pdf_path
