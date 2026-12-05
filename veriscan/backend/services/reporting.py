"""PDF report generation with ReportLab Platypus.

The report intentionally repeats the limitations on every page footer and in a
dedicated section: the PDF is the artifact most likely to be forwarded without
context.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from backend.services.labels import display_label

INK = colors.HexColor("#0f172a")
SLATE = colors.HexColor("#475569")
MUTED = colors.HexColor("#64748b")
LINE = colors.HexColor("#e2e8f0")
SOFT = colors.HexColor("#f8fafc")
VERDICT_COLORS = {
    "authentic": colors.HexColor("#047857"),
    "ai_generated": colors.HexColor("#6d28d9"),
    "manipulated": colors.HexColor("#b45309"),
}


@dataclass(frozen=True)
class ReportData:
    job_id: str
    created_at: str
    filename: str
    label: str
    confidence: float
    probabilities: list[tuple[str, float]]
    preview_path: Path
    heatmap_path: Path
    metadata: dict[str, Any]
    model: dict[str, Any]
    limitations: list[str]
    disclaimer: str


def build_report(data: ReportData, output_path: str | Path) -> Path:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    styles = _build_styles()
    document = SimpleDocTemplate(
        str(destination),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=20 * mm,
        title=f"VeriScan AI report {data.job_id}",
        author="VeriScan AI",
        subject="Automated image authenticity screening (research prototype)",
    )

    content_width = document.width
    story: list[Any] = []

    # ---------------------------------------------------------------- header
    story.append(Paragraph("VeriScan AI", styles["Brand"]))
    story.append(Paragraph("Media forensics report — automated screening", styles["Subtitle"]))
    story.append(Spacer(1, 2 * mm))
    story.append(HRFlowable(width="100%", thickness=1, color=LINE))
    story.append(Spacer(1, 4 * mm))

    verdict_style = ParagraphStyle(
        "Verdict",
        parent=styles["Body"],
        fontName="Helvetica-Bold",
        fontSize=15,
        leading=18,
        textColor=VERDICT_COLORS.get(data.label, INK),
    )

    summary_rows = [
        [_label("Job ID", styles), Paragraph(escape(data.job_id), styles["Mono"])],
        [_label("Generated (UTC)", styles), Paragraph(escape(_pretty_time(data.created_at)), styles["Body"])],
        [_label("Submitted file", styles), Paragraph(escape(data.filename), styles["Body"])],
        [_label("SHA-256", styles), Paragraph(escape(_sha_from_metadata(data.metadata)), styles["Mono"])],
        [
            _label("Screening result", styles),
            Paragraph(
                f"{escape(display_label(data.label))}  ·  "
                f"{data.confidence * 100:.1f}% model confidence",
                verdict_style,
            ),
        ],
        [
            _label("Scope", styles),
            Paragraph(
                "Likelihood estimate from a trained classifier. This is not proof of "
                "authenticity, origin or tampering.",
                styles["Small"],
            ),
        ],
    ]
    story.append(_info_table(summary_rows, content_width))
    story.append(Spacer(1, 5 * mm))

    # ----------------------------------------------------------- probability
    story.append(Paragraph("Probability distribution", styles["H2"]))
    probability_rows = [[
        Paragraph("<b>Class</b>", styles["Body"]),
        Paragraph("<b>Probability</b>", styles["Body"]),
        Paragraph("<b>Visual bar</b>", styles["Body"]),
    ]]
    for label, probability in data.probabilities:
        bars = "#" * max(1, round(probability * 24)) if probability > 0.005 else "·"
        probability_rows.append([
            Paragraph(escape(display_label(label)), styles["Body"]),
            Paragraph(f"{probability * 100:.1f}%", styles["Body"]),
            Paragraph(f'<font color="#2563eb">{bars}</font>', styles["Bar"]),
        ])
    probability_table = Table(probability_rows, colWidths=[45 * mm, 28 * mm, content_width - 73 * mm])
    probability_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), SOFT),
            ("LINEBELOW", (0, 0), (-1, 0), 0.5, LINE),
            ("LINEBELOW", (0, 1), (-1, -1), 0.3, LINE),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ])
    )
    story.append(probability_table)
    story.append(Spacer(1, 5 * mm))

    # -------------------------------------------------------------- visuals
    story.append(Paragraph("Visual explanation (Grad-CAM)", styles["H2"]))
    story.append(Paragraph(
        "The heatmap marks image regions that most influenced the predicted class. "
        "It is coarse and model-dependent; it is not a tampering mask.",
        styles["Small"],
    ))
    story.append(Spacer(1, 2 * mm))
    image_cells = []
    for title, path in (("Original (preview)", data.preview_path), ("Grad-CAM overlay", data.heatmap_path)):
        image = _scaled_image(path, max_width=78 * mm, max_height=64 * mm)
        image_cells.append([Paragraph(escape(title), styles["Caption"]), image] if image else [Paragraph(escape(title), styles["Caption"])])
    if len(image_cells) == 2 and all(len(cell) == 2 for cell in image_cells):
        visual_table = Table(
            [[image_cells[0][0], image_cells[1][0]], [image_cells[0][1], image_cells[1][1]]],
            colWidths=[content_width / 2, content_width / 2],
        )
        visual_table.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ]))
        story.append(visual_table)
    else:
        for cell in image_cells:
            story.extend(cell)
    story.append(Spacer(1, 5 * mm))

    # ------------------------------------------------------------- metadata
    metadata = data.metadata
    story.append(Paragraph("Metadata analysis", styles["H2"]))
    meta_rows = [
        ("Format", str(metadata.get("format", "unknown"))),
        ("Dimensions", f"{metadata.get('width')} x {metadata.get('height')} px"),
        ("Color mode", str(metadata.get("mode", "unknown"))),
        ("File size", _human_size(int(metadata.get("size_bytes", 0)))),
        ("EXIF present", "Yes" if metadata.get("has_exif") else "No"),
        ("GPS metadata", "Present" if metadata.get("gps_present") else "Absent"),
        ("ICC profile", "Present" if metadata.get("has_icc_profile") else "Absent"),
    ]
    for key, value in (metadata.get("exif") or {}).items():
        meta_rows.append((str(key), str(value)))
    meta_table = Table(
        [[Paragraph(f"<b>{escape(label)}</b>", styles["Small"]), Paragraph(escape(value), styles["Small"])] for label, value in meta_rows],
        colWidths=[42 * mm, content_width - 42 * mm],
    )
    meta_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), SOFT),
        ("GRID", (0, 0), (-1, -1), 0.3, LINE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(meta_table)

    hints = metadata.get("hints") or []
    if hints:
        story.append(Spacer(1, 3 * mm))
        story.append(Paragraph("Generator/editor keywords (weak signal)", styles["H3"]))
        hint_rows = [[Paragraph("<b>Field</b>", styles["Small"]), Paragraph("<b>Keyword</b>", styles["Small"]), Paragraph("<b>Value (excerpt)</b>", styles["Small"])]]
        for hint in hints[:10]:
            hint_rows.append([
                Paragraph(escape(str(hint.get("field", ""))), styles["Small"]),
                Paragraph(escape(str(hint.get("keyword", ""))), styles["Small"]),
                Paragraph(escape(str(hint.get("value", ""))[:120]), styles["Small"]),
            ])
        hint_table = Table(hint_rows, colWidths=[32 * mm, 30 * mm, content_width - 62 * mm])
        hint_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), SOFT),
            ("GRID", (0, 0), (-1, -1), 0.3, LINE),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        story.append(hint_table)
        story.append(Paragraph(
            "These strings are copied verbatim from the file and can be added, edited or "
            "removed by anyone. Treat them as leads, not findings.",
            styles["Small"],
        ))

    observations = metadata.get("observations") or []
    if observations:
        story.append(Spacer(1, 3 * mm))
        for observation in observations:
            story.append(Paragraph(f"• {escape(str(observation))}", styles["Small"]))

    # ---------------------------------------------------------------- model
    story.append(Spacer(1, 5 * mm))
    story.append(Paragraph("Model and validation context", styles["H2"]))
    model = data.model
    metrics = model.get("validation_metrics") or {}
    model_rows = [
        ("Backbone", str(model.get("name", "unknown"))),
        ("Input resolution", f"{model.get('image_size', '?')} px"),
        ("Device", str(model.get("device", "unknown"))),
        ("Checkpoint", Path(str(model.get("checkpoint", ""))).name),
    ]
    if metrics.get("macro_f1") is not None:
        model_rows.append(("Validation macro-F1 (training dataset)", f"{float(metrics['macro_f1']):.4f}"))
    if metrics.get("accuracy") is not None:
        model_rows.append(("Validation accuracy (training dataset)", f"{float(metrics['accuracy']):.4f}"))
    model_table = Table(
        [[Paragraph(f"<b>{escape(label)}</b>", styles["Small"]), Paragraph(escape(value), styles["Small"])] for label, value in model_rows],
        colWidths=[58 * mm, content_width - 58 * mm],
    )
    model_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), SOFT),
        ("GRID", (0, 0), (-1, -1), 0.3, LINE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(model_table)
    if metrics:
        story.append(Spacer(1, 2 * mm))
        story.append(Paragraph(
            "Validation numbers describe the training dataset split only. They are not a "
            "guarantee of accuracy on this uploaded file or on unseen sources.",
            styles["Small"],
        ))

    # ---------------------------------------------------------- limitations
    story.append(Spacer(1, 6 * mm))
    story.append(Paragraph("Limitations", styles["H2"]))
    for item in data.limitations:
        story.append(Paragraph(f"• {escape(item)}", styles["Small"]))
    story.append(Spacer(1, 4 * mm))

    disclaimer = Table(
        [[Paragraph(f"<b>Important:</b> {escape(data.disclaimer)}", styles["Small"])]],
        colWidths=[content_width],
    )
    disclaimer.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fffbeb")),
        ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#f59e0b")),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(disclaimer)
    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph(
        "SHA-256 identifies this exact file; it says nothing about origin. "
        "Model outputs are uncalibrated probabilities.",
        styles["Small"],
    ))

    document.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return destination


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "Brand": ParagraphStyle(
            "Brand", parent=base["Title"], fontName="Helvetica-Bold",
            fontSize=22, leading=24, textColor=INK, alignment=0, spaceAfter=2,
        ),
        "Subtitle": ParagraphStyle(
            "Subtitle", parent=base["BodyText"], fontName="Helvetica",
            fontSize=10, leading=13, textColor=MUTED,
        ),
        "H2": ParagraphStyle(
            "H2", parent=base["Heading2"], fontName="Helvetica-Bold",
            fontSize=11.5, leading=14, textColor=INK, spaceBefore=2, spaceAfter=4,
        ),
        "H3": ParagraphStyle(
            "H3", parent=base["Heading3"], fontName="Helvetica-Bold",
            fontSize=9.5, leading=12, textColor=SLATE, spaceAfter=2,
        ),
        "Body": ParagraphStyle(
            "Body", parent=base["BodyText"], fontName="Helvetica",
            fontSize=9.5, leading=13, textColor=INK,
        ),
        "Small": ParagraphStyle(
            "Small", parent=base["BodyText"], fontName="Helvetica",
            fontSize=8.3, leading=11.2, textColor=SLATE,
        ),
        "Mono": ParagraphStyle(
            "Mono", parent=base["BodyText"], fontName="Courier",
            fontSize=7.8, leading=10.5, textColor=INK,
        ),
        "Caption": ParagraphStyle(
            "Caption", parent=base["BodyText"], fontName="Helvetica-Bold",
            fontSize=8.5, leading=11, textColor=SLATE, alignment=1, spaceAfter=3,
        ),
        "Bar": ParagraphStyle(
            "Bar", parent=base["BodyText"], fontName="Courier",
            fontSize=8.5, leading=11, textColor=colors.HexColor("#2563eb"),
        ),
    }


def _label(text: str, styles: dict[str, ParagraphStyle]) -> Paragraph:
    return Paragraph(f"<b>{escape(text)}</b>", styles["Small"])


def _info_table(rows: list[list[Any]], width: float) -> Table:
    table = Table(rows, colWidths=[38 * mm, width - 38 * mm])
    table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEBELOW", (0, 0), (-1, -2), 0.3, LINE),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (0, -1), 0),
    ]))
    return table


def _scaled_image(path: Path, max_width: float, max_height: float) -> RLImage | None:
    try:
        with PILImage.open(path) as image:
            width, height = image.size
    except (OSError, ValueError):
        return None
    if width <= 0 or height <= 0:
        return None
    scale = min(max_width / width, max_height / height)
    return RLImage(str(path), width=width * scale, height=height * scale)


def _sha_from_metadata(metadata: dict[str, Any]) -> str:
    value = str(metadata.get("sha256", ""))
    return value if value else "unavailable"


def _human_size(size_bytes: int) -> str:
    size = float(max(0, size_bytes))
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def _pretty_time(created_at: str) -> str:
    try:
        parsed = datetime.fromisoformat(created_at)
        return parsed.strftime("%Y-%m-%d %H:%M:%S UTC")
    except ValueError:
        return created_at


def _footer(canvas: Any, document: Any) -> None:
    canvas.saveState()
    canvas.setStrokeColor(LINE)
    canvas.setLineWidth(0.5)
    canvas.line(18 * mm, 15 * mm, A4[0] - 18 * mm, 15 * mm)
    canvas.setFont("Helvetica", 7.2)
    canvas.setFillColor(MUTED)
    canvas.drawString(
        18 * mm,
        10.5 * mm,
        "VeriScan AI · research screening output · not proof of authenticity",
    )
    canvas.drawRightString(A4[0] - 18 * mm, 10.5 * mm, f"Page {document.page}")
    canvas.restoreState()
