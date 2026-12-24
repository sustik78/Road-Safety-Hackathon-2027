"""CSV export and one-page PDF report."""

from __future__ import annotations

import html
import io
import math
from datetime import datetime

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from . import config

SPOT_COLUMNS = [
    "added_at",
    "location_name",
    "latitude",
    "longitude",
    "lighting",
    "target",
    "road_speed_kmh",
    "verdict_code",
    "verdict",
    "detection_time_s",
    "detection_distance_m",
    "stopping_distance_m",
    "max_safe_speed_kmh",
    "margin_pct",
    "confidence",
    "frames_required",
    "notes",
    "model",
    "is_demo",
    "disclaimer",
]

_STATUS_COLORS = {
    "red": colors.HexColor(config.VERDICT_COLORS["red"]),
    "amber": colors.HexColor(config.VERDICT_COLORS["amber"]),
    "green": colors.HexColor(config.VERDICT_COLORS["green"]),
    "insufficient": colors.HexColor(config.VERDICT_COLORS["insufficient"]),
}


def spots_to_csv(rows) -> str:
    """Return the spot log as CSV text. Every row carries the screening disclaimer."""
    if not rows:
        df = pd.DataFrame(columns=SPOT_COLUMNS)
    else:
        df = pd.DataFrame(list(rows))
        for col in SPOT_COLUMNS:
            if col not in df.columns:
                df[col] = None
        df = df[SPOT_COLUMNS]
    df["disclaimer"] = config.DISCLAIMER
    return df.to_csv(index=False)


def _fmt_m(value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "Insufficient data"
    if not math.isfinite(number):
        return "Insufficient data"
    return f"{number:.1f} m"


def _fmt_speed(value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "Insufficient data"
    if not math.isfinite(number):
        return "Insufficient data"
    return f"{math.floor(number)} km/h"


def _fmt_time(value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "Insufficient data"
    if not math.isfinite(number):
        return "Insufficient data"
    return f"{number:.2f} s"


def build_report_pdf(report: dict, frame_rgb=None) -> bytes:
    """Build a one-page A4 screening report and return the PDF bytes."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=11 * mm,
        bottomMargin=9 * mm,
        title="NazarDoori AI - screening report",
        author="NazarDoori AI",
        pageCompression=0,
    )
    base = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=base["Title"], fontSize=14, leading=17, alignment=0, spaceAfter=1)
    small = ParagraphStyle("small", parent=base["BodyText"], fontSize=7.0, leading=8.7, textColor=colors.HexColor("#333333"))
    cell = ParagraphStyle("cell", parent=base["BodyText"], fontSize=8.0, leading=9.8)
    cell_b = ParagraphStyle("cell_b", parent=cell, fontName="Helvetica-Bold")
    disclaimer_style = ParagraphStyle(
        "disclaimer", parent=base["BodyText"], fontSize=10, leading=12.5, fontName="Helvetica-Bold",
        textColor=colors.HexColor("#7b241c"), spaceBefore=2, spaceAfter=2,
    )
    demo_style = ParagraphStyle(
        "demo", parent=base["BodyText"], fontSize=9.5, leading=12, fontName="Helvetica-Bold",
        textColor=colors.HexColor("#b9770e"), spaceAfter=2,
    )

    story = []
    story.append(Paragraph("NazarDoori AI - one-page screening report", h1))
    generated = report.get("generated_at") or datetime.now().isoformat(timespec="minutes")
    story.append(Paragraph(html.escape(f"Generated: {generated} | {config.TAGLINE}"), small))
    story.append(Spacer(1, 3))
    if report.get("is_demo"):
        story.append(Paragraph("DEMO DATA - made-up values for testing. This is not a real measurement.", demo_style))
    story.append(Paragraph(f"{config.DISCLAIMER} Read the known limits at the bottom.", disclaimer_style))
    story.append(Spacer(1, 4))

    verdict_code = report.get("verdict_code") or "insufficient"
    verdict_color = _STATUS_COLORS.get(verdict_code, _STATUS_COLORS["insufficient"])
    verdict_style = ParagraphStyle(
        "verdict", parent=cell, fontName="Helvetica-Bold", fontSize=9.0, leading=11,
        textColor=colors.white, backColor=verdict_color, borderPadding=(4, 4, 4, 4),
    )
    verdict_text = f"{report.get('verdict_label', 'INSUFFICIENT DATA')}. {report.get('verdict_detail', '')}"
    story.append(Paragraph(html.escape(verdict_text), verdict_style))
    story.append(Spacer(1, 5))

    lat = report.get("latitude")
    lon = report.get("longitude")
    coords = f"{float(lat):.5f}, {float(lon):.5f}" if lat is not None and lon is not None else "Not recorded"
    margin = report.get("margin_pct")
    margin_text = f"{float(margin):.0f}%" if isinstance(margin, (int, float)) and math.isfinite(margin) else "Insufficient data"
    rows = [
        ["Field", "Value"],
        ["Location", str(report.get("location_name") or "Not recorded")],
        ["Coordinates", coords],
        ["Lighting", str(report.get("lighting") or "Not recorded")],
        ["Target class", str(report.get("target") or "Not recorded")],
        ["Detection model", f"{report.get('model', config.MODEL_NAME)} (COCO-pretrained), confidence >= {report.get('confidence_threshold', config.CONF_THRESHOLD)}, {report.get('frames_required', config.RELIABLE_FRAMES)} consecutive frames"],
        ["First reliable detection", _fmt_time(report.get("detection_time_s"))],
        ["Distance to target at detection", _fmt_m(report.get("detection_distance_m"))],
        [f"Stopping distance at {report.get('road_speed_kmh', '-')} km/h", _fmt_m(report.get("stopping_distance_m"))],
        ["Highest speed that can still stop in time", _fmt_speed(report.get("max_safe_speed_kmh"))],
        ["Margin", margin_text],
        ["Verdict", str(report.get("verdict_label") or "INSUFFICIENT DATA")],
    ]
    if report.get("notes"):
        rows.append(["Notes", str(report.get("notes"))])
    table_data = [[Paragraph(html.escape(str(c)), cell_b if i > 0 else cell_b) for c in row] for i, row in enumerate(rows)]
    table = Table(table_data, colWidths=[58 * mm, 120 * mm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3a5f")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b0b7c3")),
                ("BACKGROUND", (0, 1), (0, -1), colors.HexColor("#eef2f7")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 1.8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 1.8),
            ]
        )
    )
    story.append(table)

    if frame_rgb is not None:
        try:
            from PIL import Image as PILImage

            img_buf = io.BytesIO()
            image = PILImage.fromarray(frame_rgb)
            image.save(img_buf, format="PNG")
            img_buf.seek(0)
            w, h = image.size
            max_w, max_h = 60 * mm, 34 * mm
            scale = min(max_w / w, max_h / h)
            story.append(Spacer(1, 4))
            story.append(RLImage(img_buf, width=w * scale, height=h * scale))
            story.append(Paragraph("Frame at first reliable detection (target box in yellow).", small))
        except Exception:  # image is optional, never block the report
            pass

    fixes = report.get("fixes") or []
    if fixes:
        story.append(Spacer(1, 4))
        story.append(Paragraph("Suggested fixes", ParagraphStyle("h2", parent=cell_b, fontSize=9.8, leading=12, spaceAfter=1)))
        for fix in fixes:
            text = f"<b>[{html.escape(str(fix.get('priority', '')))}] {html.escape(str(fix.get('title', '')))}:</b> {html.escape(str(fix.get('detail', '')))}"
            story.append(Paragraph(text, ParagraphStyle("fix", parent=cell, leftIndent=8, spaceAfter=1)))

    story.append(Spacer(1, 4))
    story.append(Paragraph("Known limits", ParagraphStyle("h2b", parent=cell_b, fontSize=9.5, leading=12, spaceAfter=1)))
    for item in config.KNOWN_FAILURES:
        story.append(Paragraph(html.escape(item), ParagraphStyle("limit", parent=small, leftIndent=8, spaceAfter=0.5)))
    story.append(Spacer(1, 4))
    story.append(Paragraph(html.escape(f"{config.SAFETY_NOTE} {config.DISCLAIMER} Formula: D = 0.278*V*t + V*V/(254*f), t = {config.REACTION_TIME_S} s, f from IRC:66-1976."), small))

    doc.build(story)
    return buf.getvalue()
