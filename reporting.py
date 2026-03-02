"""Session reporting helpers for CSV and PDF exports."""

from __future__ import annotations

from collections import Counter
import csv
from io import BytesIO, StringIO
from typing import Dict, List

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


def recommendations_from_causes(cause_counts: Dict[str, int]) -> List[str]:
    recommendations: List[str] = []
    causes = Counter(cause_counts)
    for cause, _count in causes.most_common(3):
        text = cause.lower()
        if "neck" in text:
            recommendations.append("Reposition pillow support to keep cervical alignment neutral.")
        elif "spine" in text:
            recommendations.append("Use lumbar-support positioning and re-check mattress firmness.")
        elif "shoulder" in text:
            recommendations.append("Reduce shoulder loading with side-support wedges.")
        elif "immobile" in text:
            recommendations.append("Set scheduled turning reminders to reduce prolonged immobility.")
        elif "prone" in text:
            recommendations.append("Limit sustained prone posture to reduce airway and neck loading.")

    if not recommendations:
        recommendations.append("Continue current posture care protocol and monitor trend changes.")

    return recommendations


def render_session_csv(summary: Dict[str, object]) -> str:
    buf = StringIO()
    writer = csv.writer(buf)

    writer.writerow(["Session Summary"])
    writer.writerow(["Session Start (UTC)", summary["session_start"]])
    writer.writerow(["Session End (UTC)", summary["session_end"]])
    writer.writerow(["Total Monitoring Minutes", summary["total_monitoring_minutes"]])
    writer.writerow(["Risky Minutes", summary["risky_minutes"]])
    writer.writerow(["Risk Events", summary["risk_event_count"]])
    writer.writerow([])

    writer.writerow(["Posture Distribution (Minutes)"])
    writer.writerow(["Posture", "Minutes"])
    for posture, minutes in summary["posture_distribution_minutes"].items():
        writer.writerow([posture, minutes])
    writer.writerow([])

    writer.writerow(["Top Risk Causes"])
    writer.writerow(["Cause", "Count"])
    for cause, count in summary["top_risk_causes"].items():
        writer.writerow([cause, count])
    writer.writerow([])

    writer.writerow(["Recommendations"])
    for line in summary["recommendations"]:
        writer.writerow([line])

    return buf.getvalue()


def render_session_pdf(summary: Dict[str, object]) -> bytes:
    buf = BytesIO()
    pdf = canvas.Canvas(buf, pagesize=letter)
    width, height = letter

    y = height - 48
    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(40, y, "Edge AI Session Report")
    y -= 26

    pdf.setFont("Helvetica", 10)
    lines = [
        f"Session Start (UTC): {summary['session_start']}",
        f"Session End (UTC): {summary['session_end']}",
        f"Total Monitoring Minutes: {summary['total_monitoring_minutes']}",
        f"Risky Minutes: {summary['risky_minutes']}",
        f"Risk Events: {summary['risk_event_count']}",
        "",
        "Posture Distribution (Minutes):",
    ]

    for posture, minutes in summary["posture_distribution_minutes"].items():
        lines.append(f" - {posture}: {minutes}")

    lines.append("")
    lines.append("Top Risk Causes:")
    for cause, count in summary["top_risk_causes"].items():
        lines.append(f" - {cause}: {count}")

    lines.append("")
    lines.append("Recommendations:")
    for rec in summary["recommendations"]:
        lines.append(f" - {rec}")

    for line in lines:
        if y < 50:
            pdf.showPage()
            pdf.setFont("Helvetica", 10)
            y = height - 48
        pdf.drawString(40, y, line[:112])
        y -= 15

    pdf.save()
    return buf.getvalue()
