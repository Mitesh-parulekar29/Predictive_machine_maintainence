"""Reporting service for 30-day summaries, CSV exports, and PDF exports."""
import csv
import io
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Dict, List

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.models import prediction as prediction_repo
from app.services.recommendation_service import SCREENING_DISCLAIMER
from app.utils.helpers import ensure_utc, utc_now


def _parse_created_at(pred: Dict[str, Any]) -> datetime:
    raw = pred.get("created_at")
    if isinstance(raw, datetime):
        return ensure_utc(raw)
    return ensure_utc(datetime.fromisoformat(str(raw)))


def build_report_summary(days: int = 30) -> Dict[str, Any]:
    """Build 30-day predictive maintenance screening summary and machine health stats."""
    now = utc_now()
    since = now - timedelta(days=days)

    all_preds, _ = prediction_repo.list_predictions(sort_by="created_at", sort_dir=-1, skip=0, limit=0)
    window_preds = [p for p in all_preds if _parse_created_at(p) >= since]

    latest_per_machine = prediction_repo.get_latest_per_machine()
    health_counts = {"Healthy": 0, "At Risk": 0, "Critical": 0}
    for pred in latest_per_machine:
        st = pred.get("status")
        if st in health_counts:
            health_counts[st] += 1

    total_machines = len(latest_per_machine)
    healthy_share = round((health_counts["Healthy"] / total_machines) * 100, 2) if total_machines else 0.0

    # Weekly volume across the last 5 consecutive 7-day buckets (oldest -> newest)
    today_end = now.replace(hour=23, minute=59, second=59, microsecond=999999)
    weekly_buckets: List[Dict[str, Any]] = []
    for idx in range(4, -1, -1):
        bucket_end = today_end - timedelta(days=idx * 7)
        bucket_start = (bucket_end - timedelta(days=6)).replace(hour=0, minute=0, second=0, microsecond=0)
        weekly_buckets.append({
            "week_start": bucket_start.date().isoformat(),
            "week_end": bucket_end.date().isoformat(),
            "total": 0,
            "healthy": 0,
            "at_risk": 0,
            "critical": 0,
            "_start": bucket_start,
            "_end": bucket_end,
        })

    category_map: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"machine_type": "", "total": 0, "healthy": 0, "at_risk": 0, "critical": 0}
    )
    risk_counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
    temps: List[float] = []
    hours: List[float] = []
    vibrations: List[float] = []

    for pred in window_preds:
        dt = _parse_created_at(pred)
        risk = pred.get("maintenance_risk", "LOW")
        if risk in risk_counts:
            risk_counts[risk] += 1

        status = pred.get("status", "Healthy")
        status_key = "critical" if status == "Critical" else ("at_risk" if status == "At Risk" else "healthy")

        for bucket in weekly_buckets:
            if bucket["_start"] <= dt <= bucket["_end"]:
                bucket["total"] += 1
                bucket[status_key] += 1
                break

        inp = pred.get("input") or {}
        m_type = inp.get("Machine_Type") or "Unknown"
        cat = category_map[m_type]
        cat["machine_type"] = m_type
        cat["total"] += 1
        cat[status_key] += 1

        if isinstance(inp.get("Temperature_C"), (int, float)):
            temps.append(float(inp["Temperature_C"]))
        if isinstance(inp.get("Operational_Hours"), (int, float)):
            hours.append(float(inp["Operational_Hours"]))
        if isinstance(inp.get("Vibration_mms"), (int, float)):
            vibrations.append(float(inp["Vibration_mms"]))

    clean_weekly = [
        {k: v for k, v in b.items() if not k.startswith("_")}
        for b in weekly_buckets
    ]
    results_by_category = sorted(category_map.values(), key=lambda c: (-c["total"], c["machine_type"]))

    return {
        "period_days": days,
        "generated_at": now.isoformat(),
        "total_predictions": len(window_preds),
        "failure_predictions": risk_counts["HIGH"],
        "risk_breakdown": {
            "high": risk_counts["HIGH"],
            "medium": risk_counts["MEDIUM"],
            "low": risk_counts["LOW"],
        },
        "machine_health_statistics": {
            "total_machines": total_machines,
            "healthy": health_counts["Healthy"],
            "at_risk": health_counts["At Risk"],
            "critical": health_counts["Critical"],
            "healthy_share_pct": healthy_share,
        },
        "weekly_volume": clean_weekly,
        "results_by_category": results_by_category,
        "sensor_averages": {
            "temperature_c": round(sum(temps) / len(temps), 2) if temps else None,
            "operational_hours": round(sum(hours) / len(hours), 2) if hours else None,
            "vibration_mms": round(sum(vibrations) / len(vibrations), 2) if vibrations else None,
        },
        "disclaimer": SCREENING_DISCLAIMER,
    }


def export_report_csv(days: int = 30) -> str:
    """Render the 30-day summary report as a downloadable CSV."""
    summary = build_report_summary(days=days)
    buf = io.StringIO()
    writer = csv.writer(buf)

    writer.writerow(["Predictive Maintenance Screening Report"])
    writer.writerow(["Generated At (UTC)", summary["generated_at"]])
    writer.writerow(["Period (Days)", summary["period_days"]])
    writer.writerow(["Total Predictions", summary["total_predictions"]])
    writer.writerow(["Flagged High-Risk Predictions", summary["failure_predictions"]])
    writer.writerow(["Healthy Machine Share (%)", summary["machine_health_statistics"]["healthy_share_pct"]])
    writer.writerow(["Avg Temperature (C)", summary["sensor_averages"]["temperature_c"]])
    writer.writerow(["Avg Operational Hours", summary["sensor_averages"]["operational_hours"]])
    writer.writerow(["Avg Vibration (mm/s)", summary["sensor_averages"]["vibration_mms"]])
    writer.writerow([])

    writer.writerow(["Weekly Volume (Last 5 Weeks)"])
    writer.writerow(["Week Start", "Week End", "Total", "Healthy", "At Risk", "Critical"])
    for w in summary["weekly_volume"]:
        writer.writerow([w["week_start"], w["week_end"], w["total"], w["healthy"], w["at_risk"], w["critical"]])
    writer.writerow([])

    writer.writerow(["Results by Machine Category"])
    writer.writerow(["Machine Type", "Total", "Healthy", "At Risk", "Critical"])
    for c in summary["results_by_category"]:
        writer.writerow([c["machine_type"], c["total"], c["healthy"], c["at_risk"], c["critical"]])
    writer.writerow([])
    writer.writerow(["Note", summary["disclaimer"]])

    return buf.getvalue()


def export_report_pdf(days: int = 30) -> bytes:
    """Render the 30-day summary report as a formatted PDF document."""
    summary = build_report_summary(days=days)
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, title="Predictive Maintenance Report")
    styles = getSampleStyleSheet()
    elements = []

    elements.append(Paragraph("Predictive Maintenance Screening Report", styles["Title"]))
    elements.append(Paragraph(f"Generated (UTC): {summary['generated_at']} | Window: Last {days} days", styles["Normal"]))
    elements.append(Spacer(1, 12))

    stats = summary["machine_health_statistics"]
    avgs = summary["sensor_averages"]
    kpi_rows = [
        ["Metric", "Value"],
        ["Total Screening Predictions (30d)", str(summary["total_predictions"])],
        ["High-Risk Screening Flags (30d)", str(summary["failure_predictions"])],
        ["Monitored Machines", str(stats["total_machines"])],
        ["Healthy Machine Share", f"{stats['healthy_share_pct']}% ({stats['healthy']}/{stats['total_machines']})"],
        ["Average Temperature (C)", str(avgs["temperature_c"]) if avgs["temperature_c"] is not None else "N/A"],
        ["Average Operational Hours", str(avgs["operational_hours"]) if avgs["operational_hours"] is not None else "N/A"],
    ]
    kpi_table = Table(kpi_rows, colWidths=[260, 220])
    kpi_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ]))
    elements.append(kpi_table)
    elements.append(Spacer(1, 16))

    elements.append(Paragraph("Weekly Screening Volume (Last 5 Weeks)", styles["Heading2"]))
    week_rows = [["Week Start", "Week End", "Total", "Healthy", "At Risk", "Critical"]]
    for w in summary["weekly_volume"]:
        week_rows.append([
            w["week_start"],
            w["week_end"],
            str(w["total"]),
            str(w["healthy"]),
            str(w["at_risk"]),
            str(w["critical"]),
        ])
    week_table = Table(week_rows, colWidths=[90, 90, 60, 70, 70, 70])
    week_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#374151")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ]))
    elements.append(week_table)
    elements.append(Spacer(1, 16))

    if summary["results_by_category"]:
        elements.append(Paragraph("Results by Machine Category", styles["Heading2"]))
        cat_rows = [["Machine Type", "Total", "Healthy", "At Risk", "Critical"]]
        for c in summary["results_by_category"]:
            cat_rows.append([
                c["machine_type"],
                str(c["total"]),
                str(c["healthy"]),
                str(c["at_risk"]),
                str(c["critical"]),
            ])
        cat_table = Table(cat_rows, colWidths=[180, 65, 70, 70, 70])
        cat_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#374151")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ]))
        elements.append(cat_table)
        elements.append(Spacer(1, 16))

    elements.append(Paragraph(summary["disclaimer"], styles["Italic"]))
    doc.build(elements)
    return buf.getvalue()
