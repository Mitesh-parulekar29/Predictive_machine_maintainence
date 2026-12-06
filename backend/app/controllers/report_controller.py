"""Request handlers for report summary and export endpoints."""
from flask import Response, jsonify, request

from app.services.report_service import build_report_summary, export_report_csv, export_report_pdf


def get_summary():
    """Return 30-day maintenance screening report summary."""
    return jsonify(build_report_summary(days=30)), 200


def export_report():
    """Export 30-day report in CSV or PDF format."""
    fmt = (request.args.get("format") or "csv").strip().lower()
    if fmt == "csv":
        return Response(
            export_report_csv(days=30),
            status=200,
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=maintenance_report.csv"},
        )
    if fmt == "pdf":
        return Response(
            export_report_pdf(days=30),
            status=200,
            mimetype="application/pdf",
            headers={"Content-Disposition": "attachment; filename=maintenance_report.pdf"},
        )
    return jsonify({"error": "format must be 'csv' or 'pdf'"}), 400
