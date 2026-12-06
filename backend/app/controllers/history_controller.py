"""Request handlers for prediction history endpoints."""
from flask import Response, jsonify, request

from app.services.prediction_service import (
    HistoryQueryError,
    get_history_item,
    query_history,
    render_history_csv,
)


def list_history():
    """List prediction history with filtering, sorting, pagination, or CSV export."""
    export_format = (request.args.get("format") or "json").strip().lower()
    if export_format not in ("json", "csv"):
        return jsonify({"error": "format must be 'json' or 'csv'"}), 400

    page = request.args.get("page", default=1, type=int) or 1
    limit = request.args.get("limit", default=20, type=int) or 20

    try:
        items, total = query_history(
            machine_id=request.args.get("machine_id"),
            risk=request.args.get("risk"),
            result=request.args.get("result") or request.args.get("status"),
            start_date=request.args.get("start_date"),
            end_date=request.args.get("end_date"),
            sort_by=request.args.get("sort_by", default="created_at"),
            sort_order=request.args.get("sort_order") or request.args.get("order") or "desc",
            page=page,
            limit=limit,
            unpaginated=(export_format == "csv"),
        )
    except HistoryQueryError as err:
        return jsonify({"error": err.message}), err.status_code

    if export_format == "csv":
        csv_body = render_history_csv(items)
        return Response(
            csv_body,
            status=200,
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=prediction_history.csv"},
        )

    return jsonify({
        "predictions": items,
        "total": total,
        "page": max(1, page),
        "limit": min(max(1, limit), 100),
    }), 200


def get_history_detail(prediction_id: str):
    """Fetch full details for a single prediction record."""
    item = get_history_item(prediction_id)
    if item is None:
        return jsonify({"error": "Prediction not found"}), 404
    return jsonify({"prediction": item}), 200
