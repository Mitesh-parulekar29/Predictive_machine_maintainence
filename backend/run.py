from flask import Flask, jsonify, request
from flask_cors import CORS

from app.ml.prediction import MaintenanceModel
from app.utils.validators import InvalidInput

flask_app = Flask(__name__)
CORS(flask_app)

model = MaintenanceModel()


@flask_app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Predictive Maintenance ML API is running"})


@flask_app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "JSON body required"}), 400

    try:
        result = model.predict(data)
    except InvalidInput as error:
        return jsonify({"error": "Invalid input", "details": error.errors}), 400
    except Exception:
        flask_app.logger.exception("Prediction failed")
        return jsonify({"error": "Prediction could not be completed"}), 500

    return jsonify({"success": True, **result})


if __name__ == "__main__":
    flask_app.run(host="127.0.0.1", port=5001, debug=False)
