from flask import Blueprint, jsonify, request

from src.api.schemas.predict_schema import validate_predict_payload
from src.api.services.prediction_service import PredictionService
from src.shared.monitoring.logger import LoggerFactory
from src.shared.monitoring.performance_tracker import PerformanceTracker

predict_bp = Blueprint("predict", __name__)
logger = LoggerFactory.create_logger(
    name="predict_route",
    log_file="api_prediction.log",
)


@predict_bp.post("/predict")
def predict():
    logger.info("Requisição recebida | endpoint=/predict")
    payload = request.get_json(silent=True)

    cleaned, error = validate_predict_payload(payload)
    if error is not None:
        response = {"error": error.message}
        if error.details is not None:
            response["details"] = error.details
        return jsonify(response), 400

    try:
        with PerformanceTracker() as tracker:
            result = PredictionService.predict(cleaned)

        logger.info(
            "Requisição finalizada | endpoint=/predict | duration_ms=%.2f",
            tracker.elapsed_ms,
        )

    except FileNotFoundError:
        return (
            jsonify(
                {
                    "error": (
                        "Modelo de ML não encontrado. "
                        "Execute `python -m src.main --mode ml` antes de usar a API."
                    )
                }
            ),
            503,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify(result), 200
