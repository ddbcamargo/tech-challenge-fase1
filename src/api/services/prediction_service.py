from typing import Any
from src.ml.inference.predictor import MLPredictor
from src.shared.monitoring.logger import LoggerFactory
from src.shared.monitoring.performance_tracker import PerformanceTracker


class PredictionService:
    def __init__(self) -> None:
        self.logger = LoggerFactory.create_logger(
            name="prediction_service",
            log_file="api_prediction.log",
        )
    _predictor: MLPredictor | None = None

    @classmethod
    def get_predictor(cls) -> MLPredictor:
        if cls._predictor is None:
            cls._predictor = MLPredictor()
        return cls._predictor

    @classmethod
    def predict(cls, payload: dict[str, Any]) -> dict[str, Any]:
        cls.logger.info("Iniciando predição")
        
        with PerformanceTracker() as tracker:
            result = cls.get_predictor().predict(payload)

        cls.logger.info(
            "Predição concluída | predicted_class=%s | duration_ms=%.2f",
            result.get("prediction"),
            tracker.elapsed_ms,
        )

        return result

    @classmethod
    def info(cls) -> dict[str, Any]:
        return cls.get_predictor().info()

    @classmethod
    def reset(cls) -> None:
        """Reset do cache (útil em testes)."""
        cls._predictor = None
