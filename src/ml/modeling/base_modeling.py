from typing import Any
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    recall_score,
)
from src.ml.pipeline.pipeline_context import PipelineContext
from src.ml.pipeline.step import Step
from src.shared.utils.print_helper import PrintHelper
from src.shared.monitoring.logger import LoggerFactory


class BaseModeling(Step):
    MODEL_KEY = ""
    DISPLAY_NAME = ""
    REQUIRES_SCALER = False

    def __init__(
        self,
        result_source: str = "tuning_results",
        optimization_method: str = "grid_search",
        display_suffix: str = "GridSearchCV",
    ) -> None:
        self.logger = LoggerFactory.create_logger(
            name="modeling",
            log_file="modeling.log",
        )
        self.result_source = result_source
        self.optimization_method = optimization_method
        self.display_suffix = display_suffix

    def execute(self, context: PipelineContext) -> PipelineContext:
        source_results = getattr(context, self.result_source)
        result = source_results[self.MODEL_KEY]

        x_test_key = "x_test_scaled" if self.REQUIRES_SCALER else "x_test"

        metrics = self.evaluate(
            model=result["best_model"],
            x_test=context.data[x_test_key],
            y_test=context.data["y_test"],
        )

        metrics["model_key"] = self.MODEL_KEY
        metrics["optimization_method"] = self.optimization_method
        metrics["requires_scaler"] = self.REQUIRES_SCALER

        context.modeling_results.append(metrics)

        self.logger.info(
            "Modelo avaliado | model=%s | method=%s | accuracy=%.4f | recall=%.4f | f1_score=%.4f",
            metrics["model_name"],
            self.optimization_method,
            metrics["accuracy"],
            metrics["recall"],
            metrics["f1_score"],
        )

        return context

    def evaluate(
        self,
        model: Any,
        x_test: Any,
        y_test: Any,
    ) -> dict[str, Any]:
        y_pred = model.predict(x_test)

        result = {
            "model_name": f"{self.DISPLAY_NAME} - {self.display_suffix}",
            "accuracy": accuracy_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1_score": f1_score(y_test, y_pred),
            "classification_report": classification_report(y_test, y_pred),
            "predictions": y_pred,
        }

        PrintHelper.show_metrics(result)

        return result