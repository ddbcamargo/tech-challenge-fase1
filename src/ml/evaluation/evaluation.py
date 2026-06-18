from pathlib import Path
from typing import Any
import pandas as pd
from src.ml.pipeline.pipeline_context import PipelineContext
from src.ml.pipeline.step import Step
from src.shared.config.paths import EVALUATION_GRAPHS_DIR
from src.shared.utils.plot_helper import PlotHelper
from src.shared.utils.print_helper import PrintHelper
from src.shared.monitoring.logger import LoggerFactory


class Evaluation(Step):
    def __init__(self, output_dir: Path = EVALUATION_GRAPHS_DIR) -> None:
        self.logger = LoggerFactory.create_logger(
            name="evaluation",
            log_file="evaluation.log",
        )
        self.output_dir = output_dir

    def execute(self, context: PipelineContext) -> PipelineContext:
        PlotHelper.ensure_output_dir(self.output_dir)

        results = context.modeling_results
        y_test = context.data["y_test"]

        self.plot_confusion_matrices(results, y_test)

        metrics_df = self.create_metrics_dataframe(results)
        context.evaluation_df = metrics_df

        genetic_history_df = self.create_genetic_history_dataframe(
            context.genetic_experiment_results
        )

        best_params_df = self.create_genetic_best_params_dataframe(
            context.genetic_results
        )

        PlotHelper.plot_metrics_comparison(metrics_df, self.output_dir)
        PlotHelper.plot_optimization_method_comparison(metrics_df, self.output_dir)

        if not genetic_history_df.empty:
            PlotHelper.plot_fitness_evolution(genetic_history_df, self.output_dir)

        if not best_params_df.empty:
            best_params_df.to_csv(
                self.output_dir / "genetic_algorithm_best_params.csv",
                index=False,
            )

        PrintHelper.print_metrics_summary(metrics_df)

        self.logger.info(
            "Avaliação concluída | total_results=%s | output_dir=%s",
            len(results),
            self.output_dir,
        )

        return context

    def create_metrics_dataframe(
        self,
        results: list[dict[str, Any]],
    ) -> pd.DataFrame:
        metrics_data = [
            {
                "model_name": result["model_name"],
                "model_key": result["model_key"],
                "optimization_method": result["optimization_method"],
                "accuracy": result["accuracy"],
                "recall": result["recall"],
                "f1_score": result["f1_score"],
            }
            for result in results
        ]

        return pd.DataFrame(metrics_data)

    def create_genetic_history_dataframe(
        self,
        genetic_experiment_results: dict[str, list[dict[str, Any]]],
    ) -> pd.DataFrame:
        history_data = []

        for model_key, experiments in genetic_experiment_results.items():
            for experiment in experiments:
                for history_item in experiment["history"]:
                    history_data.append(
                        {
                            "model_key": model_key,
                            "experiment_name": experiment["experiment_name"],
                            "generation": history_item["generation"],
                            "best_fitness": history_item["best_fitness"],
                            "accuracy": history_item["metrics"]["accuracy"],
                            "recall": history_item["metrics"]["recall"],
                            "f1_score": history_item["metrics"]["f1_score"],
                        }
                    )

        return pd.DataFrame(history_data)

    def create_genetic_best_params_dataframe(
        self,
        genetic_results: dict[str, dict[str, Any]],
    ) -> pd.DataFrame:
        rows = []

        for model_key, result in genetic_results.items():
            row = {
                "model_key": model_key,
                "experiment_name": result["experiment_name"],
                "best_score": result["best_score"],
                "accuracy": result["best_metrics"]["accuracy"],
                "recall": result["best_metrics"]["recall"],
                "f1_score": result["best_metrics"]["f1_score"],
            }

            for param_name, param_value in result["best_params"].items():
                row[param_name] = param_value

            rows.append(row)

        return pd.DataFrame(rows)

    def plot_confusion_matrices(
        self,
        results: list[dict[str, Any]],
        y_test: Any,
    ) -> None:
        for result in results:
            PlotHelper.plot_confusion_matrix(
                y_test=y_test,
                y_pred=result["predictions"],
                model_name=result["model_name"],
                output_dir=self.output_dir,
            )