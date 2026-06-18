from typing import Any
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from src.ml.genetic_algorithm.genetic_optimizer import GeneticOptimizer
from src.ml.genetic_algorithm.search_space import ModelSearchSpace, SearchSpace
from src.ml.pipeline.pipeline_context import PipelineContext
from src.ml.pipeline.step import Step
from src.shared.utils.print_helper import PrintHelper
from src.shared.monitoring.logger import LoggerFactory


class GeneticAlgorithm(Step):
    def __init__(
        self,
        experiment_name: str,
        population_size: int,
        generations: int,
        tournament_size: int = 3,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.1,
        cv: int = 5,
        random_state: int = 42,
    ) -> None:
        self.logger = LoggerFactory.create_logger(
            name="genetic_algorithm",
            log_file="genetic_algorithm.log",
        )
        self.experiment_name = experiment_name
        self.population_size = population_size
        self.generations = generations
        self.tournament_size = tournament_size
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.cv = cv
        self.random_state = random_state

    def execute(self, context: PipelineContext) -> PipelineContext:
        self.optimize_knn(context)
        self.optimize_logistic_regression(context)
        self.optimize_random_forest(context)

        return context

    def optimize_knn(self, context: PipelineContext) -> None:
        self.optimize_model(
            context=context,
            model_key="knn",
            estimator=KNeighborsClassifier(),
            search_space=SearchSpace.get_knn_search_space(),
        )

    def optimize_logistic_regression(self, context: PipelineContext) -> None:
        self.optimize_model(
            context=context,
            model_key="logistic_regression",
            estimator=LogisticRegression(random_state=self.random_state),
            search_space=SearchSpace.get_logistic_regression_search_space(),
        )

    def optimize_random_forest(self, context: PipelineContext) -> None:
        self.optimize_model(
            context=context,
            model_key="random_forest",
            estimator=RandomForestClassifier(random_state=self.random_state),
            search_space=SearchSpace.get_random_forest_search_space(),
        )

    def optimize_model(
        self,
        context: PipelineContext,
        model_key: str,
        estimator: Any,
        search_space: ModelSearchSpace,
    ) -> None:
        self.logger.info(
            "Iniciando experimento GA | experiment=%s | model=%s | population_size=%s | "
            "generations=%s | tournament_size=%s | crossover_rate=%.2f | mutation_rate=%.2f",
            self.experiment_name,
            model_key,
            self.population_size,
            self.generations,
            self.tournament_size,
            self.crossover_rate,
            self.mutation_rate,
        )
        
        x_train_key = "x_train_scaled" if search_space.requires_scaler else "x_train"

        optimizer = GeneticOptimizer(
            population_size=self.population_size,
            generations=self.generations,
            cv=self.cv,
            tournament_size=self.tournament_size,
            crossover_rate=self.crossover_rate,
            mutation_rate=self.mutation_rate,
            random_state=self.random_state,
        )

        result = optimizer.optimize(
            estimator=estimator,
            search_space=search_space,
            x_train=context.data[x_train_key],
            y_train=context.data["y_train"],
        )

        result["experiment_name"] = self.experiment_name
        result["experiment_config"] = {
            "population_size": self.population_size,
            "generations": self.generations,
            "tournament_size": self.tournament_size,
            "crossover_rate": self.crossover_rate,
            "mutation_rate": self.mutation_rate,
        }

        context.genetic_experiment_results.setdefault(model_key, [])
        context.genetic_experiment_results[model_key].append(result)

        best_result = self.select_best_result(
            context.genetic_experiment_results[model_key]
        )

        context.genetic_results[model_key] = {
            "model_name": model_key,
            "best_model": best_result["best_model"],
            "best_params": best_result["best_params"],
            "best_score": best_result["best_score"],
            "best_metrics": best_result["best_metrics"],
            "history": best_result["history"],
            "experiment_name": best_result["experiment_name"],
            "experiment_config": best_result["experiment_config"],
            "requires_scaler": search_space.requires_scaler,
        }

        PrintHelper.show_best_result(
            model_name=f"{model_key}_{self.experiment_name}",
            best_params=result["best_params"],
            best_score=result["best_score"],
        )
        
        self.logger.info(
            "Experimento GA concluído | experiment=%s | model=%s | best_score=%.4f | "
            "best_params=%s",
            self.experiment_name,
            model_key,
            result["best_score"],
            result["best_params"],
        )

    def select_best_result(
        self,
        experiment_results: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return max(
            experiment_results,
            key=lambda result: result["best_score"],
        )