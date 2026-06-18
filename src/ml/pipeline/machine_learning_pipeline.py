from src.ml.eda.exploratory_data_analysis import ExploratoryDataAnalysis
from src.ml.evaluation.evaluation import Evaluation
from src.ml.explainability.shap_analysis import ShapAnalysis
from src.ml.genetic_algorithm.genetic_algorithm import GeneticAlgorithm
from src.ml.inference.persist_best_model import PersistBestModel
from src.ml.modeling.knn_modeling import KNNModeling
from src.ml.modeling.logistic_regression_modeling import LogisticRegressionModeling
from src.ml.modeling.random_forest_modeling import RandomForestModeling
from src.ml.pipeline.pipeline_context import PipelineContext
from src.ml.pipeline.step import Step
from src.ml.preprocessing.preprocessing import Preprocessing
from src.ml.tuning.knn_tune import KNNTune
from src.ml.tuning.logistic_regression_tune import LogisticRegressionTune
from src.ml.tuning.random_forest_tune import RandomForestTune
from src.shared.monitoring.logger import LoggerFactory
from src.shared.monitoring.performance_tracker import PerformanceTracker


class MachineLearningPipeline:
    def __init__(self) -> None:
        self.logger = LoggerFactory.create_logger(
            name="ml_pipeline",
            log_file="ml_pipeline.log",
        )
        self.context = PipelineContext()
        self.steps: list[Step] = [
            ExploratoryDataAnalysis(),
            Preprocessing(),

            KNNTune(),
            LogisticRegressionTune(),
            RandomForestTune(),

            ## 3 experimentos com diferentes configurações do algoritmo genético
            GeneticAlgorithm(
                experiment_name="experiment_01",
                population_size=10,
                generations=10,
                tournament_size=3,
                crossover_rate=0.8,
                mutation_rate=0.1,
            ),
            GeneticAlgorithm(
                experiment_name="experiment_02",
                population_size=20,
                generations=15,
                tournament_size=3,
                crossover_rate=0.8,
                mutation_rate=0.2,
            ),
            GeneticAlgorithm(
                experiment_name="experiment_03",
                population_size=30,
                generations=20,
                tournament_size=5,
                crossover_rate=0.7,
                mutation_rate=0.3,
            ),

            ## GRID_SEARCH (TECH CHALLENGE FASE 1)
            KNNModeling(
                result_source="tuning_results",
                optimization_method="grid_search",
                display_suffix="GridSearchCV",
            ),
            LogisticRegressionModeling(
                result_source="tuning_results",
                optimization_method="grid_search",
                display_suffix="GridSearchCV",
            ),
            RandomForestModeling(
                result_source="tuning_results",
                optimization_method="grid_search",
                display_suffix="GridSearchCV",
            ),

            ## ALGORITMO GENETICO (TECH CHALLENGE FASE 2)
            KNNModeling(
                result_source="genetic_results",
                optimization_method="genetic_algorithm",
                display_suffix="Genetic Algorithm",
            ),
            LogisticRegressionModeling(
                result_source="genetic_results",
                optimization_method="genetic_algorithm",
                display_suffix="Genetic Algorithm",
            ),
            RandomForestModeling(
                result_source="genetic_results",
                optimization_method="genetic_algorithm",
                display_suffix="Genetic Algorithm",
            ),

            Evaluation(),
            ShapAnalysis(),
            PersistBestModel(),
        ]

    def run(self) -> PipelineContext:
        self.logger.info("Iniciando pipeline de Machine Learning")

        for step in self.steps:
            step_name = step.__class__.__name__

            self.logger.info("Iniciando etapa: %s", step_name)

            with PerformanceTracker() as tracker:
                self.context = step.execute(self.context)

            self.logger.info(
                "Etapa concluída: %s | duration_ms=%.2f",
                step_name,
                tracker.elapsed_ms,
            )

        self.logger.info("Pipeline de Machine Learning finalizado")

        return self.context