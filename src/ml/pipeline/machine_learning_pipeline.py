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


class MachineLearningPipeline:
    def __init__(self) -> None:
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
                population_size=20,
                generations=20,
                tournament_size=3,
                crossover_rate=0.8,
                mutation_rate=0.10,
            ),

            GeneticAlgorithm(
                experiment_name="experiment_02",
                population_size=40,
                generations=30,
                tournament_size=3,
                crossover_rate=0.85,
                mutation_rate=0.15,
            ),

            GeneticAlgorithm(
                experiment_name="experiment_03",
                population_size=60,
                generations=40,
                tournament_size=5,
                crossover_rate=0.9,
                mutation_rate=0.20,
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
        for step in self.steps:
            self.context = step.execute(self.context)

        return self.context