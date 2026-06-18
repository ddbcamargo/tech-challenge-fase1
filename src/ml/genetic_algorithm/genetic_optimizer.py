import random
from typing import Any
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from src.ml.genetic_algorithm.data_class.chromosome import Chromosome
from src.ml.genetic_algorithm.uniform_crossover import UniformCrossover
from src.ml.genetic_algorithm.fitness import FitnessCalculator
from src.ml.genetic_algorithm.mutation import Mutation
from src.ml.genetic_algorithm.search_space import ModelSearchSpace
from src.ml.genetic_algorithm.tournament_selection import TournamentSelection
from src.shared.monitoring.logger import LoggerFactory


class GeneticOptimizer:
    def __init__(
        self,
        population_size: int = 10,
        generations: int = 10,
        cv: int = 5,
        tournament_size: int = 3,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.1,
        random_state: int = 42,
    ) -> None:
        self.logger = LoggerFactory.create_logger(
            name="genetic_optimizer",
            log_file="genetic_algorithm.log",
        )
        self.population_size = population_size
        self.generations = generations
        self.cv = cv
        self.random_state = random_state

        self.fitness_calculator = FitnessCalculator()
        self.selection = TournamentSelection(tournament_size=tournament_size)
        self.crossover = UniformCrossover(crossover_rate=crossover_rate)
        self.mutation = Mutation(mutation_rate=mutation_rate)

        random.seed(self.random_state)

    def optimize(
        self,
        estimator: Any,
        search_space: ModelSearchSpace,
        x_train: Any,
        y_train: Any,
    ) -> dict[str, Any]:
        population = self.create_initial_population(search_space)
        history: list[dict[str, Any]] = []

        for generation in range(1, self.generations + 1):
            self.evaluate_population(
                population=population,
                estimator=estimator,
                x_train=x_train,
                y_train=y_train,
            )

            best_chromosome = self.get_best_chromosome(population)
            
            self.logger.info(
                "Geração GA avaliada | generation=%s | best_fitness=%.4f | best_genes=%s",
                generation,
                best_chromosome.fitness,
                best_chromosome.genes,
            )

            history.append(
                {
                    "generation": generation,
                    "best_fitness": best_chromosome.fitness,
                    "best_genes": best_chromosome.genes,
                    "metrics": best_chromosome.metrics,
                }
            )

            population = self.create_next_generation(
                population=population,
                search_space=search_space,
            )

        self.evaluate_population(
            population=population,
            estimator=estimator,
            x_train=x_train,
            y_train=y_train,
        )

        best_chromosome = self.get_best_chromosome(population)
        best_model = clone(estimator).set_params(**best_chromosome.genes)
        best_model.fit(x_train, y_train)

        return {
            "best_model": best_model,
            "best_params": best_chromosome.genes,
            "best_score": best_chromosome.fitness,
            "best_metrics": best_chromosome.metrics,
            "history": history,
        }

    def create_initial_population(
        self,
        search_space: ModelSearchSpace,
    ) -> list[Chromosome]:
        return [
            Chromosome.create_random(search_space)
            for _ in range(self.population_size)
        ]

    def evaluate_population(
        self,
        population: list[Chromosome],
        estimator: Any,
        x_train: Any,
        y_train: Any,
    ) -> None:
        for chromosome in population:
            model = clone(estimator).set_params(**chromosome.genes)

            y_pred = cross_val_predict(
                estimator=model,
                X=x_train,
                y=y_train,
                cv=StratifiedKFold(
                    n_splits=self.cv,
                    shuffle=True,
                    random_state=self.random_state,
                ),
            )

            result = self.fitness_calculator.evaluate(y_train, y_pred)

            chromosome.fitness = result["fitness"]
            chromosome.metrics = result

    def create_next_generation(
        self,
        population: list[Chromosome],
        search_space: ModelSearchSpace,
    ) -> list[Chromosome]:
        next_generation = [self.get_best_chromosome(population)]

        while len(next_generation) < self.population_size:
            first_parent = self.selection.select(population)
            second_parent = self.selection.select(population)

            child = self.crossover.crossover(first_parent, second_parent)
            child = self.mutation.mutate(child, search_space)

            next_generation.append(child)

        return next_generation

    def get_best_chromosome(self, population: list[Chromosome]) -> Chromosome:
        return max(population, key=lambda chromosome: chromosome.fitness)