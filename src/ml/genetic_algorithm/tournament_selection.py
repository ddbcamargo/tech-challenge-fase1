import random
from src.ml.genetic_algorithm.data_class.chromosome import Chromosome


class TournamentSelection:
    def __init__(self, tournament_size: int = 3) -> None:
        self.tournament_size = tournament_size

    def select(self, population: list[Chromosome]) -> Chromosome:
        tournament_size = min(self.tournament_size, len(population))
        competitors = random.sample(population, tournament_size)

        return max(competitors, key=lambda chromosome: chromosome.fitness)