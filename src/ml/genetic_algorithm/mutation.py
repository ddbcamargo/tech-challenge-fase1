import random
from src.ml.genetic_algorithm.data_class.chromosome import Chromosome
from src.ml.genetic_algorithm.search_space import ModelSearchSpace


class Mutation:
    def __init__(self, mutation_rate: float = 0.1) -> None:
        self.mutation_rate = mutation_rate

    def mutate(
        self,
        chromosome: Chromosome,
        search_space: ModelSearchSpace,
    ) -> Chromosome:
        mutated_genes = chromosome.genes.copy()

        for gene_name, possible_values in search_space.parameters.items():
            if random.random() < self.mutation_rate:
                mutated_genes[gene_name] = random.choice(possible_values)

        return Chromosome(genes=mutated_genes)