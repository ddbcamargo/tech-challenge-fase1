import random
from typing import Any
from src.ml.genetic_algorithm.data_class.chromosome import Chromosome


class UniformCrossover:
    def __init__(self, crossover_rate: float = 0.8) -> None:
        self.crossover_rate = crossover_rate

    def crossover(
        self,
        first_parent: Chromosome,
        second_parent: Chromosome,
    ) -> Chromosome:
        if random.random() > self.crossover_rate:
            return Chromosome(genes=first_parent.genes.copy())

        child_genes: dict[str, Any] = {}

        for gene_name in first_parent.genes:
            if random.random() < 0.5:
                child_genes[gene_name] = first_parent.genes[gene_name]
            else:
                child_genes[gene_name] = second_parent.genes[gene_name]

        return Chromosome(genes=child_genes)