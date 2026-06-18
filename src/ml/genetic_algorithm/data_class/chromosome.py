import random
from dataclasses import dataclass, field
from typing import Any
from src.ml.genetic_algorithm.search_space import ModelSearchSpace


@dataclass
class Chromosome:
    genes: dict[str, Any]
    fitness: float = 0.0
    metrics: dict[str, float] = field(default_factory=dict)

    @classmethod
    def create_random(cls, search_space: ModelSearchSpace) -> "Chromosome":
        genes = {
            parameter_name: random.choice(possible_values)
            for parameter_name, possible_values in search_space.parameters.items()
        }

        return cls(genes=genes)