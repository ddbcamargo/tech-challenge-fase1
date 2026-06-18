from dataclasses import dataclass


@dataclass
class FitnessWeights:
    f1_score: float = 0.55
    recall: float = 0.35
    accuracy: float = 0.10
