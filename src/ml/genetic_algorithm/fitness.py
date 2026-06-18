from src.ml.genetic_algorithm.data_class.fitness_weights import FitnessWeights
from typing import Any
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


class FitnessCalculator:
    def __init__(self, weights: FitnessWeights | None = None) -> None:
        self.weights = weights or FitnessWeights()

    def calculate_metrics(self, y_true: Any, y_pred: Any) -> dict[str, float]:
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1_score": f1_score(y_true, y_pred, zero_division=0),
        }

    def calculate_fitness(self, metrics: dict[str, float]) -> float:
        return (
            self.weights.f1_score * metrics["f1_score"]
            + self.weights.recall * metrics["recall"]
            + self.weights.accuracy * metrics["accuracy"]
        )

    def evaluate(self, y_true: Any, y_pred: Any) -> dict[str, float]:
        metrics = self.calculate_metrics(y_true, y_pred)

        return {
            **metrics,
            "fitness": self.calculate_fitness(metrics),
        }