from src.ml.genetic_algorithm.data_class.model_search_space import ModelSearchSpace


class SearchSpace:
    @staticmethod
    def get_knn_search_space() -> ModelSearchSpace:
        return ModelSearchSpace(
            model_key="knn",
            requires_scaler=True,
            parameters={
                "n_neighbors": list(range(1, 32, 2)),
                "weights": ["uniform", "distance"],
                "metric": ["minkowski", "manhattan", "euclidean"],
                "p": [1, 2],
            },
        )

    @staticmethod
    def get_logistic_regression_search_space() -> ModelSearchSpace:
        return ModelSearchSpace(
            model_key="logistic_regression",
            requires_scaler=True,
            parameters={
                "solver": ["saga"],
                "l1_ratio": [0.0, 0.25, 0.5, 0.75, 1.0],
                "C": [0.001, 0.01, 0.1, 1, 10, 100],
                "max_iter": [2000, 3000, 5000],
                "class_weight": [None, "balanced"],
            }
        )

    @staticmethod
    def get_random_forest_search_space() -> ModelSearchSpace:
        return ModelSearchSpace(
            model_key="random_forest",
            requires_scaler=False,
            parameters={
                "n_estimators": [100, 200, 300, 500],
                "max_depth": [None, 3, 5, 8, 10, 15, 20],
                "min_samples_split": [2, 3, 5, 8, 10],
                "min_samples_leaf": [1, 2, 3, 4],
                "criterion": ["gini", "entropy"],
                "max_features": ["sqrt", "log2", None],
                "class_weight": [None, "balanced"],
            },
        )

    @staticmethod
    def get_all() -> list[ModelSearchSpace]:
        return [
            SearchSpace.get_knn_search_space(),
            SearchSpace.get_logistic_regression_search_space(),
            SearchSpace.get_random_forest_search_space(),
        ]