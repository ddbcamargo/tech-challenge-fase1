from src.ml.modeling.base_modeling import BaseModeling


class RandomForestModeling(BaseModeling):
    MODEL_KEY = "random_forest"
    DISPLAY_NAME = "Random Forest"
    REQUIRES_SCALER = False