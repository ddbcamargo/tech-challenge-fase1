from src.ml.modeling.base_modeling import BaseModeling


class KNNModeling(BaseModeling):
    MODEL_KEY = "knn"
    DISPLAY_NAME = "KNN"
    REQUIRES_SCALER = True