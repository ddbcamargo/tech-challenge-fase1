from src.ml.modeling.base_modeling import BaseModeling


class LogisticRegressionModeling(BaseModeling):
    MODEL_KEY = "logistic_regression"
    DISPLAY_NAME = "Logistic Regression"
    REQUIRES_SCALER = True