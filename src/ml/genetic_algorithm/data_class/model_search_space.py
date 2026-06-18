from dataclasses import dataclass
from typing import Any


@dataclass
class ModelSearchSpace:
    model_key: str
    parameters: dict[str, list[Any]]
    requires_scaler: bool