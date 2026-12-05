"""Simple voting ensemble used as a candidate/deployed model (pickle-friendly, no heavy imports)."""
from __future__ import annotations

import numpy as np

from src.features import catboost_frame

_FRAMES = {"lightgbm": lambda X: X, "catboost": catboost_frame}


class AverageEnsemble:
    """Averages the log-space predictions of several fitted models.

    ``members`` is a list of (name, fitted_model); ``name`` selects the input frame
    ('lightgbm' takes category dtypes as-is, 'catboost' needs string categoricals).
    Like the single models, ``predict`` returns log1p(kWh).
    """

    def __init__(self, members: list[tuple[str, object]]):
        self.members = members

    def predict(self, X) -> np.ndarray:
        return np.mean([m.predict(_FRAMES[name](X)) for name, m in self.members], axis=0)
