"""Alpha prediction models: Ridge (linear baseline), LightGBM, and optional PyTorch TCN."""

from abc import ABC, abstractmethod

import lightgbm as lgb
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class BaseAlphaModel(ABC):
    """Interface for all cross-sectional alpha models."""

    name: str

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaseAlphaModel":
        """Fit model strictly on historical training fold."""

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict forward relative returns."""


class RidgeAlphaModel(BaseAlphaModel):
    """L2-regularized linear baseline with causal imputation & scaling."""

    name = "ridge"

    def __init__(self, alpha: float = 10.0) -> None:
        self.pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=alpha, random_state=42)),
            ]
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeAlphaModel":
        self.pipeline.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.pipeline.predict(X)


class LightGBMAlphaModel(BaseAlphaModel):
    """Gradient-boosted tree model tuned for noisy financial tabular features."""

    name = "lightgbm"

    def __init__(self, seed: int = 42) -> None:
        self.model = lgb.LGBMRegressor(
            n_estimators=120,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=40,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LightGBMAlphaModel":
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)


def build_alpha_model(name: str) -> BaseAlphaModel:
    """Factory for alpha models."""
    key = name.lower()
    if key == "ridge":
        return RidgeAlphaModel()
    if key == "lightgbm":
        return LightGBMAlphaModel()
    raise ValueError(f"Unknown alpha model: {name!r}. Supported: 'ridge', 'lightgbm'.")
