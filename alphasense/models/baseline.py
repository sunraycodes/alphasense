"""Modular return forecasting interface plus Linear/Ridge and Random Forest baselines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class ReturnForecaster(ABC):
    """Abstract contract shared by all Phase 6 forecasting models."""

    model_name: str

    @classmethod
    def is_available(cls) -> tuple[bool, Optional[str]]:
        """Return (True, None) if runtime dependencies for this model are installed."""
        return True, None

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ReturnForecaster":
        """Fit model exclusively on historical training observations."""

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict expected forward returns for feature matrix X."""

    def get_top_drivers(self, feature_names: list[str], top_k: int = 3) -> list[str]:
        """Return top human-readable feature drivers if supported by the model."""
        _ = (feature_names, top_k)
        return []


class HistoricalMeanForecaster(ReturnForecaster):
    """Simple statistical baseline predicting the expanding sample mean return."""

    model_name = "historical_mean_baseline"

    def __init__(self) -> None:
        self._mean_return: float = 0.0

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "HistoricalMeanForecaster":
        _ = X
        self._mean_return = float(y.mean()) if len(y) > 0 else 0.0
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self._mean_return, dtype=float)


class LinearRegressionForecaster(ReturnForecaster):
    """Regularized linear regression baseline (`StandardScaler` + `Ridge`)."""

    model_name = "linear_ridge"

    def __init__(self, alpha: float = 10.0) -> None:
        self._alpha = alpha
        self._pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=self._alpha)),
            ]
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LinearRegressionForecaster":
        self._pipeline.fit(X.to_numpy(dtype=float), y.to_numpy(dtype=float))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._pipeline.predict(X.to_numpy(dtype=float))

    def get_top_drivers(self, feature_names: list[str], top_k: int = 3) -> list[str]:
        ridge: Ridge = self._pipeline.named_steps["ridge"]
        coefs = ridge.coef_
        ranked = sorted(
            zip(feature_names, coefs),
            key=lambda item: abs(float(item[1])),
            reverse=True,
        )[:top_k]
        return [f"{name} (coef {coef:+.4f})" for name, coef in ranked]


class RandomForestForecaster(ReturnForecaster):
    """Depth-bounded Random Forest ensemble baseline for non-linear tabular signals."""

    model_name = "random_forest"

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 4,
        min_samples_leaf: int = 8,
        random_state: int = 42,
    ) -> None:
        self._model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=1,
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RandomForestForecaster":
        self._model.fit(X.to_numpy(dtype=float), y.to_numpy(dtype=float))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._model.predict(X.to_numpy(dtype=float))

    def predict_tree_std(self, X: pd.DataFrame) -> np.ndarray:
        """Compute cross-tree prediction standard deviation (epistemic spread)."""
        arr = X.to_numpy(dtype=float)
        preds = np.vstack([tree.predict(arr) for tree in self._model.estimators_])
        return np.std(preds, axis=0)

    def get_top_drivers(self, feature_names: list[str], top_k: int = 3) -> list[str]:
        importances = self._model.feature_importances_
        ranked = sorted(
            zip(feature_names, importances),
            key=lambda item: float(item[1]),
            reverse=True,
        )[:top_k]
        return [f"{name} (importance {imp:.2%})" for name, imp in ranked]
