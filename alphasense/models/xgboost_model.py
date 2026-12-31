"""Gradient-boosted return forecaster powered by XGBoost."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from alphasense.models.baseline import ReturnForecaster


class XGBoostForecaster(ReturnForecaster):
    """Regularized shallow XGBoost regressor tailored for noisy equity return series."""

    model_name = "xgboost"

    def __init__(
        self,
        n_estimators: int = 80,
        max_depth: int = 3,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_lambda: float = 5.0,
        random_state: int = 42,
    ) -> None:
        self._params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "reg_lambda": reg_lambda,
            "random_state": random_state,
            "n_jobs": 1,
            "objective": "reg:squarederror",
        }
        self._model = None

    @classmethod
    def is_available(cls) -> tuple[bool, Optional[str]]:
        try:
            import xgboost  # noqa: F401

            return True, None
        except ImportError as exc:
            return False, f"xgboost not installed ({exc})"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "XGBoostForecaster":
        from xgboost import XGBRegressor

        self._model = XGBRegressor(**self._params)
        self._model.fit(X.to_numpy(dtype=float), y.to_numpy(dtype=float))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("XGBoostForecaster must be fit before calling predict().")
        return self._model.predict(X.to_numpy(dtype=float))

    def get_top_drivers(self, feature_names: list[str], top_k: int = 3) -> list[str]:
        if self._model is None:
            return []
        importances = self._model.feature_importances_
        ranked = sorted(
            zip(feature_names, importances),
            key=lambda item: float(item[1]),
            reverse=True,
        )[:top_k]
        return [f"{name} (gain {imp:.2%})" for name, imp in ranked]
