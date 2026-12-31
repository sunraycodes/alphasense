"""Purged walk-forward time-series cross-validation & transaction-cost-aware model evaluation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from alphasense.models.baseline import ReturnForecaster
from alphasense.models.schemas import ModelPerformanceMetrics


@dataclass(frozen=True)
class WalkForwardFold:
    """Index slices for one expanding-window purged walk-forward fold."""

    train_end: int  # exclusive upper index for training rows
    test_start: int
    test_end: int  # exclusive upper index for test rows


def generate_walk_forward_splits(
    n_samples: int,
    purge_gap: int,
    n_splits: int = 4,
    min_train_fraction: float = 0.50,
) -> list[WalkForwardFold]:
    """Generate expanding-window time-series splits with a strict label-purge gap.

    For every training observation `t < train_end`, its forward target ends at
    `t + purge_gap`. By enforcing `test_start >= train_end + purge_gap`, no
    training label ever overlaps with the out-of-sample test period.
    """
    if n_samples < 40:
        raise ValueError(
            f"At least 40 labeled observations are required for walk-forward validation (got {n_samples})."
        )

    safe_gap = max(1, purge_gap)
    min_train = max(25, int(n_samples * min_train_fraction))
    available_for_test = n_samples - min_train - safe_gap
    if available_for_test < 6:
        # Compress min_train slightly on shorter series while preserving purge_gap.
        min_train = max(20, n_samples - safe_gap - max(6, n_splits * 2))
        available_for_test = n_samples - min_train - safe_gap
        if available_for_test < 4:
            raise ValueError(
                "Insufficient observations to form purged walk-forward validation folds."
            )

    actual_splits = max(2, min(n_splits, available_for_test // 2))
    step = max(2, available_for_test // actual_splits)

    folds: list[WalkForwardFold] = []
    for k in range(actual_splits):
        test_start = min_train + safe_gap + k * step
        test_end = n_samples if k == actual_splits - 1 else min(n_samples, test_start + step)
        train_end = test_start - safe_gap
        if train_end >= 20 and test_end > test_start:
            folds.append(
                WalkForwardFold(
                    train_end=train_end,
                    test_start=test_start,
                    test_end=test_end,
                )
            )
    return folds


def evaluate_model_walk_forward(
    model_factory: Callable[[], ReturnForecaster],
    model_cls: type[ReturnForecaster],
    X: pd.DataFrame,
    y: pd.Series,
    folds: list[WalkForwardFold],
    horizon_days: int,
    transaction_cost_bps: float = 15.0,
) -> tuple[ModelPerformanceMetrics, np.ndarray]:
    """Evaluate a candidate forecaster strictly out-of-sample across purged folds.

    Returns:
        Tuple of (ModelPerformanceMetrics, oos_residuals = y_true - y_pred).
    """
    available, reason = model_cls.is_available()
    if not available:
        return (
            ModelPerformanceMetrics(
                model_name=model_cls.model_name,
                available=False,
                unavailable_reason=reason,
            ),
            np.array([], dtype=float),
        )

    all_true: list[float] = []
    all_pred: list[float] = []
    gross_trades: list[float] = []
    net_trades: list[float] = []

    round_trip_cost = 2.0 * (transaction_cost_bps / 10_000.0)

    for fold in folds:
        X_train = X.iloc[: fold.train_end]
        y_train = y.iloc[: fold.train_end]
        X_test = X.iloc[fold.test_start : fold.test_end]
        y_test = y.iloc[fold.test_start : fold.test_end]

        model = model_factory()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        y_true_arr = y_test.to_numpy(dtype=float)
        all_true.extend(y_true_arr.tolist())
        all_pred.extend(np.asarray(preds, dtype=float).tolist())

        # Non-overlapping period trades spaced by `horizon_days` to avoid overlapping double-counting.
        for idx in range(0, len(y_true_arr), max(1, horizon_days)):
            p = float(preds[idx])
            actual = float(y_true_arr[idx])
            if p > 0.0:
                gross_trades.append(actual)
                net_trades.append(actual - round_trip_cost)
            else:
                # Stay in cash (0% return, no brokerage drag) when predicted return <= 0.
                gross_trades.append(0.0)
                net_trades.append(0.0)

    y_true_np = np.asarray(all_true, dtype=float)
    y_pred_np = np.asarray(all_pred, dtype=float)
    residuals = y_true_np - y_pred_np

    rmse = float(np.sqrt(np.mean(np.square(residuals))))
    mae = float(np.mean(np.abs(residuals)))

    ss_res = float(np.sum(np.square(residuals)))
    ss_tot = float(np.sum(np.square(y_true_np - np.mean(y_true_np))))
    oos_r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    dir_acc = float(np.mean((y_pred_np >= 0.0) == (y_true_np >= 0.0))) * 100.0

    gross_cum = float(np.prod(1.0 + np.asarray(gross_trades, dtype=float)) - 1.0) if gross_trades else 0.0
    net_arr = np.asarray(net_trades, dtype=float)
    net_cum = float(np.prod(1.0 + net_arr) - 1.0) if len(net_arr) > 0 else 0.0

    net_sharpe = 0.0
    if len(net_arr) >= 2 and float(np.std(net_arr, ddof=1)) > 1e-9:
        periods_per_year = 252.0 / max(1, horizon_days)
        net_sharpe = float(
            (np.mean(net_arr) / np.std(net_arr, ddof=1)) * math.sqrt(periods_per_year)
        )

    # Composite out-of-sample selection score: lower RMSE + higher directional accuracy & net Sharpe.
    selection_score = round(
        (-rmse * 100.0) + (0.05 * dir_acc) + (0.25 * net_sharpe),
        4,
    )

    metrics = ModelPerformanceMetrics(
        model_name=model_cls.model_name,
        available=True,
        folds_evaluated=len(folds),
        oos_samples=len(y_true_np),
        oos_rmse_pct=round(rmse * 100.0, 3),
        oos_mae_pct=round(mae * 100.0, 3),
        oos_r2=round(oos_r2, 4),
        directional_accuracy_pct=round(dir_acc, 2),
        gross_strategy_return_pct=round(gross_cum * 100.0, 2),
        net_strategy_return_pct=round(net_cum * 100.0, 2),
        net_strategy_sharpe=round(net_sharpe, 3),
        selection_score=selection_score,
    )
    return metrics, residuals
