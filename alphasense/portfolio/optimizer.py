"""Convex portfolio optimization solvers (Mean-Variance, Min-Var, Risk Parity, CVaR)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from alphasense.core.schemas import RiskPreference
from alphasense.portfolio.schemas import OptimizationStrategy

TRADING_DAYS_PER_YEAR = 252


def resolve_strategy(
    requested: OptimizationStrategy,
    risk_preference: RiskPreference,
) -> OptimizationStrategy:
    """Resolve `AUTO` into a concrete optimizer aligned with investor risk appetite."""
    if requested != OptimizationStrategy.AUTO:
        return requested
    mapping = {
        RiskPreference.CONSERVATIVE: OptimizationStrategy.MINIMUM_VARIANCE,
        RiskPreference.MODERATE: OptimizationStrategy.RISK_PARITY,
        RiskPreference.AGGRESSIVE: OptimizationStrategy.MEAN_VARIANCE,
    }
    return mapping[risk_preference]


def _regularize_covariance(cov_matrix: np.ndarray, shrinkage: float = 0.05) -> np.ndarray:
    """Apply light diagonal shrinkage so covariance is strictly positive-definite."""
    n = cov_matrix.shape[0]
    avg_var = float(np.trace(cov_matrix)) / max(1, n)
    shrunk = (1.0 - shrinkage) * cov_matrix + shrinkage * avg_var * np.eye(n)
    return 0.5 * (shrunk + shrunk.T)


def _solve_slsqp(
    objective,
    n: int,
    max_weight: float,
    sector_groups: list[tuple[list[int], float]] | None = None,
) -> np.ndarray:
    """Run bounded SLSQP optimization with sum-to-1 and optional sector-cap constraints."""
    effective_max = max(max_weight, (1.0 / n) + 1e-4)
    bounds = [(0.0, min(1.0, effective_max)) for _ in range(n)]
    constraints: list[dict] = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]

    if sector_groups:
        for indices, cap in sector_groups:
            # Only apply sector cap when feasible (i.e. remaining assets can absorb 1 - cap).
            other_capacity = (n - len(indices)) * effective_max
            if other_capacity >= (1.0 - cap) - 1e-6 and len(indices) < n:
                constraints.append(
                    {
                        "type": "ineq",
                        "fun": lambda w, idx=indices, c=cap: float(c - np.sum(w[idx])),
                    }
                )

    w0 = np.full(n, 1.0 / n, dtype=float)
    result = minimize(
        objective,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 300, "ftol": 1e-9},
    )
    if result.success and np.all(np.isfinite(result.x)):
        w = np.clip(result.x, 0.0, 1.0)
        total = float(np.sum(w))
        if total > 0.0:
            return w / total
    return w0


def _build_sector_groups(
    symbols: list[str],
    sector_map: dict[str, str] | None,
    max_sector_weight: float,
) -> list[tuple[list[int], float]]:
    if not sector_map:
        return []
    by_sector: dict[str, list[int]] = {}
    for idx, sym in enumerate(symbols):
        sec = sector_map.get(sym, "Other")
        by_sector.setdefault(sec, []).append(idx)
    return [(idxs, max_sector_weight) for idxs in by_sector.values() if len(idxs) > 0]


def optimize_weights(
    returns_df: pd.DataFrame,
    expected_annual_returns: pd.Series,
    strategy: OptimizationStrategy,
    risk_preference: RiskPreference,
    max_single_weight: float = 0.35,
    max_sector_weight: float = 0.50,
    sector_map: dict[str, str] | None = None,
) -> dict[str, float]:
    """Compute optimal long-only equity weights summing to 1.0 across candidate assets."""
    symbols = list(returns_df.columns)
    n = len(symbols)
    if n == 0:
        return {}
    if n == 1:
        return {symbols[0]: 1.0}

    resolved = resolve_strategy(strategy, risk_preference)
    mu = expected_annual_returns.reindex(symbols).fillna(0.0).to_numpy(dtype=float)
    cov = _regularize_covariance(
        returns_df.cov().to_numpy(dtype=float) * TRADING_DAYS_PER_YEAR
    )
    sector_groups = _build_sector_groups(symbols, sector_map, max_sector_weight)

    if resolved == OptimizationStrategy.MINIMUM_VARIANCE:
        def obj(w: np.ndarray) -> float:
            return float(w @ cov @ w)

    elif resolved == OptimizationStrategy.RISK_PARITY:
        def obj(w: np.ndarray) -> float:
            port_var = float(w @ cov @ w)
            if port_var <= 1e-12:
                return 0.0
            marginal_contrib = cov @ w
            risk_contrib = w * marginal_contrib
            target = port_var / n
            return float(np.sum((risk_contrib - target) ** 2)) * 1e4

    elif resolved == OptimizationStrategy.CVAR_OPTIMIZATION:
        ret_matrix = returns_df.to_numpy(dtype=float)

        def obj(w: np.ndarray) -> float:
            losses = -(ret_matrix @ w)
            var_95 = float(np.quantile(losses, 0.95))
            tail = losses[losses >= var_95]
            cvar_95 = float(tail.mean()) if len(tail) > 0 else var_95
            # Slight return tilt breaks ties in favor of higher expected return.
            return cvar_95 * 100.0 - 0.15 * float(mu @ w)

    else:
        # MEAN_VARIANCE: Maximize (w^T mu - (gamma / 2) * w^T Sigma w)
        gamma_map = {
            RiskPreference.CONSERVATIVE: 6.0,
            RiskPreference.MODERATE: 3.5,
            RiskPreference.AGGRESSIVE: 1.8,
        }
        gamma = gamma_map[risk_preference]

        def obj(w: np.ndarray) -> float:
            expected_r = float(mu @ w)
            variance = float(w @ cov @ w)
            return -(expected_r - 0.5 * gamma * variance)

    weights = _solve_slsqp(
        obj,
        n=n,
        max_weight=max_single_weight,
        sector_groups=sector_groups,
    )
    return {sym: round(float(weights[i]), 6) for i, sym in enumerate(symbols)}
