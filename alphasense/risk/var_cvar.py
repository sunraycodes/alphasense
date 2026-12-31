"""Historical and Parametric Value at Risk (VaR) & Conditional VaR (CVaR) engine."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm

from alphasense.risk.schemas import VaRMetrics


def compute_historical_var_cvar(
    returns: pd.Series,
    confidence: float = 0.95,
    horizon_days: int = 1,
) -> tuple[float, float]:
    """Compute Historical Simulation VaR and CVaR (positive loss %) for a horizon.

    Args:
        returns: Daily simple return series (e.g. 0.01 = +1%).
        confidence: Confidence level in (0, 1), e.g., 0.95 or 0.99.
        horizon_days: Holding window in trading sessions for sqrt(T) scaling.

    Returns:
        Tuple of (var_pct, cvar_pct) as positive loss percentages capped at 100%.
    """
    clean = returns.dropna().astype(float)
    if clean.empty:
        raise ValueError("Return series cannot be empty when computing VaR/CVaR.")
    if not (0.5 < confidence < 1.0):
        raise ValueError("Confidence level must lie strictly between 0.5 and 1.0.")

    losses = -clean.to_numpy()
    var_daily = float(np.quantile(losses, confidence))
    tail_losses = losses[losses >= var_daily]
    cvar_daily = float(tail_losses.mean()) if len(tail_losses) > 0 else var_daily

    var_daily = max(0.0, var_daily)
    cvar_daily = max(var_daily, cvar_daily)

    scale = math.sqrt(max(1, horizon_days))
    var_horizon_pct = min(100.0, var_daily * scale * 100.0)
    cvar_horizon_pct = min(100.0, cvar_daily * scale * 100.0)
    return round(var_horizon_pct, 4), round(cvar_horizon_pct, 4)


def compute_parametric_var_cvar(
    returns: pd.Series,
    confidence: float = 0.95,
    horizon_days: int = 1,
) -> tuple[float, float]:
    """Compute Gaussian Parametric VaR and Analytical Expected Shortfall (CVaR).

    Under N(mu, sigma^2), analytical CVaR at confidence alpha is:
        CVaR = -mu_h + sigma_h * phi(z_alpha) / (1 - alpha)
    """
    clean = returns.dropna().astype(float)
    if len(clean) < 2:
        raise ValueError("At least 2 return observations are required for parametric VaR.")
    if not (0.5 < confidence < 1.0):
        raise ValueError("Confidence level must lie strictly between 0.5 and 1.0.")

    mu_d = float(clean.mean())
    sigma_d = float(clean.std(ddof=1))

    t = float(max(1, horizon_days))
    mu_h = mu_d * t
    sigma_h = sigma_d * math.sqrt(t)

    z = float(norm.ppf(confidence))
    var_loss = max(0.0, -mu_h + z * sigma_h)
    cvar_loss = max(var_loss, -mu_h + sigma_h * float(norm.pdf(z)) / (1.0 - confidence))

    return round(min(100.0, var_loss * 100.0), 4), round(min(100.0, cvar_loss * 100.0), 4)


def compute_var_metrics(
    returns: pd.Series,
    evaluated_exposure_inr: float,
    horizon_trading_days: int = 21,
) -> VaRMetrics:
    """Compute full daily and horizon VaR/CVaR metrics for a position or portfolio."""
    clean = returns.dropna().astype(float)
    if len(clean) < 5:
        raise ValueError("At least 5 return observations are required for VaR analysis.")

    d_var_95, d_cvar_95 = compute_historical_var_cvar(clean, confidence=0.95, horizon_days=1)
    d_var_99, d_cvar_99 = compute_historical_var_cvar(clean, confidence=0.99, horizon_days=1)

    h_var_95, h_cvar_95 = compute_historical_var_cvar(
        clean, confidence=0.95, horizon_days=horizon_trading_days
    )
    h_pvar_95, h_pcvar_95 = compute_parametric_var_cvar(
        clean, confidence=0.95, horizon_days=horizon_trading_days
    )
    h_var_99, h_cvar_99 = compute_historical_var_cvar(
        clean, confidence=0.99, horizon_days=horizon_trading_days
    )

    # Use conservative max of historical and parametric 95% estimates for INR capital protection.
    conservative_var_95_pct = max(h_var_95, h_pvar_95)
    conservative_cvar_95_pct = max(h_cvar_95, h_pcvar_95)

    var_inr = round(evaluated_exposure_inr * (conservative_var_95_pct / 100.0), 2)
    cvar_inr = round(evaluated_exposure_inr * (conservative_cvar_95_pct / 100.0), 2)

    return VaRMetrics(
        horizon_trading_days=horizon_trading_days,
        sample_observations=len(clean),
        daily_var_95_pct=d_var_95,
        daily_cvar_95_pct=d_cvar_95,
        daily_var_99_pct=d_var_99,
        daily_cvar_99_pct=d_cvar_99,
        horizon_hist_var_95_pct=h_var_95,
        horizon_hist_cvar_95_pct=h_cvar_95,
        horizon_param_var_95_pct=h_pvar_95,
        horizon_param_cvar_95_pct=h_pcvar_95,
        horizon_hist_var_99_pct=h_var_99,
        horizon_hist_cvar_99_pct=h_cvar_99,
        evaluated_exposure_inr=round(evaluated_exposure_inr, 2),
        horizon_var_95_inr=var_inr,
        horizon_cvar_95_inr=cvar_inr,
    )
