"""Phase 8 Monte Carlo Investment Scenario Simulator (correlated GBM + stress shocks)."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from alphasense.core.schemas import InvestmentConstraints
from alphasense.providers.base import Exchange, HistoricalSeries
from alphasense.providers.service import MarketDataService
from alphasense.providers.universe import canonicalize_symbol


class ScenarioOutcome(BaseModel):
    """Simulated portfolio outcome under a named scenario."""

    scenario_name: str
    percentile_or_shock: str
    estimated_portfolio_value_inr: float
    potential_profit_inr: float
    potential_loss_inr: float
    return_pct: float
    max_estimated_drawdown_pct: float = Field(ge=0.0, le=100.0)
    description: str


class MonteCarloSimulationRequest(BaseModel):
    """API request payload for Monte Carlo portfolio scenario simulation."""

    constraints: InvestmentConstraints
    allocations: dict[str, float] = Field(
        ...,
        description="Mapping of ticker symbol to portfolio weight in [0, 1]. Remainder is Cash.",
    )
    exchange: Exchange = Exchange.NSE
    period: str = "1y"
    num_simulations: int = Field(default=2000, ge=200, le=10000)
    random_seed: Optional[int] = Field(default=42)


class MonteCarloSimulationResponse(BaseModel):
    """Complete probabilistic Monte Carlo simulation report."""

    as_of_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    capital_inr: float = Field(gt=0.0)
    max_loss_inr: float = Field(gt=0.0)
    horizon_trading_days: int = Field(ge=1)
    num_simulations: int
    equity_allocation_pct: float = Field(ge=0.0, le=100.0)
    cash_buffer_pct: float = Field(ge=0.0, le=100.0)

    probability_of_loss_pct: float = Field(ge=0.0, le=100.0)
    probability_of_breaching_max_loss_pct: float = Field(ge=0.0, le=100.0)
    median_terminal_value_inr: float
    mean_terminal_value_inr: float
    p05_terminal_value_inr: float
    p95_terminal_value_inr: float

    scenarios: list[ScenarioOutcome]
    assumptions: list[str]
    disclaimer: str = (
        "Simulated Monte Carlo outcomes are probabilistic projections under stated assumptions "
        "and are NEVER guaranteed or certain. Real markets exhibit fat tails and regime shifts."
    )


def _max_drawdown_along_paths(paths: np.ndarray) -> np.ndarray:
    """Compute maximum percentage drawdown for each simulated path (shape: [n_sims, n_steps+1])."""
    running_max = np.maximum.accumulate(paths, axis=1)
    drawdowns = (paths / np.maximum(running_max, 1e-9)) - 1.0
    return np.abs(np.min(drawdowns, axis=1)) * 100.0


def run_monte_carlo_simulation(
    series_map: dict[str, HistoricalSeries],
    allocations: dict[str, float],
    constraints: InvestmentConstraints,
    num_simulations: int = 2000,
    random_seed: Optional[int] = 42,
    risk_free_rate_annual: float = 0.0675,
) -> MonteCarloSimulationResponse:
    """Simulate correlated multi-asset equity + cash paths using Cholesky GBM."""
    clean_weights = {k: float(v) for k, v in allocations.items() if v > 0.0}
    total_eq = sum(clean_weights.values())
    if total_eq > 1.0 + 1e-6:
        raise ValueError("Total equity allocation cannot exceed 100% of capital.")
    total_eq = min(1.0, total_eq)
    cash_weight = max(0.0, 1.0 - total_eq)
    horizon_days = constraints.horizon.trading_days
    capital = constraints.capital_inr

    if total_eq == 0.0:
        cash_scenarios = [
            ScenarioOutcome(
                scenario_name=name,
                percentile_or_shock=label,
                estimated_portfolio_value_inr=round(capital, 2),
                potential_profit_inr=0.0,
                potential_loss_inr=0.0,
                return_pct=0.0,
                max_estimated_drawdown_pct=0.0,
                description="100% Cash allocation preserves nominal capital.",
            )
            for name, label in (
                ("Optimistic", "90th Percentile"),
                ("Base", "50th Percentile"),
                ("Pessimistic", "10th Percentile"),
                ("Severe Stress", "3x Volatility Shock"),
            )
        ]
        return MonteCarloSimulationResponse(
            capital_inr=capital,
            max_loss_inr=constraints.max_loss_inr,
            horizon_trading_days=horizon_days,
            num_simulations=num_simulations,
            equity_allocation_pct=0.0,
            cash_buffer_pct=100.0,
            probability_of_loss_pct=0.0,
            probability_of_breaching_max_loss_pct=0.0,
            median_terminal_value_inr=round(capital, 2),
            mean_terminal_value_inr=round(capital, 2),
            p05_terminal_value_inr=round(capital, 2),
            p95_terminal_value_inr=round(capital, 2),
            scenarios=cash_scenarios,
            assumptions=["100% Cash portfolio with 0% equity exposure and 0% modeled price drawdown."],
        )

    price_cols: dict[str, pd.Series] = {}
    for sym in clean_weights:
        if sym not in series_map:
            raise ValueError(f"Missing historical series for '{sym}'.")
        df = series_map[sym].to_dataframe()
        price_cols[sym] = df["adj_close"].where(df["adj_close"].notna(), df["close"])

    prices_df = pd.concat(price_cols, axis=1, join="inner").dropna()
    log_returns = np.log(prices_df / prices_df.shift(1)).dropna()
    if len(log_returns) < 15:
        raise ValueError("At least 15 overlapping sessions required for Monte Carlo simulation.")

    symbols = list(log_returns.columns)
    w_vec = np.array([clean_weights[s] for s in symbols], dtype=float)
    n_assets = len(symbols)

    # Conservative daily drift: shrink sample mean 50% toward risk-free + modest equity premium.
    sample_mu_d = log_returns.mean().to_numpy(dtype=float)
    prior_mu_d = (risk_free_rate_annual + 0.04) / 252.0
    mu_d = 0.50 * sample_mu_d + 0.50 * prior_mu_d

    cov_d = log_returns.cov().to_numpy(dtype=float)
    # Regularize covariance for guaranteed Cholesky stability.
    avg_var = float(np.trace(cov_d)) / max(1, n_assets)
    cov_reg = 0.95 * cov_d + 0.05 * avg_var * np.eye(n_assets) + 1e-10 * np.eye(n_assets)
    chol = np.linalg.cholesky(cov_reg)
    var_diag = np.diag(cov_reg)
    drift = mu_d - 0.5 * var_diag

    rng = np.random.default_rng(random_seed)
    # Shape: (num_simulations, horizon_days, n_assets)
    z = rng.standard_normal((num_simulations, horizon_days, n_assets))
    correlated_shocks = z @ chol.T
    daily_log_ret = drift[None, None, :] + correlated_shocks

    # Cumulative equity value per asset starting at weight * capital.
    cum_log_ret = np.cumsum(daily_log_ret, axis=1)
    asset_paths = np.exp(cum_log_ret) * (w_vec[None, None, :] * capital)
    equity_total_paths = np.sum(asset_paths, axis=2)  # (num_simulations, horizon_days)

    cash_inr = cash_weight * capital
    portfolio_paths = np.concatenate(
        [
            np.full((num_simulations, 1), capital, dtype=float),
            equity_total_paths + cash_inr,
        ],
        axis=1,
    )

    terminal_vals = portfolio_paths[:, -1]
    path_drawdowns = _max_drawdown_along_paths(portfolio_paths)

    prob_loss = round(float(np.mean(terminal_vals < capital) * 100.0), 2)
    prob_breach = round(
        float(np.mean((capital - terminal_vals) > constraints.max_loss_inr) * 100.0),
        2,
    )

    # Severe stress scenario: 2.2x volatility + negative drift shock over horizon.
    stress_cov = cov_reg * (2.2 ** 2)
    stress_chol = np.linalg.cholesky(stress_cov)
    stress_drift = np.full(n_assets, -0.15 / 252.0) - 0.5 * np.diag(stress_cov)
    stress_z = rng.standard_normal((max(500, num_simulations // 2), horizon_days, n_assets))
    stress_log = stress_drift[None, None, :] + (stress_z @ stress_chol.T)
    stress_assets = np.exp(np.cumsum(stress_log, axis=1)) * (w_vec[None, None, :] * capital)
    stress_paths = np.concatenate(
        [
            np.full((stress_assets.shape[0], 1), capital, dtype=float),
            np.sum(stress_assets, axis=2) + cash_inr,
        ],
        axis=1,
    )
    stress_terminal = stress_paths[:, -1]
    stress_dd = _max_drawdown_along_paths(stress_paths)

    def _build_outcome(
        name: str,
        label: str,
        val: float,
        dd_pct: float,
        desc: str,
    ) -> ScenarioOutcome:
        diff = val - capital
        return ScenarioOutcome(
            scenario_name=name,
            percentile_or_shock=label,
            estimated_portfolio_value_inr=round(val, 2),
            potential_profit_inr=round(max(0.0, diff), 2),
            potential_loss_inr=round(max(0.0, -diff), 2),
            return_pct=round((diff / capital) * 100.0, 2),
            max_estimated_drawdown_pct=round(dd_pct, 2),
            description=desc,
        )

    p90_val = float(np.quantile(terminal_vals, 0.90))
    p50_val = float(np.quantile(terminal_vals, 0.50))
    p10_val = float(np.quantile(terminal_vals, 0.10))
    stress_p05_val = float(np.quantile(stress_terminal, 0.05))

    scenarios = [
        _build_outcome(
            "Optimistic",
            "90th Percentile",
            p90_val,
            float(np.quantile(path_drawdowns, 0.25)),
            "Favorable market trend with controlled intra-horizon pullbacks.",
        ),
        _build_outcome(
            "Base",
            "50th Percentile (Median)",
            p50_val,
            float(np.quantile(path_drawdowns, 0.50)),
            "Central expectation under shrunk historical drift and normal volatility.",
        ),
        _build_outcome(
            "Pessimistic",
            "10th Percentile",
            p10_val,
            float(np.quantile(path_drawdowns, 0.90)),
            "Adverse market conditions representing a 1-in-10 downside outcome.",
        ),
        _build_outcome(
            "Severe Stress",
            "5th Percentile under 2.2x Vol Shock",
            stress_p05_val,
            float(np.quantile(stress_dd, 0.95)),
            "Crisis-regime stress test combining -15% annualized drift with 2.2x volatility spike.",
        ),
    ]

    assumptions = [
        f"Simulated {num_simulations:,} correlated Geometric Brownian Motion paths over {horizon_days} trading sessions.",
        "Daily drifts shrunk 50% toward Indian risk-free + 4% equity premium to avoid extrapolating short-term bubbles.",
        "Asset correlations modeled via Cholesky decomposition of regularized historical log-return covariance.",
        "Uninvested cash buffer earns 0% nominal return (conservative lower bound).",
    ]

    return MonteCarloSimulationResponse(
        capital_inr=capital,
        max_loss_inr=constraints.max_loss_inr,
        horizon_trading_days=horizon_days,
        num_simulations=num_simulations,
        equity_allocation_pct=round(total_eq * 100.0, 2),
        cash_buffer_pct=round(cash_weight * 100.0, 2),
        probability_of_loss_pct=prob_loss,
        probability_of_breaching_max_loss_pct=prob_breach,
        median_terminal_value_inr=round(p50_val, 2),
        mean_terminal_value_inr=round(float(np.mean(terminal_vals)), 2),
        p05_terminal_value_inr=round(float(np.quantile(terminal_vals, 0.05)), 2),
        p95_terminal_value_inr=round(float(np.quantile(terminal_vals, 0.95)), 2),
        scenarios=scenarios,
        assumptions=assumptions,
    )


class PortfolioSimulatorService:
    """Fetches historical series and runs Monte Carlo scenario simulations."""

    def __init__(
        self,
        market_service: MarketDataService,
        risk_free_rate_annual: float = 0.0675,
    ) -> None:
        self.market_service = market_service
        self.risk_free_rate_annual = risk_free_rate_annual

    def simulate(self, request: MonteCarloSimulationRequest) -> MonteCarloSimulationResponse:
        clean_allocs: dict[str, float] = {}
        for raw_sym, weight in request.allocations.items():
            sym = canonicalize_symbol(raw_sym)
            clean_allocs[sym] = clean_allocs.get(sym, 0.0) + float(weight)

        series_map: dict[str, HistoricalSeries] = {}
        for sym, weight in clean_allocs.items():
            if weight > 0.0:
                series_map[sym] = self.market_service.get_historical_ohlcv(
                    symbol=sym,
                    exchange=request.exchange,
                    period=request.period,
                    interval="1d",
                )

        return run_monte_carlo_simulation(
            series_map=series_map,
            allocations=clean_allocs,
            constraints=request.constraints,
            num_simulations=request.num_simulations,
            random_seed=request.random_seed,
            risk_free_rate_annual=self.risk_free_rate_annual,
        )
