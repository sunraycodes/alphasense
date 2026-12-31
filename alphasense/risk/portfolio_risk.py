"""Portfolio correlation, concentration (HHI), and constraint verification analytics."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

from alphasense.core.schemas import InvestmentConstraints
from alphasense.providers.base import HistoricalSeries
from alphasense.providers.universe import get_stock_metadata
from alphasense.risk.drawdown import compute_drawdown_metrics, compute_performance_ratios
from alphasense.risk.schemas import (
    ConcentrationMetrics,
    CorrelationReport,
    PortfolioRiskReport,
)
from alphasense.risk.var_cvar import compute_var_metrics


def compute_correlation_report(
    returns_df: pd.DataFrame,
    high_corr_threshold: float = 0.75,
) -> CorrelationReport:
    """Compute pairwise Pearson correlation matrix and flag tightly coupled pairs."""
    symbols = list(returns_df.columns)
    if len(symbols) == 1:
        sym = symbols[0]
        return CorrelationReport(
            symbols=[sym],
            matrix={sym: {sym: 1.0}},
            avg_pairwise_correlation=1.0,
            high_correlation_pairs=[],
        )

    corr_df = returns_df.corr().fillna(0.0)
    matrix: dict[str, dict[str, float]] = {}
    pairwise_vals: list[float] = []
    high_pairs: list[str] = []

    for i, sym_a in enumerate(symbols):
        matrix[sym_a] = {}
        for j, sym_b in enumerate(symbols):
            val = round(float(corr_df.loc[sym_a, sym_b]), 4)
            matrix[sym_a][sym_b] = val
            if j > i:
                pairwise_vals.append(val)
                if val >= high_corr_threshold:
                    high_pairs.append(f"{sym_a} & {sym_b} ({val:.2f})")

    avg_corr = round(float(np.mean(pairwise_vals)), 4) if pairwise_vals else 0.0
    return CorrelationReport(
        symbols=symbols,
        matrix=matrix,
        avg_pairwise_correlation=avg_corr,
        high_correlation_pairs=high_pairs,
    )


def compute_concentration_metrics(
    weights: dict[str, float],
    sector_map: Optional[dict[str, str]] = None,
) -> ConcentrationMetrics:
    """Compute Herfindahl-Hirschman Index (HHI), effective N, and sector weights."""
    positive_weights = {k: max(0.0, float(v)) for k, v in weights.items() if v > 0.0}
    total_equity = sum(positive_weights.values())
    if total_equity <= 0.0:
        return ConcentrationMetrics(
            hhi=0.0,
            effective_holdings=0.0,
            max_single_weight_pct=0.0,
            sector_weights_pct={},
            concentration_warnings=["Portfolio is 100% in cash (no equity concentration risk)."],
        )

    # Normalize within invested equity for HHI diversification check, and report % of total capital.
    norm_weights = {k: v / total_equity for k, v in positive_weights.items()}
    hhi = round(sum(w * w for w in norm_weights.values()), 4)
    effective_n = round(1.0 / hhi, 2) if hhi > 0.0 else 0.0
    max_single_pct = round(max(positive_weights.values()) * 100.0, 2)

    sector_weights: dict[str, float] = {}
    for sym, w in positive_weights.items():
        sector = (sector_map or {}).get(sym)
        if not sector:
            meta = get_stock_metadata(sym)
            sector = meta.sector if meta else "Other / Unclassified"
        sector_weights[sector] = round(sector_weights.get(sector, 0.0) + w * 100.0, 2)

    warnings: list[str] = []
    if max_single_pct > 35.0:
        warnings.append(
            f"Single-stock concentration is elevated ({max_single_pct:.1f}% > 35%)."
        )
    for sec, sec_pct in sector_weights.items():
        if sec_pct > 45.0:
            warnings.append(
                f"Sector concentration in '{sec}' ({sec_pct:.1f}%) increases sector-specific risk."
            )
    if len(positive_weights) > 1 and effective_n < 2.0:
        warnings.append(
            f"Low diversification: effective holdings = {effective_n:.2f}."
        )

    return ConcentrationMetrics(
        hhi=hhi,
        effective_holdings=effective_n,
        max_single_weight_pct=max_single_pct,
        sector_weights_pct=sector_weights,
        concentration_warnings=warnings,
    )


def evaluate_portfolio_risk(
    series_map: dict[str, HistoricalSeries],
    weights: dict[str, float],
    constraints: InvestmentConstraints,
    risk_free_rate_annual: float = 0.0675,
    sector_map: Optional[dict[str, str]] = None,
) -> PortfolioRiskReport:
    """Evaluate portfolio-level VaR, CVaR, drawdown, correlation, and constraint compliance."""
    if not weights:
        raise ValueError("At least one stock allocation weight must be provided.")

    clean_weights: dict[str, float] = {}
    for sym, w in weights.items():
        if w < 0.0:
            raise ValueError(f"Negative weight ({w}) is not allowed for long-only equity '{sym}'.")
        if w > 0.0:
            if sym not in series_map:
                raise ValueError(f"Missing historical price series for allocated symbol '{sym}'.")
            clean_weights[sym] = float(w)

    total_equity_weight = sum(clean_weights.values())
    if total_equity_weight > 1.0 + 1e-6:
        raise ValueError(
            f"Total equity allocation ({total_equity_weight * 100:.2f}%) cannot exceed 100% of capital."
        )
    total_equity_weight = min(1.0, total_equity_weight)
    cash_weight = max(0.0, 1.0 - total_equity_weight)

    equity_exposure_inr = round(constraints.capital_inr * total_equity_weight, 2)
    cash_buffer_inr = round(constraints.capital_inr * cash_weight, 2)
    horizon_days = constraints.horizon.trading_days

    if total_equity_weight == 0.0:
        return PortfolioRiskReport(
            as_of_utc=datetime.now(timezone.utc),
            capital_inr=constraints.capital_inr,
            max_loss_inr=constraints.max_loss_inr,
            horizon_trading_days=horizon_days,
            equity_allocation_pct=0.0,
            cash_buffer_pct=100.0,
            equity_exposure_inr=0.0,
            cash_buffer_inr=constraints.capital_inr,
            portfolio_volatility_annual_pct=0.0,
            portfolio_sharpe=None,
            portfolio_sortino=None,
            portfolio_var_95_inr=0.0,
            portfolio_cvar_95_inr=0.0,
            portfolio_max_drawdown_pct=0.0,
            correlation=CorrelationReport(
                symbols=[],
                matrix={},
                avg_pairwise_correlation=0.0,
                high_correlation_pairs=[],
            ),
            concentration=compute_concentration_metrics({}, sector_map=sector_map),
            constraint_satisfied=True,
            constraint_notes=["100% cash allocation satisfies maximum acceptable loss limit."],
        )

    # Align daily returns across all allocated equities.
    price_columns: dict[str, pd.Series] = {}
    for sym in clean_weights:
        df = series_map[sym].to_dataframe()
        if df.empty:
            raise ValueError(f"Historical data for '{sym}' is empty.")
        price_columns[sym] = df["adj_close"].where(df["adj_close"].notna(), df["close"])

    prices_df = pd.concat(price_columns, axis=1, join="inner").dropna()
    returns_df = prices_df.pct_change().dropna()
    if len(returns_df) < 10:
        raise ValueError(
            "At least 10 overlapping trading sessions are required across holdings for portfolio risk."
        )

    # Compute portfolio return series including uninvested cash earning 0% daily (conservative).
    weight_vec = np.array([clean_weights[sym] for sym in returns_df.columns], dtype=float)
    port_returns = pd.Series(
        returns_df.to_numpy() @ weight_vec,
        index=returns_df.index,
        name="portfolio",
    )
    port_equity_curve = (1.0 + port_returns).cumprod() * constraints.capital_inr

    ratios = compute_performance_ratios(
        returns=port_returns,
        benchmark_returns=None,
        risk_free_rate_annual=risk_free_rate_annual,
        horizon_trading_days=horizon_days,
    )
    var_metrics = compute_var_metrics(
        returns=port_returns,
        evaluated_exposure_inr=constraints.capital_inr,
        horizon_trading_days=horizon_days,
    )
    drawdown = compute_drawdown_metrics(port_equity_curve)
    correlation = compute_correlation_report(returns_df)
    concentration = compute_concentration_metrics(clean_weights, sector_map=sector_map)

    satisfied = var_metrics.horizon_cvar_95_inr <= constraints.max_loss_inr + 1e-6
    notes: list[str] = []
    if satisfied:
        notes.append(
            f"Modeled 95% horizon CVaR (₹{var_metrics.horizon_cvar_95_inr:,.2f}) is within "
            f"your maximum acceptable loss (₹{constraints.max_loss_inr:,.2f})."
        )
    else:
        excess = round(var_metrics.horizon_cvar_95_inr - constraints.max_loss_inr, 2)
        notes.append(
            f"Constraint Violation: Modeled 95% horizon CVaR (₹{var_metrics.horizon_cvar_95_inr:,.2f}) "
            f"exceeds your ₹{constraints.max_loss_inr:,.2f} loss limit by ₹{excess:,.2f}. "
            "Reduce equity exposure or shift capital into cash."
        )

    if correlation.high_correlation_pairs:
        notes.append(
            "High correlation detected between: "
            + ", ".join(correlation.high_correlation_pairs)
            + "."
        )

    return PortfolioRiskReport(
        as_of_utc=datetime.now(timezone.utc),
        capital_inr=constraints.capital_inr,
        max_loss_inr=constraints.max_loss_inr,
        horizon_trading_days=horizon_days,
        equity_allocation_pct=round(total_equity_weight * 100.0, 2),
        cash_buffer_pct=round(cash_weight * 100.0, 2),
        equity_exposure_inr=equity_exposure_inr,
        cash_buffer_inr=cash_buffer_inr,
        portfolio_volatility_annual_pct=ratios["annualized_volatility_pct"] or 0.0,
        portfolio_sharpe=ratios["sharpe_ratio"],
        portfolio_sortino=ratios["sortino_ratio"],
        portfolio_var_95_inr=var_metrics.horizon_var_95_inr,
        portfolio_cvar_95_inr=var_metrics.horizon_cvar_95_inr,
        portfolio_max_drawdown_pct=drawdown.max_drawdown_pct,
        correlation=correlation,
        concentration=concentration,
        constraint_satisfied=satisfied,
        constraint_notes=notes,
    )
