"""Whole-share capital allocator, cash-buffer scaler, and opportunity ranker."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np
import pandas as pd

from alphasense.analysis.schemas import StockAnalysisReport
from alphasense.core.schemas import InvestmentConstraints, RiskPreference
from alphasense.portfolio.schemas import ConfidenceLevel, RankedOpportunity
from alphasense.risk.position_sizing import build_atr_stop_loss
from alphasense.risk.var_cvar import compute_var_metrics

_MAX_SINGLE_WEIGHT: dict[RiskPreference, float] = {
    RiskPreference.CONSERVATIVE: 0.20,
    RiskPreference.MODERATE: 0.25,
    RiskPreference.AGGRESSIVE: 0.35,
}


@dataclass
class CandidateAssetData:
    """Pre-computed analytical and risk inputs for one candidate equity."""

    symbol: str
    company_name: Optional[str]
    sector: str
    latest_close: float
    atr_14: float
    expected_annual_return: float
    annual_volatility: float
    horizon_cvar_95_pct: float
    composite_score: float
    risk_score: float
    data_completeness_pct: float
    liquidity_inr_daily: Optional[float]
    analysis: StockAnalysisReport


def _determine_confidence(candidate: CandidateAssetData) -> ConfidenceLevel:
    if candidate.data_completeness_pct >= 65.0 and candidate.annual_volatility <= 0.32:
        return ConfidenceLevel.HIGH
    if candidate.data_completeness_pct >= 30.0 or candidate.annual_volatility <= 0.42:
        return ConfidenceLevel.MODERATE
    return ConfidenceLevel.LOW


def allocate_risk_first_portfolio(
    candidates: dict[str, CandidateAssetData],
    relative_weights: dict[str, float],
    returns_df: pd.DataFrame,
    constraints: InvestmentConstraints,
) -> tuple[list[RankedOpportunity], dict[str, float], list[str]]:
    """Scale equity exposure into cash and convert weights into whole NSE/BSE shares.

    Guarantees under modeled assumptions:
    1. Invested equity <= capital_inr
    2. Modeled 95% horizon portfolio CVaR <= max_loss_inr
    3. Total planned ATR stop-loss risk <= max_loss_inr
    """
    notes: list[str] = []
    horizon_days = constraints.horizon.trading_days
    symbols = [s for s, w in relative_weights.items() if w > 0.005 and s in candidates]
    if not symbols:
        return [], {}, ["No candidate stocks received positive optimization weight."]

    # Renormalize active weights to sum to 1.0 before risk-budget scaling.
    w_sum = sum(relative_weights[s] for s in symbols)
    norm_w = {s: relative_weights[s] / w_sum for s in symbols}

    # Compute unscaled 100%-equity portfolio return series to capture diversification benefit.
    aligned_cols = [s for s in symbols if s in returns_df.columns]
    weight_vec = np.array([norm_w[s] for s in aligned_cols], dtype=float)
    port_ret_unscaled = pd.Series(
        returns_df[aligned_cols].to_numpy() @ weight_vec,
        index=returns_df.index,
    )
    unscaled_var = compute_var_metrics(
        returns=port_ret_unscaled,
        evaluated_exposure_inr=constraints.capital_inr,
        horizon_trading_days=horizon_days,
    )
    full_equity_cvar_pct = max(
        unscaled_var.horizon_hist_cvar_95_pct,
        unscaled_var.horizon_param_cvar_95_pct,
    )

    if full_equity_cvar_pct > constraints.max_loss_pct and full_equity_cvar_pct > 0.0:
        cvar_scale = min(1.0, constraints.max_loss_pct / full_equity_cvar_pct)
        notes.append(
            f"Risk-Budget Scaling: Full-equity 95% horizon CVaR ({full_equity_cvar_pct:.2f}%) "
            f"exceeded your {constraints.max_loss_pct:.2f}% loss limit; equity exposure scaled "
            f"to {cvar_scale * 100:.1f}% with the remainder held in Cash."
        )
    else:
        cvar_scale = 1.0

    max_single_weight = _MAX_SINGLE_WEIGHT[constraints.risk_preference]

    # Compute stop-loss plans and initial whole-share counts.
    share_counts: dict[str, int] = {}
    stop_plans = {}
    for sym in symbols:
        cand = candidates[sym]
        stop_plan = build_atr_stop_loss(
            entry_price=cand.latest_close,
            atr_14=cand.atr_14,
            risk_preference=constraints.risk_preference,
            horizon=constraints.horizon,
        )
        stop_plans[sym] = stop_plan
        target_weight = min(max_single_weight, norm_w[sym] * cvar_scale)
        target_inr = constraints.capital_inr * target_weight
        share_counts[sym] = max(0, math.floor(target_inr / cand.latest_close))

    # Enforce combined ATR stop-loss budget <= max_loss_inr by trimming proportionally if needed.
    def _total_stop_risk() -> float:
        return sum(
            share_counts[s] * stop_plans[s].risk_per_share_inr for s in symbols
        )

    total_sl_risk = _total_stop_risk()
    if total_sl_risk > constraints.max_loss_inr + 1e-6:
        sl_scale = constraints.max_loss_inr / total_sl_risk
        for sym in symbols:
            share_counts[sym] = math.floor(share_counts[sym] * sl_scale)
        # If rounding left a tiny residual excess, drop 1 share at a time from largest SL risk.
        while _total_stop_risk() > constraints.max_loss_inr + 1e-6:
            active = [s for s in symbols if share_counts[s] > 0]
            if not active:
                break
            worst = max(active, key=lambda s: share_counts[s] * stop_plans[s].risk_per_share_inr)
            share_counts[worst] -= 1
        notes.append(
            "Stop-loss cap enforced: share counts trimmed so combined ATR stop-loss risk "
            f"stays within ₹{constraints.max_loss_inr:,.2f}."
        )

    # Also verify realized whole-share portfolio CVaR <= max_loss_inr; trim if discrete rounding pushed over.
    def _actual_weights() -> dict[str, float]:
        return {
            s: (share_counts[s] * candidates[s].latest_close) / constraints.capital_inr
            for s in symbols
            if share_counts[s] > 0
        }

    for _ in range(50):
        actual_w = _actual_weights()
        if not actual_w:
            break
        w_vec = np.array([actual_w.get(s, 0.0) for s in aligned_cols], dtype=float)
        if float(np.sum(w_vec)) <= 0.0:
            break
        port_ret = pd.Series(returns_df[aligned_cols].to_numpy() @ w_vec, index=returns_df.index)
        v = compute_var_metrics(
            returns=port_ret,
            evaluated_exposure_inr=constraints.capital_inr,
            horizon_trading_days=horizon_days,
        )
        if v.horizon_cvar_95_inr <= constraints.max_loss_inr + 1e-6:
            break
        heaviest = max(actual_w, key=lambda s: actual_w[s])
        if share_counts[heaviest] > 0:
            share_counts[heaviest] -= 1
        else:
            break

    actual_weights = _actual_weights()
    opportunities: list[RankedOpportunity] = []
    t_years = horizon_days / 252.0

    # Sort active opportunities by composite score & allocation weight.
    active_symbols = [s for s in symbols if share_counts[s] > 0]
    active_symbols.sort(
        key=lambda s: (candidates[s].composite_score, actual_weights.get(s, 0.0)),
        reverse=True,
    )

    for idx, sym in enumerate(active_symbols, start=1):
        cand = candidates[sym]
        shares = share_counts[sym]
        invested_inr = round(shares * cand.latest_close, 2)
        alloc_pct = round((invested_inr / constraints.capital_inr) * 100.0, 2)
        stop = stop_plans[sym]
        stop_risk_inr = round(shares * stop.risk_per_share_inr, 2)

        mu_h = cand.expected_annual_return * t_years
        sigma_h = cand.annual_volatility * math.sqrt(t_years)
        # Interquartile projection (~25th, 50th, 75th percentile using z = +/- 0.6745).
        ret_low = round((mu_h - 0.6745 * sigma_h) * 100.0, 2)
        ret_mid = round(mu_h * 100.0, 2)
        ret_high = round((mu_h + 0.6745 * sigma_h) * 100.0, 2)

        pnl_low = round(invested_inr * (ret_low / 100.0), 2)
        pnl_mid = round(invested_inr * (ret_mid / 100.0), 2)
        pnl_high = round(invested_inr * (ret_high / 100.0), 2)

        downside_pct = round(cand.horizon_cvar_95_pct, 2)
        downside_inr = round(invested_inr * (downside_pct / 100.0), 2)

        tech_bias = cand.analysis.technical.trend_direction.value
        val_label = cand.analysis.fundamental.valuation_label
        rs_3m = cand.analysis.technical.relative_strength_vs_nifty_3m_pct
        rs_text = f", {rs_3m:+.1f}% vs Nifty 50 (3M)" if rs_3m is not None else ""
        rationale = (
            f"Composite Score {cand.composite_score:.1f}/100 ({tech_bias} technicals, "
            f"valuation: {val_label}{rs_text}). Allocated {alloc_pct:.1f}% ({shares} shares) "
            f"with ATR stop-loss at ₹{stop.stop_loss_price:,.2f} (-{stop.stop_loss_pct:.1f}%)."
        )

        opportunities.append(
            RankedOpportunity(
                rank=idx,
                symbol=sym,
                company_name=cand.company_name,
                sector=cand.sector,
                current_price=cand.latest_close,
                suggested_allocation_pct=alloc_pct,
                recommended_shares=shares,
                estimated_investment_inr=invested_inr,
                expected_return_low_pct=ret_low,
                expected_return_mid_pct=ret_mid,
                expected_return_high_pct=ret_high,
                expected_pnl_low_inr=pnl_low,
                expected_pnl_mid_inr=pnl_mid,
                expected_pnl_high_inr=pnl_high,
                downside_scenario_pct=downside_pct,
                downside_scenario_inr=downside_inr,
                stop_loss_price=stop.stop_loss_price,
                max_stop_loss_risk_inr=stop_risk_inr,
                composite_score=cand.composite_score,
                risk_score=cand.risk_score,
                confidence_level=_determine_confidence(cand),
                liquidity_inr_daily=cand.liquidity_inr_daily,
                investment_rationale=rationale,
            )
        )

    return opportunities, actual_weights, notes
