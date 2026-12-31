"""ATR-based stop-loss planning and strict max-loss-enforced position sizing."""

from __future__ import annotations

import math

from alphasense.core.schemas import (
    InvestmentConstraints,
    InvestmentHorizon,
    RiskPreference,
)
from alphasense.risk.schemas import PositionSizingRecommendation, StopLossPlan

_ATR_MULTIPLIERS: dict[RiskPreference, float] = {
    RiskPreference.CONSERVATIVE: 1.5,
    RiskPreference.MODERATE: 2.0,
    RiskPreference.AGGRESSIVE: 2.5,
}

_MAX_SINGLE_WEIGHT_BY_RISK: dict[RiskPreference, float] = {
    RiskPreference.CONSERVATIVE: 0.20,
    RiskPreference.MODERATE: 0.25,
    RiskPreference.AGGRESSIVE: 0.35,
}


def build_atr_stop_loss(
    entry_price: float,
    atr_14: float,
    risk_preference: RiskPreference,
    horizon: InvestmentHorizon,
) -> StopLossPlan:
    """Compute ATR-based stop-loss distance scaled by risk tolerance and horizon."""
    if entry_price <= 0.0:
        raise ValueError("entry_price must be positive.")
    if atr_14 <= 0.0:
        # Fallback to 2% minimum volatility floor if ATR is zero on illiquid flat bars.
        atr_14 = entry_price * 0.02

    base_mult = _ATR_MULTIPLIERS[risk_preference]
    # Tighter stops for intraday/1-week trades; slightly wider room for multi-month swings.
    if horizon == InvestmentHorizon.INTRADAY:
        mult = round(base_mult * 0.75, 2)
    elif horizon in (InvestmentHorizon.SIX_MONTHS, InvestmentHorizon.ONE_YEAR):
        mult = round(base_mult * 1.25, 2)
    else:
        mult = base_mult

    raw_risk = atr_14 * mult
    # Guard against stop-loss exceeding 35% of entry price on extreme volatility spikes.
    capped_risk = min(raw_risk, entry_price * 0.35)
    stop_price = max(0.05, round(entry_price - capped_risk, 2))
    actual_risk = round(entry_price - stop_price, 2)
    stop_pct = round((actual_risk / entry_price) * 100.0, 2)

    return StopLossPlan(
        entry_price=round(entry_price, 2),
        atr_14=round(atr_14, 2),
        atr_multiplier=mult,
        stop_loss_price=stop_price,
        risk_per_share_inr=actual_risk,
        stop_loss_pct=stop_pct,
    )


def calculate_risk_budgeted_position(
    symbol: str,
    entry_price: float,
    stop_loss: StopLossPlan,
    horizon_cvar_95_pct: float,
    constraints: InvestmentConstraints,
    risk_budget_fraction: float = 1.0,
) -> PositionSizingRecommendation:
    """Calculate whole-share position size that never violates `max_loss_inr`.

    Takes the strictest (minimum) share count across three independent caps:
    1. Stop-loss risk cap: shares * risk_per_share <= risk_budget_inr
    2. Tail-risk (CVaR 95%) cap: notional * (horizon_cvar_95_pct / 100) <= risk_budget_inr
    3. Capital & concentration cap: notional <= capital_inr * max_single_weight
    """
    if not (0.0 < risk_budget_fraction <= 1.0):
        raise ValueError("risk_budget_fraction must be in (0, 1].")

    risk_budget_inr = round(constraints.max_loss_inr * risk_budget_fraction, 2)
    max_single_weight = _MAX_SINGLE_WEIGHT_BY_RISK[constraints.risk_preference]
    capital_cap_inr = constraints.capital_inr * max_single_weight

    # 1. Stop-loss share cap
    shares_by_stop = math.floor(risk_budget_inr / stop_loss.risk_per_share_inr)

    # 2. Modeled CVaR tail-risk share cap
    if horizon_cvar_95_pct > 0.0:
        max_notional_cvar = risk_budget_inr / (horizon_cvar_95_pct / 100.0)
        shares_by_cvar = math.floor(max_notional_cvar / entry_price)
    else:
        shares_by_cvar = math.floor(capital_cap_inr / entry_price)

    # 3. Single-stock concentration & capital affordability cap
    shares_by_capital = math.floor(capital_cap_inr / entry_price)

    candidates = {
        "ATR Stop-Loss Risk Budget": shares_by_stop,
        "Horizon CVaR(95%) Tail-Risk Budget": shares_by_cvar,
        f"Max Single-Stock Concentration ({int(max_single_weight * 100)}%)": shares_by_capital,
    }
    binding_label = min(candidates, key=lambda k: candidates[k])
    recommended_shares = max(0, int(candidates[binding_label]))

    allocated_inr = round(recommended_shares * entry_price, 2)
    alloc_pct = round((allocated_inr / constraints.capital_inr) * 100.0, 2)
    stop_risk_inr = round(recommended_shares * stop_loss.risk_per_share_inr, 2)
    cvar_risk_inr = round(allocated_inr * (horizon_cvar_95_pct / 100.0), 2)

    within_limit = (stop_risk_inr <= risk_budget_inr + 1e-6) and (
        cvar_risk_inr <= risk_budget_inr + 1e-6
    )

    if recommended_shares == 0:
        explanation = (
            f"0 shares recommended for {symbol}: 1 share at ₹{entry_price:,.2f} "
            f"(stop-loss risk ₹{stop_loss.risk_per_share_inr:,.2f}, modeled 95% CVaR "
            f"{horizon_cvar_95_pct:.2f}%) exceeds your ₹{risk_budget_inr:,.2f} risk budget "
            f"or concentration cap. Keep capital in cash or increase risk budget."
        )
    else:
        explanation = (
            f"Buy up to {recommended_shares} shares of {symbol} (~₹{allocated_inr:,.2f}, "
            f"{alloc_pct:.2f}% of capital). Binding cap: {binding_label}. "
            f"Planned stop-loss risk is ₹{stop_risk_inr:,.2f} and modeled 95% horizon CVaR is "
            f"₹{cvar_risk_inr:,.2f}, both within your ₹{risk_budget_inr:,.2f} limit."
        )

    return PositionSizingRecommendation(
        symbol=symbol,
        recommended_shares=recommended_shares,
        allocated_capital_inr=allocated_inr,
        allocation_pct_of_capital=alloc_pct,
        max_stop_loss_risk_inr=stop_risk_inr,
        modeled_cvar_95_inr=cvar_risk_inr,
        user_risk_budget_inr=risk_budget_inr,
        binding_constraint=binding_label,
        within_user_risk_limit=within_limit,
        explanation=explanation,
    )
