"""Portfolio Recommendation Service coordinating Analysis, Risk, and Optimisation."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Optional

import pandas as pd

from alphasense.analysis.service import StockAnalysisService
from alphasense.configs.logging_config import get_logger
from alphasense.core.schemas import (
    InvestmentConstraints,
    MarketPreference,
    RiskPreference,
)
from alphasense.portfolio.allocation import (
    CandidateAssetData,
    allocate_risk_first_portfolio,
)
from alphasense.portfolio.optimizer import optimize_weights, resolve_strategy
from alphasense.portfolio.schemas import (
    OptimizationStrategy,
    PortfolioRecommendationResponse,
)
from alphasense.providers.base import Exchange, HistoricalSeries, ProviderError
from alphasense.providers.universe import (
    canonicalize_symbol,
    filter_universe,
    get_stock_metadata,
)
from alphasense.risk.drawdown import compute_drawdown_metrics
from alphasense.risk.portfolio_risk import evaluate_portfolio_risk
from alphasense.risk.var_cvar import compute_var_metrics

logger = get_logger(__name__)

# Conservative annual expected return bounds so historical outliers never dominate optimisation.
_MIN_EXPECTED_ANNUAL_RETURN = -0.15
_MAX_EXPECTED_ANNUAL_RETURN = 0.28


def _estimate_conservative_expected_return(
    returns: pd.Series,
    composite_score: float,
    risk_free_rate_annual: float,
) -> float:
    """Blend shrinkage historical mean return with multi-pillar composite tilt."""
    hist_ann = float(returns.mean()) * 252.0
    # Shrink historical mean 60% toward risk-free + modest equity premium (risk-first discipline).
    shrunk_hist = 0.40 * hist_ann + 0.60 * (risk_free_rate_annual + 0.04)
    score_tilt = ((composite_score - 50.0) / 50.0) * 0.06  # +/- 6% annual tilt
    blended = shrunk_hist + score_tilt
    return max(_MIN_EXPECTED_ANNUAL_RETURN, min(_MAX_EXPECTED_ANNUAL_RETURN, blended))


class PortfolioRecommendationService:
    """End-to-end risk-first portfolio recommendation engine (Phase 5)."""

    def __init__(
        self,
        analysis_service: StockAnalysisService,
        risk_free_rate_annual: float = 0.0675,
        min_daily_liquidity_inr: float = 5_000_000.0,
    ) -> None:
        self.analysis_service = analysis_service
        self.market_service = analysis_service.market_service
        self.risk_free_rate_annual = risk_free_rate_annual
        self.min_daily_liquidity_inr = min_daily_liquidity_inr

    def _default_exchange(self, market_pref: MarketPreference) -> Exchange:
        return Exchange.BSE if market_pref == MarketPreference.BSE else Exchange.NSE

    def recommend_portfolio(
        self,
        constraints: InvestmentConstraints,
        strategy: OptimizationStrategy = OptimizationStrategy.AUTO,
        candidate_symbols: Optional[list[str]] = None,
        max_holdings: int = 6,
    ) -> PortfolioRecommendationResponse:
        """Generate a ranked, constraint-compliant NSE/BSE portfolio + cash buffer."""
        exchange = self._default_exchange(constraints.preferred_market)
        strategy_used = resolve_strategy(strategy, constraints.risk_preference)

        if candidate_symbols:
            target_symbols = [canonicalize_symbol(s) for s in candidate_symbols if s.strip()]
        else:
            universe = filter_universe(
                preferred_market=constraints.preferred_market,
                market_cap_preference=constraints.market_cap_preference,
                sector_preferences=constraints.sector_preferences,
            )
            target_symbols = [s.symbol for s in universe]

        if not target_symbols:
            return self._empty_cash_response(
                constraints=constraints,
                strategy_requested=strategy,
                strategy_used=strategy_used,
                exchange=exchange,
                reason="No stocks matched your selected exchange, market-cap, and sector filters.",
                skipped={},
            )

        candidates: dict[str, CandidateAssetData] = {}
        series_map: dict[str, HistoricalSeries] = {}
        return_cols: dict[str, pd.Series] = {}
        skipped: dict[str, str] = {}

        for sym in target_symbols:
            try:
                series = self.market_service.get_historical_ohlcv(
                    symbol=sym,
                    exchange=exchange,
                    period="1y",
                    interval="1d",
                )
                df = series.to_dataframe()
                if len(df) < 30:
                    skipped[sym] = "Insufficient price history (<30 sessions)."
                    continue

                latest_close = float(df["close"].iloc[-1])
                if latest_close > constraints.capital_inr:
                    skipped[sym] = (
                        f"Share price (₹{latest_close:,.2f}) exceeds total capital."
                    )
                    continue

                avg_vol_20 = float(df["volume"].tail(20).mean())
                daily_liq = round(avg_vol_20 * latest_close, 2)
                if daily_liq > 0.0 and daily_liq < self.min_daily_liquidity_inr:
                    skipped[sym] = (
                        f"Average daily turnover (₹{daily_liq:,.0f}) below liquidity floor."
                    )
                    continue

                analysis = self.analysis_service.analyze_stock(
                    symbol=sym,
                    exchange=exchange,
                    period="1y",
                    include_sectors_in_context=False,
                )

                # Conservative profile skips strongly bearish setups to protect capital.
                if (
                    constraints.risk_preference == RiskPreference.CONSERVATIVE
                    and analysis.composite_score < 42.0
                ):
                    skipped[sym] = (
                        f"Composite score ({analysis.composite_score:.1f}) below Conservative quality threshold."
                    )
                    continue

                adj_close = df["adj_close"].where(df["adj_close"].notna(), df["close"])
                ret_series = adj_close.pct_change().dropna()
                ann_vol = float(ret_series.std(ddof=1)) * math.sqrt(252.0)

                var_m = compute_var_metrics(
                    returns=ret_series,
                    evaluated_exposure_inr=100.0,
                    horizon_trading_days=constraints.horizon.trading_days,
                )
                cvar_pct = max(
                    var_m.horizon_hist_cvar_95_pct,
                    var_m.horizon_param_cvar_95_pct,
                )
                dd = compute_drawdown_metrics(adj_close)
                risk_score = round(
                    min(100.0, ann_vol * 100.0 * 1.1 + dd.max_drawdown_pct * 0.9), 2
                )

                meta = get_stock_metadata(sym)
                sector = analysis.sector or (meta.sector if meta else "Other")
                company = analysis.company_name or (meta.company_name if meta else None)
                atr_14 = analysis.technical.atr_14 or (latest_close * 0.02)

                exp_ret = _estimate_conservative_expected_return(
                    returns=ret_series,
                    composite_score=analysis.composite_score,
                    risk_free_rate_annual=self.risk_free_rate_annual,
                )

                candidates[sym] = CandidateAssetData(
                    symbol=sym,
                    company_name=company,
                    sector=sector,
                    latest_close=round(latest_close, 2),
                    atr_14=atr_14,
                    expected_annual_return=exp_ret,
                    annual_volatility=ann_vol,
                    horizon_cvar_95_pct=cvar_pct,
                    composite_score=analysis.composite_score,
                    risk_score=risk_score,
                    data_completeness_pct=analysis.fundamental.data_completeness_pct,
                    liquidity_inr_daily=daily_liq if daily_liq > 0 else None,
                    analysis=analysis,
                )
                series_map[sym] = series
                return_cols[sym] = ret_series

            except (ProviderError, ValueError) as exc:
                logger.warning("Skipping candidate %s during optimization: %s", sym, exc)
                skipped[sym] = str(exc)

        if not candidates:
            return self._empty_cash_response(
                constraints=constraints,
                strategy_requested=strategy,
                strategy_used=strategy_used,
                exchange=exchange,
                reason="No candidate stocks passed quality, liquidity, and affordability filters.",
                skipped=skipped,
            )

        # Keep top `max_holdings` candidates by composite score for clean, low-fee portfolios.
        top_symbols = sorted(
            candidates.keys(),
            key=lambda s: candidates[s].composite_score,
            reverse=True,
        )[:max_holdings]

        returns_df = pd.concat(
            {s: return_cols[s] for s in top_symbols},
            axis=1,
            join="inner",
        ).dropna()
        if len(returns_df) < 15:
            return self._empty_cash_response(
                constraints=constraints,
                strategy_requested=strategy,
                strategy_used=strategy_used,
                exchange=exchange,
                reason="Insufficient overlapping trading sessions across candidate stocks.",
                skipped=skipped,
            )

        exp_returns_s = pd.Series(
            {s: candidates[s].expected_annual_return for s in top_symbols}
        )
        sector_map = {s: candidates[s].sector for s in top_symbols}
        max_single_w = {
            RiskPreference.CONSERVATIVE: 0.20,
            RiskPreference.MODERATE: 0.25,
            RiskPreference.AGGRESSIVE: 0.35,
        }[constraints.risk_preference]

        rel_weights = optimize_weights(
            returns_df=returns_df,
            expected_annual_returns=exp_returns_s,
            strategy=strategy_used,
            risk_preference=constraints.risk_preference,
            max_single_weight=max_single_w,
            max_sector_weight=0.50,
            sector_map=sector_map,
        )

        opportunities, actual_weights, alloc_notes = allocate_risk_first_portfolio(
            candidates=candidates,
            relative_weights=rel_weights,
            returns_df=returns_df,
            constraints=constraints,
        )

        if not opportunities:
            return self._empty_cash_response(
                constraints=constraints,
                strategy_requested=strategy,
                strategy_used=strategy_used,
                exchange=exchange,
                reason=(
                    "No equity allocation satisfied your strict maximum acceptable loss "
                    f"(₹{constraints.max_loss_inr:,.2f}) in whole shares. Keeping 100% in Cash."
                ),
                skipped=skipped,
            )

        invested_inr = round(sum(o.estimated_investment_inr for o in opportunities), 2)
        cash_inr = round(max(0.0, constraints.capital_inr - invested_inr), 2)
        invested_pct = round((invested_inr / constraints.capital_inr) * 100.0, 2)
        cash_pct = round(100.0 - invested_pct, 2)

        total_sl_risk = round(sum(o.max_stop_loss_risk_inr for o in opportunities), 2)
        port_exp_pnl = round(sum(o.expected_pnl_mid_inr for o in opportunities), 2)
        port_exp_ret_pct = round((port_exp_pnl / constraints.capital_inr) * 100.0, 2)

        portfolio_risk = evaluate_portfolio_risk(
            series_map={s: series_map[s] for s in actual_weights},
            weights=actual_weights,
            constraints=constraints,
            risk_free_rate_annual=self.risk_free_rate_annual,
            sector_map=sector_map,
        )

        notes = list(alloc_notes)
        notes.extend(portfolio_risk.constraint_notes)
        if cash_pct >= 5.0:
            notes.append(
                f"Cash buffer of ₹{cash_inr:,.2f} ({cash_pct:.1f}%) preserved to respect your "
                "risk budget and whole-share rounding."
            )

        return PortfolioRecommendationResponse(
            as_of_utc=datetime.now(timezone.utc),
            strategy_requested=strategy,
            strategy_used=strategy_used,
            exchange=exchange,
            constraints=constraints,
            opportunity_found=True,
            total_capital_inr=constraints.capital_inr,
            invested_equity_inr=invested_inr,
            cash_allocation_inr=cash_inr,
            invested_equity_pct=invested_pct,
            cash_allocation_pct=cash_pct,
            portfolio_expected_return_pct=port_exp_ret_pct,
            portfolio_expected_pnl_inr=port_exp_pnl,
            portfolio_downside_cvar_95_inr=portfolio_risk.portfolio_cvar_95_inr,
            portfolio_total_stop_loss_risk_inr=total_sl_risk,
            opportunities=opportunities,
            skipped_candidates=skipped,
            portfolio_risk=portfolio_risk,
            summary_notes=notes,
        )

    @staticmethod
    def _empty_cash_response(
        constraints: InvestmentConstraints,
        strategy_requested: OptimizationStrategy,
        strategy_used: OptimizationStrategy,
        exchange: Exchange,
        reason: str,
        skipped: dict[str, str],
    ) -> PortfolioRecommendationResponse:
        return PortfolioRecommendationResponse(
            as_of_utc=datetime.now(timezone.utc),
            strategy_requested=strategy_requested,
            strategy_used=strategy_used,
            exchange=exchange,
            constraints=constraints,
            opportunity_found=False,
            no_opportunity_reason=reason,
            total_capital_inr=constraints.capital_inr,
            invested_equity_inr=0.0,
            cash_allocation_inr=constraints.capital_inr,
            invested_equity_pct=0.0,
            cash_allocation_pct=100.0,
            portfolio_expected_return_pct=0.0,
            portfolio_expected_pnl_inr=0.0,
            portfolio_downside_cvar_95_inr=0.0,
            portfolio_total_stop_loss_risk_inr=0.0,
            opportunities=[],
            skipped_candidates=skipped,
            portfolio_risk=None,
            summary_notes=[reason, "100% Cash allocation protects your capital."],
        )
