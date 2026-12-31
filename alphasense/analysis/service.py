"""Unified Phase 3 Stock Analysis Service combining technical, fundamental, and regime engines."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from alphasense.analysis.fundamental import (
    FundamentalDataProvider,
    YahooFundamentalProvider,
)
from alphasense.analysis.market_regime import analyze_market_context
from alphasense.analysis.schemas import (
    MarketContextReport,
    MarketRegimeType,
    StockAnalysisReport,
    TrendDirection,
)
from alphasense.analysis.technical import analyze_technicals
from alphasense.configs.logging_config import get_logger
from alphasense.core.cache import CacheBackend
from alphasense.providers.base import (
    BenchmarkSnapshot,
    Exchange,
    HistoricalSeries,
    ProviderError,
)
from alphasense.providers.service import MarketDataService
from alphasense.providers.universe import (
    CURATED_INDIAN_UNIVERSE,
    canonicalize_symbol,
    get_stock_metadata,
)

logger = get_logger(__name__)

# Representative sector bellwethers (1-2 liquid stocks per sector) for quick sector breadth.
SECTOR_BELLWETHERS: dict[str, list[str]] = {
    "Banking & Financial Services": ["HDFCBANK", "ICICIBANK"],
    "Information Technology": ["TCS", "INFY"],
    "Energy & Power": ["RELIANCE", "TATAPOWER"],
    "FMCG & Consumer": ["HINDUNILVR", "ITC"],
    "Pharmaceuticals & Healthcare": ["SUNPHARMA"],
    "Automobile": ["MARUTI"],
    "Capital Goods & Infrastructure": ["LT"],
    "Metals & Mining": ["TATASTEEL"],
}


class StockAnalysisService:
    """Orchestrates multi-pillar quantitative stock and market-context analysis."""

    def __init__(
        self,
        market_service: MarketDataService,
        fundamental_provider: Optional[FundamentalDataProvider] = None,
        cache: Optional[CacheBackend] = None,
        risk_free_rate_annual: float = 0.0675,
    ) -> None:
        self.market_service = market_service
        self.fundamental_provider = fundamental_provider or YahooFundamentalProvider(
            cache=cache
        )
        self.risk_free_rate_annual = risk_free_rate_annual

    def _safe_fetch_nifty(self, period: str = "1y") -> Optional[HistoricalSeries]:
        try:
            return self.market_service.get_historical_ohlcv(
                symbol="NIFTY_50",
                exchange=Exchange.NSE,
                period=period,
                interval="1d",
            )
        except (ProviderError, ValueError) as exc:
            logger.warning("Nifty 50 fetch failed during analysis: %s", exc)
            return None

    def _safe_fetch_vix(self) -> Optional[BenchmarkSnapshot]:
        try:
            return self.market_service.provider.get_benchmark(
                benchmark_id="INDIA_VIX",
                period="1mo",
                interval="1d",
            )
        except (ProviderError, ValueError) as exc:
            logger.warning("India VIX fetch failed during analysis: %s", exc)
            return None

    def get_market_context(self, include_sectors: bool = True) -> MarketContextReport:
        """Compute current Indian market regime, India VIX zone, and sector performance."""
        nifty_series = self._safe_fetch_nifty(period="1y")
        vix_snapshot = self._safe_fetch_vix()

        sector_map: dict[str, list[HistoricalSeries]] = {}
        if include_sectors:
            for sector, tickers in SECTOR_BELLWETHERS.items():
                series_bucket, _ = self.market_service.fetch_universe_batch(
                    symbols=tickers,
                    exchange=Exchange.NSE,
                    period="6mo",
                    interval="1d",
                )
                if series_bucket:
                    sector_map[sector] = list(series_bucket.values())

        return analyze_market_context(
            nifty_series=nifty_series,
            vix_snapshot=vix_snapshot,
            sector_series_map=sector_map,
            risk_free_rate_annual=self.risk_free_rate_annual,
        )

    def analyze_stock(
        self,
        symbol: str,
        exchange: Exchange = Exchange.NSE,
        period: str = "1y",
        include_sectors_in_context: bool = False,
    ) -> StockAnalysisReport:
        """Perform combined Technical + Fundamental + Market-Context analysis for one stock."""
        canonical = canonicalize_symbol(symbol)
        meta = get_stock_metadata(canonical)
        stock_series = self.market_service.get_historical_ohlcv(
            symbol=canonical,
            exchange=exchange,
            period=period,
            interval="1d",
        )
        nifty_series = self._safe_fetch_nifty(period=period)
        vix_snapshot = self._safe_fetch_vix()

        sector_map: dict[str, list[HistoricalSeries]] = {}
        if include_sectors_in_context:
            for sec, tickers in SECTOR_BELLWETHERS.items():
                batch, _ = self.market_service.fetch_universe_batch(
                    symbols=tickers,
                    exchange=Exchange.NSE,
                    period="6mo",
                    interval="1d",
                )
                if batch:
                    sector_map[sec] = list(batch.values())

        technical = analyze_technicals(stock_series, benchmark_series=nifty_series)
        fundamental = self.fundamental_provider.get_fundamentals(
            symbol=canonical,
            exchange=exchange,
        )
        market_context = analyze_market_context(
            nifty_series=nifty_series,
            vix_snapshot=vix_snapshot,
            sector_series_map=sector_map,
            risk_free_rate_annual=self.risk_free_rate_annual,
        )

        # Regime score maps macro posture into a 0-100 scale.
        regime_score_map = {
            MarketRegimeType.BULL_LOW_VOL: 75.0,
            MarketRegimeType.BULL_NORMAL_VOL: 65.0,
            MarketRegimeType.SIDEWAYS_CAUTIOUS: 50.0,
            MarketRegimeType.BEAR_RISK_OFF: 32.0,
            MarketRegimeType.HIGH_VOL_STRESS: 25.0,
        }
        regime_score = regime_score_map[market_context.regime]

        # Do NOT rely on technicals alone: weight fundamentals strongly when available.
        if fundamental.fundamental_score is not None:
            composite = (
                0.45 * technical.technical_score
                + 0.40 * fundamental.fundamental_score
                + 0.15 * regime_score
            )
        else:
            # Penalize uncertainty slightly by blending neutral 50 when fundamentals are missing.
            composite = (
                0.50 * technical.technical_score
                + 0.30 * 50.0
                + 0.20 * regime_score
            )
        composite_score = round(max(0.0, min(100.0, composite)), 2)

        if composite_score >= 60.0:
            bias = TrendDirection.BULLISH
        elif composite_score <= 40.0:
            bias = TrendDirection.BEARISH
        else:
            bias = TrendDirection.NEUTRAL

        rationale: list[str] = []
        rationale.extend(technical.signals[:3])
        rationale.extend(fundamental.strengths[:3])
        rationale.append(f"Market Context: {market_context.regime_label}.")

        risks: list[str] = []
        risks.extend(fundamental.concerns[:3])
        if technical.atr_pct is not None:
            risks.append(
                f"Average daily volatility (ATR 14) is ₹{technical.atr_14:,.2f} (~{technical.atr_pct:.2f}% per session)."
            )
        if fundamental.fundamental_score is None:
            risks.append(
                "Fundamental ratios were unavailable from the active provider; score carries higher uncertainty."
            )
        risks.append(
            "Quantitative scores reflect historical/delayed data and do not guarantee future returns."
        )

        # Fallback company/sector lookup from curated universe if available.
        company_name = meta.company_name if meta else None
        sector_name = meta.sector if meta else None
        if sector_name is None:
            for item in CURATED_INDIAN_UNIVERSE:
                if item.symbol == canonical:
                    sector_name = item.sector
                    break

        return StockAnalysisReport(
            symbol=canonical,
            company_name=company_name,
            sector=sector_name,
            exchange=exchange,
            as_of_utc=datetime.now(timezone.utc),
            technical=technical,
            fundamental=fundamental,
            market_context=market_context,
            composite_score=composite_score,
            composite_bias=bias,
            rationale=rationale,
            risks_and_limitations=risks,
        )
