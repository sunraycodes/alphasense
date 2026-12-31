"""Fundamental financial analysis engine and modular fundamental data providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from datetime import datetime, timezone
import math
from typing import Any, Optional

from alphasense.analysis.schemas import FundamentalSnapshot
from alphasense.configs.logging_config import get_logger
from alphasense.core.cache import CacheBackend, InMemoryTTLCache, TokenBucketRateLimiter
from alphasense.providers.base import Exchange
from alphasense.providers.universe import canonicalize_symbol, resolve_yahoo_symbol

logger = get_logger(__name__)

_FUNDAMENTAL_FIELDS = (
    "pe_ratio",
    "pb_ratio",
    "roe_pct",
    "roce_pct",
    "debt_to_equity",
    "revenue_growth_pct",
    "profit_growth_pct",
    "operating_margin_pct",
    "free_cash_flow_inr",
    "dividend_yield_pct",
    "earnings_growth_pct",
)


def _finite_float(value: Any) -> Optional[float]:
    """Convert raw numeric input to finite float or None."""
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _to_pct(value: Any, scale_if_decimal: bool = True) -> Optional[float]:
    """Normalize ratio fields (e.g., 0.18 -> 18.0%) safely."""
    num = _finite_float(value)
    if num is None:
        return None
    if scale_if_decimal and abs(num) <= 2.5:
        return round(num * 100.0, 2)
    return round(num, 2)


def _extract_statement_value(frame: Any, candidate_rows: tuple[str, ...]) -> Optional[float]:
    """Extract the most recent finite value from a financial statement DataFrame."""
    if frame is None or getattr(frame, "empty", True):
        return None
    index_lookup = {str(idx).strip().lower(): idx for idx in frame.index}
    for name in candidate_rows:
        matched_key = index_lookup.get(name.lower())
        if matched_key is None:
            continue
        series = frame.loc[matched_key]
        if hasattr(series, "dropna"):
            valid = series.dropna()
            if not valid.empty:
                return _finite_float(valid.iloc[0])
    return None


def compute_roce_from_statements(income_stmt: Any, balance_sheet: Any) -> Optional[float]:
    """Compute Return on Capital Employed: EBIT / (Total Assets - Current Liabilities)."""
    ebit = _extract_statement_value(
        income_stmt,
        ("EBIT", "Operating Income", "Operating Profit"),
    )
    total_assets = _extract_statement_value(balance_sheet, ("Total Assets",))
    current_liabilities = _extract_statement_value(
        balance_sheet,
        ("Current Liabilities", "Total Current Liabilities"),
    )
    if ebit is None or total_assets is None or current_liabilities is None:
        return None
    capital_employed = total_assets - current_liabilities
    if capital_employed <= 0.0:
        return None
    return round((ebit / capital_employed) * 100.0, 2)


def evaluate_fundamentals(
    symbol: str,
    raw_metrics: dict[str, Optional[float]],
    provider: str = "manual",
    as_of_utc: Optional[datetime] = None,
) -> FundamentalSnapshot:
    """Score and interpret fundamental ratios without fabricating missing metrics."""
    canonical = canonicalize_symbol(symbol)
    pe_ratio = _finite_float(raw_metrics.get("pe_ratio"))
    forward_pe = _finite_float(raw_metrics.get("forward_pe"))
    pb_ratio = _finite_float(raw_metrics.get("pb_ratio"))
    roe_pct = _finite_float(raw_metrics.get("roe_pct"))
    roce_pct = _finite_float(raw_metrics.get("roce_pct"))
    debt_to_equity = _finite_float(raw_metrics.get("debt_to_equity"))
    revenue_growth_pct = _finite_float(raw_metrics.get("revenue_growth_pct"))
    profit_growth_pct = _finite_float(raw_metrics.get("profit_growth_pct"))
    earnings_growth_pct = _finite_float(raw_metrics.get("earnings_growth_pct"))
    if profit_growth_pct is None and earnings_growth_pct is not None:
        profit_growth_pct = earnings_growth_pct
    if earnings_growth_pct is None and profit_growth_pct is not None:
        earnings_growth_pct = profit_growth_pct

    operating_margin_pct = _finite_float(raw_metrics.get("operating_margin_pct"))
    free_cash_flow_inr = _finite_float(raw_metrics.get("free_cash_flow_inr"))
    dividend_yield_pct = _finite_float(raw_metrics.get("dividend_yield_pct"))
    market_cap_inr = _finite_float(raw_metrics.get("market_cap_inr"))

    fcf_yield_pct: Optional[float] = None
    if free_cash_flow_inr is not None and market_cap_inr and market_cap_inr > 0.0:
        fcf_yield_pct = round((free_cash_flow_inr / market_cap_inr) * 100.0, 2)

    normalized_values = {
        "pe_ratio": round(pe_ratio, 2) if pe_ratio is not None else None,
        "pb_ratio": round(pb_ratio, 2) if pb_ratio is not None else None,
        "roe_pct": round(roe_pct, 2) if roe_pct is not None else None,
        "roce_pct": round(roce_pct, 2) if roce_pct is not None else None,
        "debt_to_equity": round(debt_to_equity, 2) if debt_to_equity is not None else None,
        "revenue_growth_pct": round(revenue_growth_pct, 2) if revenue_growth_pct is not None else None,
        "profit_growth_pct": round(profit_growth_pct, 2) if profit_growth_pct is not None else None,
        "operating_margin_pct": round(operating_margin_pct, 2) if operating_margin_pct is not None else None,
        "free_cash_flow_inr": round(free_cash_flow_inr, 2) if free_cash_flow_inr is not None else None,
        "dividend_yield_pct": round(dividend_yield_pct, 2) if dividend_yield_pct is not None else None,
        "earnings_growth_pct": round(earnings_growth_pct, 2) if earnings_growth_pct is not None else None,
    }

    available_count = sum(1 for field in _FUNDAMENTAL_FIELDS if normalized_values[field] is not None)
    completeness_pct = round((available_count / len(_FUNDAMENTAL_FIELDS)) * 100.0, 1)

    strengths: list[str] = []
    concerns: list[str] = []
    notes: list[str] = []

    if available_count == 0:
        notes.append(
            "Fundamental statements/ratios were unavailable from the active provider; "
            "no numbers were fabricated."
        )
        return FundamentalSnapshot(
            symbol=canonical,
            provider=provider,
            as_of_utc=as_of_utc or datetime.now(timezone.utc),
            market_cap_inr=round(market_cap_inr, 2) if market_cap_inr is not None else None,
            forward_pe=round(forward_pe, 2) if forward_pe is not None else None,
            fcf_yield_pct=fcf_yield_pct,
            data_completeness_pct=0.0,
            fundamental_score=None,
            valuation_label="Unavailable",
            strengths=strengths,
            concerns=concerns,
            notes=notes,
            **normalized_values,
        )

    score = 50.0

    # Profitability (ROE & ROCE)
    if roe_pct is not None:
        if roe_pct >= 18.0:
            score += 10.0
            strengths.append(f"Strong Return on Equity (ROE {roe_pct:.1f}%).")
        elif roe_pct >= 12.0:
            score += 4.0
        elif roe_pct < 8.0:
            score -= 8.0
            concerns.append(f"Weak Return on Equity (ROE {roe_pct:.1f}% < 8%).")

    if roce_pct is not None:
        if roce_pct >= 18.0:
            score += 8.0
            strengths.append(f"Efficient capital allocation (ROCE {roce_pct:.1f}%).")
        elif roce_pct < 10.0:
            score -= 6.0
            concerns.append(f"Subdued capital efficiency (ROCE {roce_pct:.1f}%).")

    # Leverage (Debt-to-Equity; yfinance often reports D/E in %, e.g. 45.0 = 0.45x)
    de_ratio = debt_to_equity / 100.0 if (debt_to_equity is not None and debt_to_equity > 10.0) else debt_to_equity
    if de_ratio is not None:
        if de_ratio <= 0.5:
            score += 7.0
            strengths.append(f"Conservative balance-sheet leverage (D/E ~{de_ratio:.2f}x).")
        elif de_ratio > 1.5:
            score -= 9.0
            concerns.append(f"Elevated debt burden (D/E ~{de_ratio:.2f}x).")

    # Growth & Margins
    if revenue_growth_pct is not None:
        if revenue_growth_pct >= 12.0:
            score += 7.0
            strengths.append(f"Healthy revenue expansion (+{revenue_growth_pct:.1f}% YoY).")
        elif revenue_growth_pct < 0.0:
            score -= 7.0
            concerns.append(f"Revenue contraction ({revenue_growth_pct:.1f}% YoY).")

    if profit_growth_pct is not None:
        if profit_growth_pct >= 15.0:
            score += 7.0
            strengths.append(f"Strong earnings growth (+{profit_growth_pct:.1f}% YoY).")
        elif profit_growth_pct < 0.0:
            score -= 7.0
            concerns.append(f"Declining earnings ({profit_growth_pct:.1f}% YoY).")

    if operating_margin_pct is not None:
        if operating_margin_pct >= 18.0:
            score += 5.0
            strengths.append(f"High operating margin ({operating_margin_pct:.1f}%).")
        elif operating_margin_pct < 6.0:
            score -= 5.0
            concerns.append(f"Thin operating margin ({operating_margin_pct:.1f}%).")

    if free_cash_flow_inr is not None:
        if free_cash_flow_inr > 0.0:
            score += 5.0
            strengths.append("Generates positive Free Cash Flow.")
        else:
            score -= 6.0
            concerns.append("Negative Free Cash Flow (cash burn / heavy capex).")

    # Valuation discipline
    valuation_label = "Fair / Reasonable"
    if pe_ratio is not None:
        if pe_ratio <= 0.0:
            score -= 10.0
            valuation_label = "Loss-Making (Negative Earnings)"
            concerns.append("Trailing P/E is negative or unavailable due to losses.")
        elif pe_ratio <= 22.0:
            score += 6.0
            valuation_label = "Attractive Valuation"
            strengths.append(f"Reasonable earnings multiple (P/E {pe_ratio:.1f}x).")
        elif pe_ratio > 45.0:
            score -= 6.0
            valuation_label = "Expensive / Growth Priced"
            concerns.append(f"Rich valuation multiple (P/E {pe_ratio:.1f}x) leaves less margin of safety.")
    elif pb_ratio is not None:
        if pb_ratio <= 2.5:
            valuation_label = "Attractive Valuation"
        elif pb_ratio > 6.0:
            valuation_label = "Expensive / Growth Priced"

    if dividend_yield_pct is not None and dividend_yield_pct >= 2.0:
        score += 3.0
        strengths.append(f"Meaningful dividend cushion ({dividend_yield_pct:.2f}% yield).")

    if completeness_pct < 60.0:
        notes.append(
            f"Partial fundamental coverage ({completeness_pct:.0f}% of tracked ratios available); "
            "treat score with extra caution."
        )

    return FundamentalSnapshot(
        symbol=canonical,
        provider=provider,
        as_of_utc=as_of_utc or datetime.now(timezone.utc),
        market_cap_inr=round(market_cap_inr, 2) if market_cap_inr is not None else None,
        forward_pe=round(forward_pe, 2) if forward_pe is not None else None,
        fcf_yield_pct=fcf_yield_pct,
        data_completeness_pct=completeness_pct,
        fundamental_score=round(max(0.0, min(100.0, score)), 2),
        valuation_label=valuation_label,
        strengths=strengths,
        concerns=concerns,
        notes=notes,
        **normalized_values,
    )


class FundamentalDataProvider(ABC):
    """Abstract interface for fundamental financial ratio providers."""

    provider_name: str

    @abstractmethod
    def get_fundamentals(
        self,
        symbol: str,
        exchange: Exchange = Exchange.NSE,
    ) -> FundamentalSnapshot:
        """Return normalized fundamental snapshot for an Indian listed equity."""


def _default_ticker_factory(yahoo_symbol: str) -> Any:
    import yfinance as yf

    return yf.Ticker(yahoo_symbol)


class YahooFundamentalProvider(FundamentalDataProvider):
    """Extract fundamental ratios and financial statement metrics via Yahoo Finance."""

    provider_name = "yahoo_finance"

    def __init__(
        self,
        cache: Optional[CacheBackend] = None,
        rate_limiter: Optional[TokenBucketRateLimiter] = None,
        ticker_factory: Optional[Callable[[str], Any]] = None,
        ttl_seconds: int = 3600,
    ) -> None:
        self._cache = cache or InMemoryTTLCache(max_items=512)
        self._rate_limiter = rate_limiter or TokenBucketRateLimiter(
            rate_per_second=2.0,
            capacity=4,
        )
        self._ticker_factory = ticker_factory or _default_ticker_factory
        self._ttl = ttl_seconds

    def get_fundamentals(
        self,
        symbol: str,
        exchange: Exchange = Exchange.NSE,
    ) -> FundamentalSnapshot:
        yahoo_symbol = resolve_yahoo_symbol(symbol, exchange=exchange)
        canonical = canonicalize_symbol(symbol)
        cache_key = f"yf:fund:{yahoo_symbol}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return FundamentalSnapshot(**cached)

        if not self._rate_limiter.acquire(tokens=1.0, timeout_seconds=5.0):
            return evaluate_fundamentals(
                symbol=canonical,
                raw_metrics={},
                provider=self.provider_name,
            )

        info: dict[str, Any] = {}
        roce_pct: Optional[float] = None
        try:
            ticker = self._ticker_factory(yahoo_symbol)
            raw_info = getattr(ticker, "info", None)
            if isinstance(raw_info, dict):
                info = raw_info
            income_stmt = getattr(ticker, "income_stmt", None)
            balance_sheet = getattr(ticker, "balance_sheet", None)
            roce_pct = compute_roce_from_statements(income_stmt, balance_sheet)
        except Exception as exc:
            logger.warning("Yahoo fundamentals lookup failed for %s: %s", yahoo_symbol, exc)

        raw_metrics: dict[str, Optional[float]] = {
            "market_cap_inr": _finite_float(info.get("marketCap")),
            "pe_ratio": _finite_float(info.get("trailingPE")),
            "forward_pe": _finite_float(info.get("forwardPE")),
            "pb_ratio": _finite_float(info.get("priceToBook")),
            "roe_pct": _to_pct(info.get("returnOnEquity")),
            "roce_pct": roce_pct,
            "debt_to_equity": _finite_float(info.get("debtToEquity")),
            "revenue_growth_pct": _to_pct(info.get("revenueGrowth")),
            "profit_growth_pct": _to_pct(info.get("earningsGrowth")),
            "earnings_growth_pct": _to_pct(info.get("earningsQuarterlyGrowth") or info.get("earningsGrowth")),
            "operating_margin_pct": _to_pct(info.get("operatingMargins")),
            "free_cash_flow_inr": _finite_float(info.get("freeCashflow")),
            "dividend_yield_pct": _to_pct(info.get("dividendYield"), scale_if_decimal=True),
        }

        snapshot = evaluate_fundamentals(
            symbol=canonical,
            raw_metrics=raw_metrics,
            provider=self.provider_name,
        )
        self._cache.set(cache_key, snapshot.model_dump(mode="python"), ttl_seconds=self._ttl)
        return snapshot
