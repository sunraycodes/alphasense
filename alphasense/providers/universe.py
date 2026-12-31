"""Curated Indian equity universe, NSE/BSE ticker normalization, and benchmark registry."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel

from alphasense.core.schemas import MarketCapPreference, MarketPreference
from alphasense.providers.base import Exchange, SymbolNotFoundError


class StockMetadata(BaseModel):
    """Metadata describing an Indian listed equity in the AlphaSense research universe."""

    symbol: str
    company_name: str
    sector: str
    cap_tier: MarketCapPreference
    nse_listed: bool = True
    bse_listed: bool = True
    bse_code: Optional[str] = None
    isin: Optional[str] = None


class BenchmarkDefinition(BaseModel):
    """Registry entry for Indian market indices and volatility gauges."""

    benchmark_id: str
    name: str
    yahoo_symbol: str
    exchange: Exchange = Exchange.INDEX
    description: str


INDIAN_BENCHMARKS: dict[str, BenchmarkDefinition] = {
    "NIFTY_50": BenchmarkDefinition(
        benchmark_id="NIFTY_50",
        name="Nifty 50",
        yahoo_symbol="^NSEI",
        exchange=Exchange.NSE,
        description="Flagship NSE large-cap benchmark tracking 50 leading Indian companies.",
    ),
    "NIFTY_500": BenchmarkDefinition(
        benchmark_id="NIFTY_500",
        name="Nifty 500",
        yahoo_symbol="^CRSLDX",
        exchange=Exchange.NSE,
        description="Broad-market NSE index representing top 500 listed companies.",
    ),
    "SENSEX": BenchmarkDefinition(
        benchmark_id="SENSEX",
        name="BSE Sensex",
        yahoo_symbol="^BSESN",
        exchange=Exchange.BSE,
        description="Benchmark 30-stock index of the Bombay Stock Exchange.",
    ),
    "BANK_NIFTY": BenchmarkDefinition(
        benchmark_id="BANK_NIFTY",
        name="Nifty Bank",
        yahoo_symbol="^NSEBANK",
        exchange=Exchange.NSE,
        description="Index tracking the most liquid and large Indian banking stocks.",
    ),
    "INDIA_VIX": BenchmarkDefinition(
        benchmark_id="INDIA_VIX",
        name="India VIX",
        yahoo_symbol="^INDIAVIX",
        exchange=Exchange.INDEX,
        description="30-day implied market volatility gauge derived from Nifty 50 options.",
    ),
}


CURATED_INDIAN_UNIVERSE: list[StockMetadata] = [
    # --- Large Cap ---
    StockMetadata(
        symbol="RELIANCE",
        company_name="Reliance Industries Ltd",
        sector="Energy & Power",
        cap_tier=MarketCapPreference.LARGE_CAP,
        bse_code="500325",
        isin="INE002A01018",
    ),
    StockMetadata(
        symbol="TCS",
        company_name="Tata Consultancy Services Ltd",
        sector="Information Technology",
        cap_tier=MarketCapPreference.LARGE_CAP,
        bse_code="532540",
        isin="INE467B01029",
    ),
    StockMetadata(
        symbol="HDFCBANK",
        company_name="HDFC Bank Ltd",
        sector="Banking & Financial Services",
        cap_tier=MarketCapPreference.LARGE_CAP,
        bse_code="500180",
        isin="INE040A01034",
    ),
    StockMetadata(
        symbol="ICICIBANK",
        company_name="ICICI Bank Ltd",
        sector="Banking & Financial Services",
        cap_tier=MarketCapPreference.LARGE_CAP,
        bse_code="532174",
        isin="INE090A01021",
    ),
    StockMetadata(
        symbol="INFY",
        company_name="Infosys Ltd",
        sector="Information Technology",
        cap_tier=MarketCapPreference.LARGE_CAP,
        bse_code="500209",
        isin="INE009A01021",
    ),
    StockMetadata(
        symbol="SBIN",
        company_name="State Bank of India",
        sector="Banking & Financial Services",
        cap_tier=MarketCapPreference.LARGE_CAP,
        bse_code="500112",
        isin="INE062A01020",
    ),
    StockMetadata(
        symbol="HINDUNILVR",
        company_name="Hindustan Unilever Ltd",
        sector="FMCG & Consumer",
        cap_tier=MarketCapPreference.LARGE_CAP,
        bse_code="500696",
        isin="INE030A01027",
    ),
    StockMetadata(
        symbol="ITC",
        company_name="ITC Ltd",
        sector="FMCG & Consumer",
        cap_tier=MarketCapPreference.LARGE_CAP,
        bse_code="500875",
        isin="INE154A01025",
    ),
    StockMetadata(
        symbol="LT",
        company_name="Larsen & Toubro Ltd",
        sector="Capital Goods & Infrastructure",
        cap_tier=MarketCapPreference.LARGE_CAP,
        bse_code="500510",
        isin="INE018A01030",
    ),
    StockMetadata(
        symbol="SUNPHARMA",
        company_name="Sun Pharmaceutical Industries Ltd",
        sector="Pharmaceuticals & Healthcare",
        cap_tier=MarketCapPreference.LARGE_CAP,
        bse_code="524715",
        isin="INE044A01036",
    ),
    StockMetadata(
        symbol="MARUTI",
        company_name="Maruti Suzuki India Ltd",
        sector="Automobile",
        cap_tier=MarketCapPreference.LARGE_CAP,
        bse_code="532500",
        isin="INE585B01010",
    ),
    StockMetadata(
        symbol="TATASTEEL",
        company_name="Tata Steel Ltd",
        sector="Metals & Mining",
        cap_tier=MarketCapPreference.LARGE_CAP,
        bse_code="500470",
        isin="INE081A01020",
    ),
    # --- Mid Cap ---
    StockMetadata(
        symbol="PERSISTENT",
        company_name="Persistent Systems Ltd",
        sector="Information Technology",
        cap_tier=MarketCapPreference.MID_CAP,
        bse_code="533179",
        isin="INE262H01021",
    ),
    StockMetadata(
        symbol="COFORGE",
        company_name="Coforge Ltd",
        sector="Information Technology",
        cap_tier=MarketCapPreference.MID_CAP,
        bse_code="532541",
        isin="INE591G01017",
    ),
    StockMetadata(
        symbol="POLYCAB",
        company_name="Polycab India Ltd",
        sector="Capital Goods & Infrastructure",
        cap_tier=MarketCapPreference.MID_CAP,
        bse_code="542652",
        isin="INE455K01017",
    ),
    StockMetadata(
        symbol="DIXON",
        company_name="Dixon Technologies (India) Ltd",
        sector="FMCG & Consumer",
        cap_tier=MarketCapPreference.MID_CAP,
        bse_code="540699",
        isin="INE935N01020",
    ),
    StockMetadata(
        symbol="AUROPHARMA",
        company_name="Aurobindo Pharma Ltd",
        sector="Pharmaceuticals & Healthcare",
        cap_tier=MarketCapPreference.MID_CAP,
        bse_code="524804",
        isin="INE406A01037",
    ),
    StockMetadata(
        symbol="FEDERALBNK",
        company_name="The Federal Bank Ltd",
        sector="Banking & Financial Services",
        cap_tier=MarketCapPreference.MID_CAP,
        bse_code="500469",
        isin="INE171A01029",
    ),
    # --- Small Cap ---
    StockMetadata(
        symbol="KPITTECH",
        company_name="KPIT Technologies Ltd",
        sector="Automobile",
        cap_tier=MarketCapPreference.SMALL_CAP,
        bse_code="542651",
        isin="INE04I401011",
    ),
    StockMetadata(
        symbol="CDSL",
        company_name="Central Depository Services (India) Ltd",
        sector="Banking & Financial Services",
        cap_tier=MarketCapPreference.SMALL_CAP,
        bse_listed=False,
        isin="INE736A01011",
    ),
    StockMetadata(
        symbol="TATAPOWER",
        company_name="Tata Power Company Ltd",
        sector="Energy & Power",
        cap_tier=MarketCapPreference.MID_CAP,
        bse_code="500400",
        isin="INE245A01021",
    ),
    StockMetadata(
        symbol="NATIONALUM",
        company_name="National Aluminium Company Ltd",
        sector="Metals & Mining",
        cap_tier=MarketCapPreference.SMALL_CAP,
        bse_code="532234",
        isin="INE139A01034",
    ),
    StockMetadata(
        symbol="LALPATHLAB",
        company_name="Dr. Lal PathLabs Ltd",
        sector="Pharmaceuticals & Healthcare",
        cap_tier=MarketCapPreference.SMALL_CAP,
        bse_code="539524",
        isin="INE600L01024",
    ),
    StockMetadata(
        symbol="JYOTHYLAB",
        company_name="Jyothy Labs Ltd",
        sector="FMCG & Consumer",
        cap_tier=MarketCapPreference.SMALL_CAP,
        bse_code="532926",
        isin="INE668F01031",
    ),
]

_UNIVERSE_BY_SYMBOL: dict[str, StockMetadata] = {
    item.symbol: item for item in CURATED_INDIAN_UNIVERSE
}


def canonicalize_symbol(symbol: str) -> str:
    """Strip whitespace and exchange suffixes (.NS / .BO) and uppercase a ticker."""
    cleaned = symbol.strip().upper()
    if not cleaned:
        raise SymbolNotFoundError("Ticker symbol cannot be empty.")
    for suffix in (".NS", ".BO"):
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)]
            break
    return cleaned


def resolve_yahoo_symbol(symbol: str, exchange: Exchange = Exchange.NSE) -> str:
    """Convert an Indian equity or benchmark identifier to a Yahoo Finance ticker."""
    raw = symbol.strip().upper()
    if not raw:
        raise SymbolNotFoundError("Ticker symbol cannot be empty.")

    if raw in INDIAN_BENCHMARKS:
        return INDIAN_BENCHMARKS[raw].yahoo_symbol
    if raw.startswith("^") or raw.endswith(".NS") or raw.endswith(".BO"):
        return raw

    base = canonicalize_symbol(raw)
    if exchange == Exchange.BSE:
        return f"{base}.BO"
    if exchange == Exchange.INDEX:
        raise SymbolNotFoundError(
            f"Unknown index identifier '{symbol}'. Supported benchmarks: {sorted(INDIAN_BENCHMARKS)}"
        )
    return f"{base}.NS"


def get_stock_metadata(symbol: str) -> Optional[StockMetadata]:
    """Return metadata for a curated Indian stock, or None if custom ticker."""
    base = canonicalize_symbol(symbol)
    return _UNIVERSE_BY_SYMBOL.get(base)


def get_benchmark_definition(benchmark_id: str) -> BenchmarkDefinition:
    """Look up a benchmark definition by ID (case-insensitive)."""
    key = benchmark_id.strip().upper()
    if key not in INDIAN_BENCHMARKS:
        raise SymbolNotFoundError(
            f"Unsupported benchmark '{benchmark_id}'. Available: {list(INDIAN_BENCHMARKS.keys())}"
        )
    return INDIAN_BENCHMARKS[key]


def filter_universe(
    preferred_market: MarketPreference = MarketPreference.NSE,
    market_cap_preference: MarketCapPreference = MarketCapPreference.NO_PREFERENCE,
    sector_preferences: Optional[list[str]] = None,
) -> list[StockMetadata]:
    """Filter the curated Indian equity universe according to investor constraints."""
    normalized_sectors = {s.strip().lower() for s in (sector_preferences or []) if s.strip()}
    results: list[StockMetadata] = []
    for stock in CURATED_INDIAN_UNIVERSE:
        if preferred_market == MarketPreference.NSE and not stock.nse_listed:
            continue
        if preferred_market == MarketPreference.BSE and not stock.bse_listed:
            continue
        if (
            market_cap_preference != MarketCapPreference.NO_PREFERENCE
            and stock.cap_tier != market_cap_preference
        ):
            continue
        if normalized_sectors and stock.sector.lower() not in normalized_sectors:
            continue
        results.append(stock)
    return results
