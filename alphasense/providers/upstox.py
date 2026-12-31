"""Phase 10 Upstox v2 API integration for OAuth2, live quotes, and user account sync."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Optional
from urllib.parse import urlencode

import httpx
from pydantic import BaseModel, Field

from alphasense.configs.logging_config import get_logger
from alphasense.configs.settings import AppSettings
from alphasense.core.cache import CacheBackend, InMemoryTTLCache, TokenBucketRateLimiter
from alphasense.providers.base import (
    BenchmarkSnapshot,
    DataFreshness,
    DataUnavailableError,
    Exchange,
    HistoricalSeries,
    MarketDataProvider,
    MarketQuote,
    OHLCVBar,
    RateLimitExceededError,
    SymbolNotFoundError,
)
from alphasense.providers.universe import (
    canonicalize_symbol,
    get_benchmark_definition,
    get_stock_metadata,
)

logger = get_logger(__name__)

_UPSTOX_INDEX_KEYS: dict[str, str] = {
    "NIFTY_50": "NSE_INDEX|Nifty 50",
    "NIFTY_500": "NSE_INDEX|Nifty 500",
    "BANK_NIFTY": "NSE_INDEX|Nifty Bank",
    "INDIA_VIX": "NSE_INDEX|India VIX",
    "SENSEX": "BSE_INDEX|SENSEX",
}

_PERIOD_TO_DAYS: dict[str, int] = {
    "5d": 7,
    "1mo": 31,
    "3mo": 93,
    "6mo": 186,
    "1y": 366,
    "2y": 732,
}

_INTERVAL_TO_UPSTOX: dict[str, str] = {
    "15m": "30minute",
    "1h": "30minute",
    "1d": "day",
    "1wk": "week",
    "1mo": "month",
}


class UpstoxFundsSummary(BaseModel):
    """Live Upstox equity margin & available funds summary."""

    available_margin_inr: float = 0.0
    used_margin_inr: float = 0.0
    payin_amount_inr: float = 0.0
    notional_cash_inr: float = 0.0
    as_of_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class UpstoxHolding(BaseModel):
    """Long-term equity holding synced from user's Upstox demat account."""

    trading_symbol: str
    isin: Optional[str] = None
    exchange: str
    quantity: int
    average_price: float
    last_price: float
    pnl_inr: float
    day_change_pct: Optional[float] = None


class UpstoxAccountSummary(BaseModel):
    """Combined Upstox connection status, funds, and demat holdings."""

    connected: bool
    environment_note: str
    funds: Optional[UpstoxFundsSummary] = None
    holdings: list[UpstoxHolding] = Field(default_factory=list)
    total_holdings_value_inr: float = 0.0
    total_unrealized_pnl_inr: float = 0.0


class UpstoxProvider(MarketDataProvider):
    """Upstox v2 REST provider for real-time quotes, historical candles, and brokerage sync."""

    provider_name = "upstox"
    default_freshness = DataFreshness.REAL_TIME
    _API_BASE = "https://api.upstox.com/v2"

    def __init__(
        self,
        api_key: str = "",
        api_secret: str = "",
        redirect_uri: str = "http://127.0.0.1:8000/api/v1/upstox/callback",
        access_token: str = "",
        cache: Optional[CacheBackend] = None,
        rate_limiter: Optional[TokenBucketRateLimiter] = None,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        self._api_key = api_key.strip()
        self._api_secret = api_secret.strip()
        self._redirect_uri = redirect_uri.strip()
        self._access_token = access_token.strip()
        self._cache = cache or InMemoryTTLCache(max_items=512)
        self._rate_limiter = rate_limiter or TokenBucketRateLimiter(
            rate_per_second=8.0,
            capacity=15,
        )
        self._http_client = http_client

    @property
    def is_authenticated(self) -> bool:
        return bool(self._access_token)

    def set_access_token(self, token: str) -> None:
        self._access_token = token.strip()

    def get_authorization_url(self, state: str = "alphasense") -> str:
        """Build the official Upstox OAuth2 login URL for user consent."""
        if not self._api_key:
            raise ValueError("ALPHASENSE_UPSTOX_API_KEY must be configured for OAuth2 login.")
        params = urlencode(
            {
                "response_type": "code",
                "client_id": self._api_key,
                "redirect_uri": self._redirect_uri,
                "state": state,
            }
        )
        return f"{self._API_BASE}/login/authorization/dialog?{params}"

    def exchange_code_for_token(self, code: str) -> dict[str, Any]:
        """Exchange OAuth2 authorization `code` for an active Upstox access token."""
        if not (self._api_key and self._api_secret):
            raise ValueError("Upstox API key and secret are required to exchange OAuth2 code.")
        url = f"{self._API_BASE}/login/authorization/token"
        data = {
            "code": code.strip(),
            "client_id": self._api_key,
            "client_secret": self._api_secret,
            "redirect_uri": self._redirect_uri,
            "grant_type": "authorization_code",
        }
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/x-www-form-urlencoded",
        }
        resp = self._post(url, data=data, headers=headers)
        token = str(resp.get("access_token") or "").strip()
        if not token:
            raise DataUnavailableError("Upstox token exchange succeeded without returning access_token.")
        self._access_token = token
        return {
            "authenticated": True,
            "user_id": resp.get("user_id"),
            "user_name": resp.get("user_name"),
            "exchanges": resp.get("exchanges", []),
        }

    def normalize_symbol(self, symbol: str, exchange: Exchange = Exchange.NSE) -> str:
        """Resolve canonical ticker or benchmark into Upstox `instrument_key`."""
        raw = symbol.strip().upper()
        if "|" in raw:
            return raw
        if raw in _UPSTOX_INDEX_KEYS:
            return _UPSTOX_INDEX_KEYS[raw]

        canonical = canonicalize_symbol(raw)
        meta = get_stock_metadata(canonical)
        if meta is None or not meta.isin:
            raise SymbolNotFoundError(
                f"No Upstox ISIN mapping found for '{canonical}'. Provide an explicit instrument_key."
            )
        prefix = "BSE_EQ" if exchange == Exchange.BSE else "NSE_EQ"
        return f"{prefix}|{meta.isin}"

    def _auth_headers(self) -> dict[str, str]:
        if not self.is_authenticated:
            raise DataUnavailableError(
                "Upstox access token is not configured. Connect your Upstox account via OAuth2 first."
            )
        return {
            "Accept": "application/json",
            "Authorization": f"Bearer {self._access_token}",
        }

    def _acquire_quota(self) -> None:
        if not self._rate_limiter.acquire(tokens=1.0, timeout_seconds=3.0):
            raise RateLimitExceededError("Upstox API rate limit temporarily exhausted.")

    def _get(self, url: str, params: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        self._acquire_quota()
        headers = self._auth_headers()
        try:
            if self._http_client is not None:
                resp = self._http_client.get(url, params=params, headers=headers, timeout=8.0)
            else:
                with httpx.Client(timeout=8.0) as client:
                    resp = client.get(url, params=params, headers=headers)
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPStatusError as exc:
            raise DataUnavailableError(
                f"Upstox API error ({exc.response.status_code}): {exc.response.text[:200]}"
            ) from exc
        except Exception as exc:
            raise DataUnavailableError(f"Upstox request failed: {exc}") from exc

    def _post(self, url: str, data: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        self._acquire_quota()
        try:
            if self._http_client is not None:
                resp = self._http_client.post(url, data=data, headers=headers, timeout=8.0)
            else:
                with httpx.Client(timeout=8.0) as client:
                    resp = client.post(url, data=data, headers=headers)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            raise DataUnavailableError(f"Upstox POST request failed: {exc}") from exc

    def get_quote(
        self,
        symbol: str,
        exchange: Exchange = Exchange.NSE,
    ) -> MarketQuote:
        """Fetch live real-time market quote from Upstox v2."""
        instrument_key = self.normalize_symbol(symbol, exchange=exchange)
        canonical = symbol.strip().upper() if "|" in symbol or symbol.upper() in _UPSTOX_INDEX_KEYS else canonicalize_symbol(symbol)

        cache_key = f"upstox:quote:{instrument_key}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return MarketQuote(**cached)

        payload = self._get(
            f"{self._API_BASE}/market-quote/quotes",
            params={"instrument_key": instrument_key},
        )
        data_map = payload.get("data") or {}
        entry = data_map.get(instrument_key) or (next(iter(data_map.values())) if data_map else None)
        if not isinstance(entry, dict):
            raise SymbolNotFoundError(f"Upstox returned no quote for '{instrument_key}'.")

        last_price = float(entry.get("last_price") or 0.0)
        if last_price <= 0.0:
            raise DataUnavailableError(f"Invalid live price returned by Upstox for '{instrument_key}'.")

        ohlc = entry.get("ohlc") or {}
        prev_close = float(ohlc.get("close") or 0.0) or None
        day_high = float(ohlc.get("high") or 0.0) or None
        day_low = float(ohlc.get("low") or 0.0) or None
        volume = int(entry.get("volume") or 0)
        change = round(last_price - prev_close, 4) if prev_close else None
        change_pct = (
            round(((last_price - prev_close) / prev_close) * 100.0, 4)
            if prev_close
            else None
        )

        quote = MarketQuote(
            symbol=canonical,
            provider_symbol=instrument_key,
            exchange=exchange,
            provider=self.provider_name,
            freshness=DataFreshness.REAL_TIME,
            last_price=round(last_price, 4),
            previous_close=round(prev_close, 4) if prev_close else None,
            change=change,
            change_pct=change_pct,
            day_high=round(day_high, 4) if day_high else None,
            day_low=round(day_low, 4) if day_low else None,
            volume=volume,
            currency="INR",
            as_of_utc=datetime.now(timezone.utc),
            delay_minutes=0,
            disclaimer="Real-time market quote via Upstox v2 API.",
        )
        self._cache.set(cache_key, quote.model_dump(mode="python"), ttl_seconds=5)
        return quote

    def get_historical_ohlcv(
        self,
        symbol: str,
        exchange: Exchange = Exchange.NSE,
        period: str = "1y",
        interval: str = "1d",
    ) -> HistoricalSeries:
        """Fetch historical OHLCV candles from Upstox v2."""
        instrument_key = self.normalize_symbol(symbol, exchange=exchange)
        canonical = symbol.strip().upper() if symbol.upper() in _UPSTOX_INDEX_KEYS else canonicalize_symbol(symbol)
        upstox_interval = _INTERVAL_TO_UPSTOX.get(interval, "day")
        days = _PERIOD_TO_DAYS.get(period, 366)
        to_date = datetime.now(timezone.utc).date()
        from_date = to_date - timedelta(days=days)

        url = (
            f"{self._API_BASE}/historical-candle/"
            f"{instrument_key}/{upstox_interval}/{to_date.isoformat()}/{from_date.isoformat()}"
        )
        payload = self._get(url)
        candles = (payload.get("data") or {}).get("candles") or []
        if not candles:
            raise SymbolNotFoundError(f"Upstox returned no historical candles for '{instrument_key}'.")

        bars: list[OHLCVBar] = []
        for row in candles:
            # Upstox candle format: [timestamp_iso, open, high, low, close, volume, oi]
            if len(row) < 6:
                continue
            ts = datetime.fromisoformat(str(row[0]).replace("Z", "+00:00")).astimezone(timezone.utc)
            bars.append(
                OHLCVBar(
                    timestamp_utc=ts,
                    open=float(row[1]),
                    high=float(row[2]),
                    low=float(row[3]),
                    close=float(row[4]),
                    volume=max(0, int(row[5])),
                    adj_close=float(row[4]),
                )
            )
        bars.sort(key=lambda b: b.timestamp_utc)
        return HistoricalSeries(
            symbol=canonical,
            provider_symbol=instrument_key,
            exchange=exchange,
            provider=self.provider_name,
            freshness=DataFreshness.REAL_TIME,
            interval=interval,
            period=period,
            bars=bars,
        )

    def get_benchmark(
        self,
        benchmark_id: str,
        period: str = "1mo",
        interval: str = "1d",
    ) -> BenchmarkSnapshot:
        definition = get_benchmark_definition(benchmark_id)
        series = self.get_historical_ohlcv(
            symbol=definition.benchmark_id,
            exchange=definition.exchange,
            period=period,
            interval=interval,
        )
        latest = series.bars[-1]
        prev = series.bars[-2].close if len(series.bars) >= 2 else None
        chg = round(((latest.close - prev) / prev) * 100.0, 4) if prev else None
        return BenchmarkSnapshot(
            benchmark_id=definition.benchmark_id,
            name=definition.name,
            provider_symbol=series.provider_symbol,
            provider=self.provider_name,
            freshness=DataFreshness.REAL_TIME,
            last_value=latest.close,
            previous_close=prev,
            change_pct=chg,
            as_of_utc=latest.timestamp_utc,
            bars=series.bars,
        )

    def get_user_funds_and_margin(self) -> UpstoxFundsSummary:
        """Fetch available equity margin & funds from the user's Upstox account."""
        payload = self._get(
            f"{self._API_BASE}/user/get-funds-and-margin",
            params={"segment": "SEC"},
        )
        equity = (payload.get("data") or {}).get("equity") or {}
        return UpstoxFundsSummary(
            available_margin_inr=round(float(equity.get("available_margin") or 0.0), 2),
            used_margin_inr=round(float(equity.get("used_margin") or 0.0), 2),
            payin_amount_inr=round(float(equity.get("payin_amount") or 0.0), 2),
            notional_cash_inr=round(float(equity.get("notional_cash") or 0.0), 2),
        )

    def get_holdings(self) -> list[UpstoxHolding]:
        """Fetch long-term demat holdings from the user's Upstox account."""
        payload = self._get(f"{self._API_BASE}/portfolio/long-term-holdings")
        rows = payload.get("data") or []
        holdings: list[UpstoxHolding] = []
        for item in rows:
            qty = int(item.get("quantity") or 0)
            if qty <= 0:
                continue
            holdings.append(
                UpstoxHolding(
                    trading_symbol=str(item.get("trading_symbol") or item.get("tradingsymbol") or "").upper(),
                    isin=item.get("isin"),
                    exchange=str(item.get("exchange") or "NSE"),
                    quantity=qty,
                    average_price=round(float(item.get("average_price") or 0.0), 2),
                    last_price=round(float(item.get("last_price") or 0.0), 2),
                    pnl_inr=round(float(item.get("pnl") or 0.0), 2),
                    day_change_pct=(
                        round(float(item["day_change_percentage"]), 2)
                        if item.get("day_change_percentage") is not None
                        else None
                    ),
                )
            )
        return holdings

    def get_account_summary(self) -> UpstoxAccountSummary:
        """Return live Upstox funds & holdings, or a clear disconnected status."""
        if not self.is_authenticated:
            return UpstoxAccountSummary(
                connected=False,
                environment_note=(
                    "Upstox account not connected. Configure ALPHASENSE_UPSTOX_API_KEY / "
                    "ACCESS_TOKEN or complete OAuth2 login to sync live quotes & holdings."
                ),
            )
        funds = self.get_user_funds_and_margin()
        holdings = self.get_holdings()
        total_val = round(sum(h.quantity * h.last_price for h in holdings), 2)
        total_pnl = round(sum(h.pnl_inr for h in holdings), 2)
        return UpstoxAccountSummary(
            connected=True,
            environment_note="Connected to Upstox v2 live brokerage & market feed.",
            funds=funds,
            holdings=holdings,
            total_holdings_value_inr=total_val,
            total_unrealized_pnl_inr=total_pnl,
        )


def create_upstox_provider_from_settings(
    settings: AppSettings,
    cache: Optional[CacheBackend] = None,
) -> UpstoxProvider:
    """Instantiate UpstoxProvider from runtime `AppSettings`."""
    return UpstoxProvider(
        api_key=settings.upstox_api_key.get_secret_value(),
        api_secret=settings.upstox_api_secret.get_secret_value(),
        redirect_uri=settings.upstox_redirect_uri,
        access_token=settings.upstox_access_token.get_secret_value(),
        cache=cache,
    )
