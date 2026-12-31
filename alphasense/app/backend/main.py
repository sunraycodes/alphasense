"""FastAPI application factory, lifecycle hooks, and Phase 1 core endpoints."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
import time
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from alphasense import __version__
from alphasense.analysis.news_service import NewsIntelligenceService
from alphasense.analysis.schemas import MarketContextReport, StockAnalysisReport
from alphasense.analysis.sentiment import NewsIntelligenceReport
from alphasense.analysis.service import StockAnalysisService
from alphasense.configs.logging_config import configure_logging, get_logger
from alphasense.configs.settings import AppSettings, get_settings
from alphasense.core.cache import CacheBackend, create_cache_backend
from alphasense.core.schemas import (
    ConstraintValidationResponse,
    HealthStatus,
    InvestmentConstraints,
    InvestmentHorizon,
    MarketCapPreference,
    MarketPreference,
    RiskPreference,
    SystemInfo,
)
from alphasense.database.models import AuditEventRecord, ConstraintProfileRecord
from alphasense.database.session import (
    check_db_health,
    create_db_engine,
    create_session_factory,
    init_db,
)
from alphasense.models.backtesting import (
    BacktestReport,
    BacktestRequest,
    BacktestingService,
    ModelDriftReport,
)
from alphasense.models.forecasting import ForecastingService
from alphasense.models.schemas import (
    ForecastRequest,
    StockForecastReport,
    TrackedPredictionItem,
)
from alphasense.portfolio.schemas import (
    PortfolioOptimizeRequest,
    PortfolioRecommendationResponse,
)
from alphasense.portfolio.service import PortfolioRecommendationService
from alphasense.portfolio.simulator import (
    MonteCarloSimulationRequest,
    MonteCarloSimulationResponse,
    PortfolioSimulatorService,
)
from alphasense.providers.base import (
    BenchmarkSnapshot,
    DataUnavailableError,
    Exchange,
    HistoricalSeries,
    MarketQuote,
    RateLimitExceededError,
    SymbolNotFoundError,
)
from alphasense.providers.service import MarketDataService
from alphasense.providers.universe import (
    StockMetadata,
    filter_universe,
)
from alphasense.providers.upstox import (
    UpstoxAccountSummary,
    UpstoxProvider,
    create_upstox_provider_from_settings,
)
from alphasense.risk.schemas import PortfolioRiskReport, StockRiskReport
from alphasense.risk.service import RiskEngineService

logger = get_logger(__name__)


class ConstraintProfileCreate(BaseModel):
    """Request payload to save a named investment constraint profile."""

    name: str = Field(default="My Morning Plan", min_length=1, max_length=100)
    constraints: InvestmentConstraints


class ConstraintProfileSummary(BaseModel):
    """Serialized saved investment constraint profile."""

    id: int
    name: str
    capital_inr: float
    max_loss_inr: float
    max_loss_pct: float
    horizon: str
    risk_preference: str
    preferred_market: str
    market_cap_preference: str
    sector_preferences: list[str]


class BenchmarksOverviewResponse(BaseModel):
    """Response payload for Indian market indices and volatility overview."""

    benchmarks: list[BenchmarkSnapshot]
    errors: dict[str, str] = Field(default_factory=dict)


class PortfolioRiskRequest(BaseModel):
    """Request payload to evaluate risk, correlation, and concentration for allocations."""

    constraints: InvestmentConstraints
    allocations: dict[str, float] = Field(
        ...,
        description="Mapping of ticker symbol to portfolio weight in [0, 1]. Remainder is Cash.",
    )
    exchange: Exchange = Exchange.NSE
    period: str = "1y"


def _raise_provider_http_error(exc: Exception) -> None:
    """Map typed provider exceptions to semantically accurate HTTP status codes."""
    if isinstance(exc, SymbolNotFoundError):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    if isinstance(exc, RateLimitExceededError):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)
        ) from exc
    if isinstance(exc, DataUnavailableError):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    if isinstance(exc, ValueError):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
        ) from exc
    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)
    ) from exc


def create_app(
    settings: Optional[AppSettings] = None,
    engine: Optional[Engine] = None,
    cache: Optional[CacheBackend] = None,
    market_service: Optional[MarketDataService] = None,
    analysis_service: Optional[StockAnalysisService] = None,
    risk_service: Optional[RiskEngineService] = None,
    portfolio_service: Optional[PortfolioRecommendationService] = None,
    forecasting_service: Optional[ForecastingService] = None,
    news_service: Optional[NewsIntelligenceService] = None,
    simulator_service: Optional[PortfolioSimulatorService] = None,
    upstox_provider: Optional[UpstoxProvider] = None,
    backtesting_service: Optional[BacktestingService] = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    resolved_engine = engine or create_db_engine(resolved_settings.database_url)
    resolved_cache = cache or create_cache_backend(resolved_settings.redis_url)
    resolved_market_service = market_service or MarketDataService(cache=resolved_cache)
    resolved_analysis_service = analysis_service or StockAnalysisService(
        market_service=resolved_market_service,
        cache=resolved_cache,
        risk_free_rate_annual=resolved_settings.risk_free_rate_annual,
    )
    resolved_risk_service = risk_service or RiskEngineService(
        market_service=resolved_market_service,
        risk_free_rate_annual=resolved_settings.risk_free_rate_annual,
    )
    resolved_portfolio_service = portfolio_service or PortfolioRecommendationService(
        analysis_service=resolved_analysis_service,
        risk_free_rate_annual=resolved_settings.risk_free_rate_annual,
    )
    resolved_forecasting_service = forecasting_service or ForecastingService(
        market_service=resolved_market_service
    )
    resolved_news_service = news_service or NewsIntelligenceService(
        cache=resolved_cache,
        settings=resolved_settings,
    )
    resolved_simulator_service = simulator_service or PortfolioSimulatorService(
        market_service=resolved_market_service,
        risk_free_rate_annual=resolved_settings.risk_free_rate_annual,
    )
    resolved_upstox = upstox_provider or create_upstox_provider_from_settings(
        resolved_settings, cache=resolved_cache
    )
    resolved_backtesting_service = backtesting_service or BacktestingService(
        market_service=resolved_market_service,
        risk_free_rate_annual=resolved_settings.risk_free_rate_annual,
    )
    session_factory = create_session_factory(resolved_engine)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        configure_logging(
            level=resolved_settings.log_level,
            log_format=resolved_settings.log_format,
            extra_secrets=[
                resolved_settings.upstox_api_key.get_secret_value(),
                resolved_settings.upstox_api_secret.get_secret_value(),
                resolved_settings.upstox_access_token.get_secret_value(),
                resolved_settings.fmp_api_key.get_secret_value(),
                resolved_settings.newsapi_key.get_secret_value(),
                resolved_settings.llm_api_key.get_secret_value(),
            ],
        )
        init_db(resolved_engine)
        logger.info(
            "AlphaSense API initialized (env=%s, db=%s)",
            resolved_settings.env,
            resolved_settings.database_url.split("://", 1)[0],
        )
        yield
        resolved_engine.dispose()
        logger.info("AlphaSense API shut down cleanly.")

    app = FastAPI(
        title="AlphaSense API",
        version=__version__,
        description="AI-Powered Stock Intelligence & Risk-First Investment Platform (NSE/BSE)",
        lifespan=lifespan,
    )

    app.state.settings = resolved_settings
    app.state.engine = resolved_engine
    app.state.cache = resolved_cache
    app.state.market_service = resolved_market_service
    app.state.analysis_service = resolved_analysis_service
    app.state.risk_service = resolved_risk_service
    app.state.portfolio_service = resolved_portfolio_service
    app.state.forecasting_service = resolved_forecasting_service
    app.state.news_service = resolved_news_service
    app.state.simulator_service = resolved_simulator_service
    app.state.upstox_provider = resolved_upstox
    app.state.backtesting_service = resolved_backtesting_service
    app.state.session_factory = session_factory

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = (time.perf_counter() - start) * 1000.0
        logger.info(
            "%s %s -> %d (%.2f ms)",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
        )
        return response

    def get_session() -> Session:
        db = app.state.session_factory()
        try:
            yield db
        finally:
            db.close()

    @app.get("/health", response_model=HealthStatus, tags=["System"])
    def health_check() -> HealthStatus:
        """Report live backend, database, and cache readiness."""
        db_ok = check_db_health(app.state.engine)
        cache_ok = app.state.cache.ping()
        overall = "healthy" if (db_ok and cache_ok) else "degraded"
        return HealthStatus(
            status=overall,
            app_name=resolved_settings.app_name,
            version=__version__,
            environment=resolved_settings.env,
            database_ok=db_ok,
            cache_ok=cache_ok,
        )

    @app.get("/api/v1/system/info", response_model=SystemInfo, tags=["System"])
    def system_info() -> SystemInfo:
        """Expose supported investment configuration options and defaults."""
        return SystemInfo(
            app_name=resolved_settings.app_name,
            version=__version__,
            environment=resolved_settings.env,
            market_timezone=resolved_settings.market_timezone,
            supported_markets=[m.value for m in MarketPreference],
            supported_horizons=[
                {"value": h.value, "label": h.label, "trading_days": h.trading_days}
                for h in InvestmentHorizon
            ],
            supported_risk_profiles=[r.value for r in RiskPreference],
            supported_cap_tiers=[c.value for c in MarketCapPreference],
            defaults={
                "capital_inr": resolved_settings.default_capital_inr,
                "max_loss_pct": resolved_settings.default_max_loss_pct,
                "risk_free_rate_annual": resolved_settings.risk_free_rate_annual,
            },
            integrations=resolved_settings.redacted_summary(),
        )

    @app.post(
        "/api/v1/constraints/validate",
        response_model=ConstraintValidationResponse,
        tags=["Constraints"],
    )
    def validate_constraints(
        constraints: InvestmentConstraints,
    ) -> ConstraintValidationResponse:
        """Validate user investment constraints and return plain-English implications."""
        return ConstraintValidationResponse(
            valid=True,
            constraints=constraints,
            implications=constraints.explain_implications(),
        )

    @app.post(
        "/api/v1/constraints/profiles",
        response_model=ConstraintProfileSummary,
        status_code=status.HTTP_201_CREATED,
        tags=["Constraints"],
    )
    def save_constraint_profile(
        payload: ConstraintProfileCreate,
        db: Session = Depends(get_session),
    ) -> ConstraintProfileSummary:
        """Persist a validated investment constraint profile to the database."""
        c = payload.constraints
        record = ConstraintProfileRecord(
            name=payload.name.strip(),
            capital_inr=c.capital_inr,
            loss_limit_type=c.loss_limit_type.value,
            max_loss_value=c.max_loss_value,
            max_loss_inr=c.max_loss_inr,
            max_loss_pct=c.max_loss_pct,
            horizon=c.horizon.value,
            risk_preference=c.risk_preference.value,
            preferred_market=c.preferred_market.value,
            market_cap_preference=c.market_cap_preference.value,
            sector_preferences_csv=",".join(c.sector_preferences),
        )
        db.add(record)
        db.add(
            AuditEventRecord(
                event_type="constraint_profile_saved",
                detail=f"name={record.name}; capital_inr={c.capital_inr}; max_loss_inr={c.max_loss_inr}",
            )
        )
        db.commit()
        db.refresh(record)
        return ConstraintProfileSummary(
            id=record.id,
            name=record.name,
            capital_inr=record.capital_inr,
            max_loss_inr=record.max_loss_inr,
            max_loss_pct=record.max_loss_pct,
            horizon=record.horizon,
            risk_preference=record.risk_preference,
            preferred_market=record.preferred_market,
            market_cap_preference=record.market_cap_preference,
            sector_preferences=(
                [s for s in record.sector_preferences_csv.split(",") if s]
            ),
        )

    @app.get(
        "/api/v1/constraints/profiles",
        response_model=list[ConstraintProfileSummary],
        tags=["Constraints"],
    )
    def list_constraint_profiles(
        db: Session = Depends(get_session),
    ) -> list[ConstraintProfileSummary]:
        """List saved investment constraint profiles ordered newest first."""
        rows = db.scalars(
            select(ConstraintProfileRecord).order_by(ConstraintProfileRecord.id.desc())
        ).all()
        return [
            ConstraintProfileSummary(
                id=row.id,
                name=row.name,
                capital_inr=row.capital_inr,
                max_loss_inr=row.max_loss_inr,
                max_loss_pct=row.max_loss_pct,
                horizon=row.horizon,
                risk_preference=row.risk_preference,
                preferred_market=row.preferred_market,
                market_cap_preference=row.market_cap_preference,
                sector_preferences=(
                    [s for s in row.sector_preferences_csv.split(",") if s]
                ),
            )
            for row in rows
        ]

    @app.get(
        "/api/v1/market/universe",
        response_model=list[StockMetadata],
        tags=["Market Data"],
    )
    def get_market_universe(
        preferred_market: MarketPreference = Query(default=MarketPreference.NSE),
        market_cap_preference: MarketCapPreference = Query(
            default=MarketCapPreference.NO_PREFERENCE
        ),
        sector: Optional[list[str]] = Query(default=None),
    ) -> list[StockMetadata]:
        """Return curated Indian NSE/BSE equities filtered by investor preferences."""
        return filter_universe(
            preferred_market=preferred_market,
            market_cap_preference=market_cap_preference,
            sector_preferences=sector,
        )

    @app.get(
        "/api/v1/market/historical/{symbol}",
        response_model=HistoricalSeries,
        tags=["Market Data"],
    )
    def get_historical_market_data(
        symbol: str,
        exchange: Exchange = Query(default=Exchange.NSE),
        period: str = Query(default="1y"),
        interval: str = Query(default="1d"),
        persist: bool = Query(default=False),
        db: Session = Depends(get_session),
    ) -> HistoricalSeries:
        """Fetch historical OHLCV bars for an NSE/BSE ticker or benchmark index."""
        try:
            return app.state.market_service.get_historical_ohlcv(
                symbol=symbol,
                exchange=exchange,
                period=period,
                interval=interval,
                db=db,
                persist=persist,
            )
        except Exception as exc:
            _raise_provider_http_error(exc)

    @app.get(
        "/api/v1/market/quote/{symbol}",
        response_model=MarketQuote,
        tags=["Market Data"],
    )
    def get_market_quote(
        symbol: str,
        exchange: Exchange = Query(default=Exchange.NSE),
    ) -> MarketQuote:
        """Fetch latest quote with explicit freshness/delay disclosure."""
        try:
            return app.state.market_service.get_quote(symbol=symbol, exchange=exchange)
        except Exception as exc:
            _raise_provider_http_error(exc)

    @app.get(
        "/api/v1/market/benchmarks",
        response_model=BenchmarksOverviewResponse,
        tags=["Market Data"],
    )
    def get_market_benchmarks(
        period: str = Query(default="1mo"),
        interval: str = Query(default="1d"),
        benchmark_id: Optional[list[str]] = Query(default=None),
    ) -> BenchmarksOverviewResponse:
        """Fetch Nifty 50, Nifty 500, Sensex, Bank Nifty, and India VIX snapshots."""
        try:
            payload = app.state.market_service.get_benchmarks_overview(
                benchmark_ids=benchmark_id,
                period=period,
                interval=interval,
            )
            return BenchmarksOverviewResponse(**payload)
        except Exception as exc:
            _raise_provider_http_error(exc)

    @app.get(
        "/api/v1/analysis/stock/{symbol}",
        response_model=StockAnalysisReport,
        tags=["Quantitative Analysis"],
    )
    def analyze_stock_endpoint(
        symbol: str,
        exchange: Exchange = Query(default=Exchange.NSE),
        period: str = Query(default="1y"),
        include_sectors: bool = Query(default=False),
    ) -> StockAnalysisReport:
        """Run combined Technical, Fundamental, and Market-Context analysis for a stock."""
        try:
            return app.state.analysis_service.analyze_stock(
                symbol=symbol,
                exchange=exchange,
                period=period,
                include_sectors_in_context=include_sectors,
            )
        except Exception as exc:
            _raise_provider_http_error(exc)

    @app.get(
        "/api/v1/analysis/market-context",
        response_model=MarketContextReport,
        tags=["Quantitative Analysis"],
    )
    def market_context_endpoint(
        include_sectors: bool = Query(default=True),
    ) -> MarketContextReport:
        """Return Nifty 50 trend, India VIX regime, interest-rate context, and sector breadth."""
        try:
            return app.state.analysis_service.get_market_context(
                include_sectors=include_sectors
            )
        except Exception as exc:
            _raise_provider_http_error(exc)

    @app.post(
        "/api/v1/risk/stock/{symbol}",
        response_model=StockRiskReport,
        tags=["Risk Management"],
    )
    def assess_stock_risk_endpoint(
        symbol: str,
        constraints: InvestmentConstraints,
        exchange: Exchange = Query(default=Exchange.NSE),
        period: str = Query(default="1y"),
    ) -> StockRiskReport:
        """Evaluate VaR, CVaR, drawdown, ratios, ATR stop-loss, and max-loss-safe position sizing."""
        try:
            return app.state.risk_service.assess_stock_risk(
                symbol=symbol,
                constraints=constraints,
                exchange=exchange,
                period=period,
            )
        except Exception as exc:
            _raise_provider_http_error(exc)

    @app.post(
        "/api/v1/risk/portfolio",
        response_model=PortfolioRiskReport,
        tags=["Risk Management"],
    )
    def assess_portfolio_risk_endpoint(
        payload: PortfolioRiskRequest,
    ) -> PortfolioRiskReport:
        """Evaluate portfolio VaR/CVaR, correlation matrix, HHI concentration, and loss-limit compliance."""
        try:
            return app.state.risk_service.assess_portfolio_risk(
                allocations=payload.allocations,
                constraints=payload.constraints,
                exchange=payload.exchange,
                period=payload.period,
            )
        except Exception as exc:
            _raise_provider_http_error(exc)

    @app.post(
        "/api/v1/portfolio/recommend",
        response_model=PortfolioRecommendationResponse,
        tags=["Portfolio Optimisation"],
    )
    def recommend_portfolio_endpoint(
        payload: PortfolioOptimizeRequest,
    ) -> PortfolioRecommendationResponse:
        """Generate a ranked, risk-first portfolio recommendation respecting max acceptable loss."""
        try:
            return app.state.portfolio_service.recommend_portfolio(
                constraints=payload.constraints,
                strategy=payload.strategy,
                candidate_symbols=payload.candidate_symbols,
                max_holdings=payload.max_holdings,
            )
        except Exception as exc:
            _raise_provider_http_error(exc)

    @app.post(
        "/api/v1/forecast/{symbol}",
        response_model=StockForecastReport,
        tags=["ML Forecasting"],
    )
    def forecast_stock_endpoint(
        symbol: str,
        payload: ForecastRequest,
        db: Session = Depends(get_session),
    ) -> StockForecastReport:
        """Compare ML baselines via purged walk-forward validation and forecast return distribution."""
        try:
            return app.state.forecasting_service.forecast_stock(
                symbol=symbol,
                horizon=payload.horizon,
                exchange=payload.exchange,
                period=payload.period,
                transaction_cost_bps=payload.transaction_cost_bps,
                db=db,
                persist_prediction=payload.persist_prediction,
            )
        except Exception as exc:
            _raise_provider_http_error(exc)

    @app.get(
        "/api/v1/forecast/history/{symbol}",
        response_model=list[TrackedPredictionItem],
        tags=["ML Forecasting"],
    )
    def forecast_history_endpoint(
        symbol: str,
        exchange: Exchange = Query(default=Exchange.NSE),
        evaluate_actuals: bool = Query(default=True),
        db: Session = Depends(get_session),
    ) -> list[TrackedPredictionItem]:
        """List saved ML predictions and evaluate matured forecasts against realized prices."""
        try:
            return app.state.forecasting_service.get_prediction_history(
                db=db,
                symbol=symbol,
                exchange=exchange,
                evaluate_actuals=evaluate_actuals,
            )
        except Exception as exc:
            _raise_provider_http_error(exc)

    @app.get(
        "/api/v1/news/stock/{symbol}",
        response_model=NewsIntelligenceReport,
        tags=["News Intelligence"],
    )
    def stock_news_endpoint(
        symbol: str,
        limit: int = Query(default=10, ge=1, le=30),
        use_llm: bool = Query(default=True),
    ) -> NewsIntelligenceReport:
        """Fetch and summarize stock-specific news with sentiment, catalysts, and citations."""
        try:
            return app.state.news_service.get_stock_news_intelligence(
                symbol=symbol,
                limit=limit,
                use_llm=use_llm,
            )
        except Exception as exc:
            _raise_provider_http_error(exc)

    @app.get(
        "/api/v1/news/market",
        response_model=NewsIntelligenceReport,
        tags=["News Intelligence"],
    )
    def market_news_endpoint(
        limit: int = Query(default=12, ge=1, le=30),
        use_llm: bool = Query(default=True),
    ) -> NewsIntelligenceReport:
        """Fetch and summarize Indian market & macroeconomic news headlines."""
        try:
            return app.state.news_service.get_market_news_intelligence(
                limit=limit,
                use_llm=use_llm,
            )
        except Exception as exc:
            _raise_provider_http_error(exc)

    @app.post(
        "/api/v1/portfolio/simulate",
        response_model=MonteCarloSimulationResponse,
        tags=["Scenario Simulator"],
    )
    def simulate_portfolio_endpoint(
        payload: MonteCarloSimulationRequest,
    ) -> MonteCarloSimulationResponse:
        """Run correlated Monte Carlo scenario simulations (Optimistic/Base/Pessimistic/Stress)."""
        try:
            return app.state.simulator_service.simulate(payload)
        except Exception as exc:
            _raise_provider_http_error(exc)

    @app.get(
        "/api/v1/upstox/login-url",
        tags=["Upstox Live Brokerage"],
    )
    def upstox_login_url_endpoint(state: str = Query(default="alphasense")) -> dict[str, str]:
        """Generate the Upstox OAuth2 consent URL for connecting a live brokerage account."""
        try:
            return {"authorization_url": app.state.upstox_provider.get_authorization_url(state=state)}
        except Exception as exc:
            _raise_provider_http_error(exc)

    @app.post(
        "/api/v1/upstox/callback",
        tags=["Upstox Live Brokerage"],
    )
    def upstox_callback_endpoint(code: str = Query(...)) -> dict[str, object]:
        """Exchange Upstox OAuth2 authorization code for an active session token."""
        try:
            return app.state.upstox_provider.exchange_code_for_token(code=code)
        except Exception as exc:
            _raise_provider_http_error(exc)

    @app.get(
        "/api/v1/upstox/account",
        response_model=UpstoxAccountSummary,
        tags=["Upstox Live Brokerage"],
    )
    def upstox_account_endpoint() -> UpstoxAccountSummary:
        """Return live Upstox equity funds/margin and demat holdings (or disconnected status)."""
        try:
            return app.state.upstox_provider.get_account_summary()
        except Exception as exc:
            _raise_provider_http_error(exc)

    @app.get(
        "/api/v1/upstox/quote/{symbol}",
        response_model=MarketQuote,
        tags=["Upstox Live Brokerage"],
    )
    def upstox_live_quote_endpoint(
        symbol: str,
        exchange: Exchange = Query(default=Exchange.NSE),
    ) -> MarketQuote:
        """Fetch real-time quote from Upstox when connected, or fall back to delayed Yahoo quote."""
        if app.state.upstox_provider.is_authenticated:
            try:
                return app.state.upstox_provider.get_quote(symbol=symbol, exchange=exchange)
            except Exception as exc:
                logger.warning("Upstox live quote failed for %s (%s); falling back to Yahoo.", symbol, exc)
        try:
            return app.state.market_service.get_quote(symbol=symbol, exchange=exchange)
        except Exception as exc:
            _raise_provider_http_error(exc)

    @app.post(
        "/api/v1/backtest/run",
        response_model=BacktestReport,
        tags=["Backtesting & Model Drift"],
    )
    def run_backtest_endpoint(payload: BacktestRequest) -> BacktestReport:
        """Run transaction-cost-aware strategy backtest vs. Buy-and-Hold and Nifty 50."""
        try:
            return app.state.backtesting_service.run_backtest(payload)
        except Exception as exc:
            _raise_provider_http_error(exc)

    @app.get(
        "/api/v1/models/drift/{symbol}",
        response_model=ModelDriftReport,
        tags=["Backtesting & Model Drift"],
    )
    def model_drift_endpoint(
        symbol: str,
        exchange: Exchange = Query(default=Exchange.NSE),
        period: str = Query(default="2y"),
    ) -> ModelDriftReport:
        """Evaluate out-of-sample probability calibration and rolling RMSE model drift."""
        try:
            return app.state.backtesting_service.check_model_drift(
                symbol=symbol,
                exchange=exchange,
                period=period,
            )
        except Exception as exc:
            _raise_provider_http_error(exc)

    return app


app = create_app()
