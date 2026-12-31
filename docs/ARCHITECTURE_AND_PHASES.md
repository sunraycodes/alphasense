# AlphaSense — Architecture, Detailed Tech Stack & Phase-by-Phase Engineering Guide

> **Purpose of this Document**: This is the living technical handbook for **AlphaSense**. As each development phase is completed, this guide records **what** every file does, **why** it was built that way, **how** it works under the hood, the underlying **quantitative finance concepts**, and **interview-ready explanations** for every architectural and technology decision.

---

## 1. Detailed Tech Stack & Architectural Rationale

### Core Application & API Layer
| Technology | Version / Spec | Why Chosen | Alternatives Considered & Trade-offs |
| :--- | :--- | :--- | :--- |
| **Python** | 3.11+ (running 3.13) | First-class ecosystem for quantitative finance, Pandas/NumPy vectorization, ML (`scikit-learn`, `xgboost`, `torch`), and rapid API development. | Node.js/Go lack native quant/ML ecosystems; C++ slows down research iteration. |
| **FastAPI** | `>=0.115.0` | High-performance ASGI web framework with automatic OpenAPI/Swagger (`/docs`) generation and native Pydantic v2 validation. | Flask lacks built-in schema validation and OpenAPI docs; Django is heavier than needed for a quant API. |
| **Uvicorn** | `>=0.30.0` | Lightning-fast ASGI server running FastAPI in development (`--reload`) and production containers. | Gunicorn alone is WSGI-only; Uvicorn handles async I/O cleanly. |
| **Pydantic v2 & pydantic-settings** | `>=2.8.0` / `>=2.4.0` | Rust-backed (`pydantic-core`) validation enforces strict financial invariants (e.g., `max_loss < capital`) and masks secrets (`SecretStr`) at runtime. | `dataclasses` + `os.getenv` lack validation, computed fields, and automatic secret masking. |

### Persistence, Caching & Rate Limiting
| Technology | Version / Spec | Why Chosen | Alternatives Considered & Trade-offs |
| :--- | :--- | :--- | :--- |
| **SQLAlchemy 2.0** | `>=2.0.30` | Modern typed ORM (`Mapped[...]`). Lets local dev run zero-setup **SQLite** while production runs **PostgreSQL 16** with zero code changes. | Raw SQL locks you into one dialect and creates boilerplate; SQLAlchemy handles pooling (`pool_pre_ping`) cleanly. |
| **In-Memory LRU+TTL / Redis 7** | Custom `CacheBackend` Protocol | Market data APIs (Yahoo Finance, Upstox) impose strict rate limits. A shared `CacheBackend` protocol supports in-memory caching locally and Redis in Docker/production. | Calling broker/data APIs on every UI refresh causes slow loads and HTTP `429` bans. |
| **Token Bucket Rate Limiter** | Custom thread-safe implementation | Smooths burst requests while capping sustained throughput (`rate_per_second`) so upstream providers are never overwhelmed. | Fixed-window counters allow boundary spikes; `time.sleep` alone does not protect concurrent threads. |

### Data, Quantitative Finance & Machine Learning (Phases 2–8)
| Technology | Phase | Why Chosen |
| :--- | :--- | :--- |
| **Pandas & NumPy** | Phase 2+ | Vectorized time-series alignment, OHLCV resampling, log-return matrices, and covariance computation. |
| **yfinance** | Phase 2–3 | Rapid historical OHLCV research for NSE (`.NS`), BSE (`.BO`), Indian indices (`^NSEI`, `^CRSLDX`, `^BSESN`, `^NSEBANK`, `^INDIAVIX`), and fundamental statements (`info`, `income_stmt`, `balance_sheet`). Clearly tagged as **delayed / end-of-day**. |
| **Vectorized Indicator Math (Pandas/NumPy)** | Phase 3 | Implements Wilder's `RSI`, `MACD`, `EMA/SMA`, `Bollinger Bands`, `ATR`, `ADX`, and Swing-Pivot `Support/Resistance` directly on Pandas series without fragile C-extension build issues (`TA-Lib` C binaries often break on Windows/Python 3.13). |
| **Upstox API (OAuth2 + WebSocket)** | Phase 10 | Official Indian brokerage integration for **real-time quotes**, user account holdings/margin sync, and live intraday feeds. |
| **SciPy** | Phases 4–5 | Gaussian PPF/PDF for parametric VaR/CVaR (`scipy.stats.norm`) and convex numerical optimization for portfolio allocation. |
| **Scikit-learn / XGBoost / Optional PyTorch** | Phase 6 | Purged walk-forward validated return-distribution forecasting (`Ridge`, `RandomForest`, `XGBRegressor`, and optional `torch.nn.LSTM`) where models win strictly on out-of-sample performance. |

### Presentation, Observability & Infrastructure
| Technology | Version / Spec | Why Chosen |
| :--- | :--- | :--- |
| **Streamlit + Plotly** | `>=1.38.0` / `>=5.24.0` | Delivers a beginner-friendly, interactive financial dashboard with hoverable charts without maintaining a separate React/TypeScript build pipeline initially. |
| **python-json-logger** | `>=2.0.7` | Emits structured JSON logs in production and readable logs locally, paired with a custom `SecretRedactionFilter`. |
| **Pytest + FastAPI TestClient** | `>=8.3.0` | Automated regression testing using isolated in-memory SQLite and mocked upstream providers (fast, deterministic CI). |
| **Docker & Docker Compose** | Multi-service | Reproducible stack orchestrating PostgreSQL 16, Redis 7, FastAPI backend, and Streamlit frontend. |

---

## 2. System Architecture

```mermaid
flowchart LR
    UI["Streamlit Dashboard (app/frontend/app.py)"] -->|"Validated Constraints & REST Calls"| API["FastAPI Backend (app/backend/main.py)"]
    API --> CORE["Core Domain & Cache (core/schemas.py, core/cache.py)"]
    API --> SVC["MarketDataService (providers/service.py)"]
    SVC --> PROV["MarketDataProvider ABC (providers/base.py)"]
    PROV --> YF["YahooFinanceProvider (providers/yahoo.py)"]
    PROV -.->|"Phase 10"| UP["UpstoxProvider (Live Quotes & Holdings)"]
    SVC --> DB["SQLAlchemy 2.0 ORM (database/models.py, session.py)"]
    DB --> SQL["SQLite (Dev) / PostgreSQL 16 (Prod)"]
```

### Key Architectural Principles (Great Interview Talking Points)
1. **Risk-First Validation at the Edge**: User inputs enter through `InvestmentConstraints` (Pydantic), which guarantees `max_loss < capital` and normalizes INR vs. Percentage limits *before* any quant or portfolio engine runs.
2. **Provider Abstraction (Dependency Inversion)**: FastAPI and future quant engines depend on `MarketDataProvider` / `MarketDataService`, never directly on `yfinance` or Upstox SDK internals. Swapping Yahoo Finance for Upstox in Phase 10 requires zero changes to technical indicators, risk math, or portfolio optimization.
3. **Explicit Data Freshness Contract**: Every quote and historical series carries a `DataFreshness` enum (`real_time`, `delayed`, `end_of_day`) and an explicit disclaimer so delayed research data is never mistaken for live execution pricing.
4. **Dependency Injection for Testability**: `create_app(settings=..., engine=..., cache=..., market_service=...)` allows tests to inject in-memory SQLite and deterministic fake tickers—zero network flakiness during CI.

---

## 3. Phase-by-Phase File Breakdown

---

### Phase 1: Project Architecture & Environment Setup (Complete)

#### Financial & Engineering Concepts
- **12-Factor Configuration**: Secrets and environment flags live in `.env` / environment variables, never hardcoded in Python.
- **Trading-Session Horizon Scaling**: Indian markets operate ~252 trading sessions/year (`intraday=1`, `1_week=5`, `1_month=21`, `3_months=63`, `6_months=126`, `1_year=252`), enabling consistent volatility scaling ($\sigma_{\text{horizon}} = \sigma_{\text{daily}} \times \sqrt{T}$).
- **Risk-First Transparency**: Stop-loss levels and VaR/CVaR estimates are probabilistic; Phase 1 explicitly surfaces market-gap execution disclaimers.

#### File Inventory (What / Why / How)
- **[`alphasense/__init__.py`](../alphasense/__init__.py)**
  - **What**: Defines `__app_name__ = "AlphaSense"` and `__version__ = "0.1.0"`.
  - **Why**: Single source of truth for version metadata across FastAPI OpenAPI docs, `/health`, and Streamlit UI.
  - **How**: Simple module-level constants imported across packages.
- **[`alphasense/configs/settings.py`](../alphasense/configs/settings.py)**
  - **What**: `AppSettings` (`BaseSettings`) and `get_settings()` cached singleton.
  - **Why**: Validates config at startup (fail-fast on bad `database_url` or port) and hides API secrets using `SecretStr`.
  - **How**: Reads `ALPHASENSE_*` variables from environment/`.env` and exposes `redacted_summary()` returning only boolean integration readiness flags.
- **[`alphasense/configs/logging_config.py`](../alphasense/configs/logging_config.py)**
  - **What**: `configure_logging()`, `get_logger()`, and `SecretRedactionFilter`.
  - **Why**: Prevents accidental leakage of Upstox/LLM/News keys or `Bearer` tokens into log files.
  - **How**: Regex + literal-secret replacement inside a `logging.Filter` before formatting as console text or JSON (`pythonjsonlogger.json.JsonFormatter`).
- **[`alphasense/core/schemas.py`](../alphasense/core/schemas.py)**
  - **What**: Enums (`InvestmentHorizon`, `RiskPreference`, `MarketPreference`, `MarketCapPreference`, `LossLimitType`) and models (`InvestmentConstraints`, `ConstraintValidationResponse`, `HealthStatus`, `SystemInfo`).
  - **Why**: Enforces risk-first invariants and provides beginner-friendly explanations (`explain_implications()`).
  - **How**: `@model_validator` validates `max_loss < capital` and deduplicates sectors; `@computed_field` calculates `max_loss_inr` and `max_loss_pct` regardless of which input mode the user chose.
- **[`alphasense/core/cache.py`](../alphasense/core/cache.py)**
  - **What**: `CacheBackend` protocol, `InMemoryTTLCache`, `TokenBucketRateLimiter`, and `create_cache_backend()`.
  - **Why**: Protects external API quotas and speeds up repeated lookups.
  - **How**: `OrderedDict` + `threading.Lock` provides $O(1)$ thread-safe LRU eviction and monotonic-clock TTL expiry; `TokenBucketRateLimiter` supports burst capacity with steady refill.
- **[`alphasense/database/models.py`](../alphasense/database/models.py) & [`alphasense/database/session.py`](../alphasense/database/session.py)**
  - **What**: SQLAlchemy 2.0 `Base`, `ConstraintProfileRecord`, `AuditEventRecord` (plus `MarketOHLCVRecord` added in Phase 2), engine/session factory, and `check_db_health()`.
  - **Why**: Persists user risk profiles and system audit events across restarts.
  - **How**: Configures `check_same_thread=False` for SQLite and `pool_pre_ping=True` for PostgreSQL.
- **[`alphasense/app/backend/main.py`](../alphasense/app/backend/main.py)**
  - **What**: FastAPI `create_app()` factory, request timing middleware, `/health`, `/api/v1/system/info`, `/api/v1/constraints/validate`, and `/api/v1/constraints/profiles`.
  - **Why**: Separates business logic from UI so frontend, tests, or future clients share one verified API.
  - **How**: Uses FastAPI `lifespan` for logging/DB init and `Depends(get_session)` for per-request DB session cleanup.
- **[`alphasense/app/frontend/app.py`](../alphasense/app/frontend/app.py)**
  - **What**: Streamlit sidebar configuration interface & constraint explanation view.
  - **Why**: Lets non-technical investors configure capital, max loss, horizon, and risk without needing financial jargon.
  - **How**: Collects inputs, constructs `InvestmentConstraints`, renders metric cards and plain-English implications.
- **[`Dockerfile`](../Dockerfile), [`docker-compose.yml`](../docker-compose.yml), [`pyproject.toml`](../pyproject.toml), [`requirements.txt`](../requirements.txt), [`.env.example`](../.env.example), [`.gitignore`](../.gitignore)**
  - **What**: Packaging, environment template, and containerized multi-service deployment (PostgreSQL + Redis + FastAPI + Streamlit).
  - **Why**: Ensures identical runtime behavior across developer laptops and cloud servers.

---

### Phase 2: Historical Market Data Integration (Complete)

#### Financial & Engineering Concepts
- **Indian Exchange Ticker Conventions**:
  - **NSE** equities use the `.NS` suffix on Yahoo Finance (e.g., `RELIANCE` $\rightarrow$ `RELIANCE.NS`).
  - **BSE** equities use the `.BO` suffix (e.g., `TCS` $\rightarrow$ `TCS.BO`).
  - **Benchmark Indices** map to specific Yahoo symbols: **Nifty 50** (`^NSEI`), **Nifty 500** (`^CRSLDX`), **BSE Sensex** (`^BSESN`), **Bank Nifty** (`^NSEBANK`), and **India VIX** (`^INDIAVIX`).
- **Corporate Actions (`Adj Close`, `Dividends`, `Stock Splits`)**: Raw closing prices drop artificially on ex-dividend or split dates. AlphaSense fetches `auto_adjust=False, actions=True` so both raw prices (needed for actual share counts & INR rupee sizing) and adjusted close / corporate action columns (needed for accurate historical return calculations) are preserved.
- **Data Freshness Honesty**: Yahoo Finance quotes are ~15 minutes delayed (`DataFreshness.DELAYED`) and daily bars are `DataFreshness.END_OF_DAY`. AlphaSense explicitly stamps this metadata on every payload rather than pretending historical research feeds are real-time brokerage feeds.
- **Idempotent Database Upserts**: Storing OHLCV bars in `market_ohlcv_bars` with a unique constraint on `(symbol, exchange, interval, timestamp_utc)` prevents duplicate candle rows when re-fetching overlapping date ranges.

#### File Inventory (What / Why / How)
- **[`alphasense/providers/base.py`](../alphasense/providers/base.py)**
  - **What**: Defines `DataFreshness`, `Exchange`, `OHLCVBar`, `MarketQuote`, `HistoricalSeries` (with `.to_dataframe()`), `BenchmarkSnapshot`, typed exceptions (`SymbolNotFoundError`, `RateLimitExceededError`, `DataUnavailableError`), and the abstract `MarketDataProvider` base class.
  - **Why**: Establishes a strict, provider-agnostic contract so Yahoo Finance (Phase 2), FMP (Phase 3), and Upstox (Phase 10) return identical normalized objects to downstream analytics.
  - **How**: Uses Pydantic v2 validation (`gt=0` on prices, UTC timezone normalization) and an ABC defining `normalize_symbol`, `get_historical_ohlcv`, `get_quote`, and `get_benchmark`.
- **[`alphasense/providers/universe.py`](../alphasense/providers/universe.py)**
  - **What**: Registry of Indian benchmarks (`INDIAN_BENCHMARKS`), curated NSE/BSE liquid stocks across Large/Mid/Small caps (`CURATED_INDIAN_UNIVERSE`), `canonicalize_symbol()`, `resolve_yahoo_symbol()`, and `filter_universe()`.
  - **Why**: Gives the platform an immediate, structured Indian stock universe tagged by sector, SEBI-aligned cap tier, exchange listing (`nse_listed`/`bse_listed`), BSE scrip code, and ISIN (essential for Phase 10 Upstox instrument keys!).
  - **How**: Normalizes raw tickers (stripping `.NS`/`.BO`, uppercasing) and filters stocks cleanly against user `InvestmentConstraints`.
- **[`alphasense/providers/yahoo.py`](../alphasense/providers/yahoo.py)**
  - **What**: `YahooFinanceProvider` implementing `MarketDataProvider`.
  - **Why**: Provides zero-cost historical research data for NSE/BSE stocks and Indian indices while respecting quotas and handling Yahoo's real-world formatting quirks.
  - **How**:
    1. Wraps `yf.Ticker` behind an injectable `ticker_factory` for offline unit testing.
    2. Checks `CacheBackend` first (`yf:hist:...`, `yf:quote:...`).
    3. Acquires a token from `TokenBucketRateLimiter` before calling Yahoo.
    4. Flattens `MultiIndex` columns, drops NaN/non-positive bars, converts timestamps to UTC, extracts `Dividends` & `Stock Splits`, and falls back from `fast_info` to 5-day bars if quote fields are missing.
    5. Tags quotes as `DELAYED` (`delay_minutes=15`) and daily/weekly/monthly history as `END_OF_DAY`.
- **[`alphasense/providers/service.py`](../alphasense/providers/service.py)**
  - **What**: `MarketDataService` coordinating the active `MarketDataProvider`, TTL cache, SQLAlchemy persistence (`persist_historical_series`, `load_stored_historical`), batch universe fetching (`fetch_universe_batch`), and resilient benchmark overview (`get_benchmarks_overview`).
  - **Why**: Keeps database upsert logic and fault isolation out of both the raw provider adapter and FastAPI route handlers.
  - **How**: Queries existing timestamps for `(symbol, exchange, interval)` and inserts new bars or updates existing bars in one transaction, logging an `AuditEventRecord`. Wraps per-symbol/per-benchmark calls in `try/except ProviderError` so one bad ticker never crashes an entire market scan.
- **[`alphasense/database/models.py`](../alphasense/database/models.py)** *(updated)*
  - **What**: Added `MarketOHLCVRecord` (`market_ohlcv_bars` table) with `BigInteger` volume and `UniqueConstraint("symbol", "exchange", "interval", "timestamp_utc")`.
  - **Why**: Persists historical candles locally so repeated analyses and Phase 11 backtests don't re-hit external APIs unnecessarily, and uses 64-bit `BigInteger` for high-volume Indian stocks/indices.
- **[`alphasense/app/backend/main.py`](../alphasense/app/backend/main.py)** *(updated)*
  - **What**: Wired `MarketDataService` into `create_app()` and exposed four Phase 2 endpoints:
    - `GET /api/v1/market/universe`
    - `GET /api/v1/market/historical/{symbol}`
    - `GET /api/v1/market/quote/{symbol}`
    - `GET /api/v1/market/benchmarks`
  - **Why**: Exposes normalized Indian market data over REST with proper HTTP error codes (`404` unknown symbol, `422` invalid period/interval, `429` rate-limit, `503` upstream outage).
- **[`alphasense/app/frontend/app.py`](../alphasense/app/frontend/app.py)** *(updated)*
  - **What**: Added live universe preview table showing curated NSE/BSE stocks matching the user's sidebar constraints.
  - **Why**: Gives immediate visual feedback on which stocks qualify under the user's exchange, market-cap, and sector selections.
- **[`tests/test_providers_and_market_api.py`](../tests/test_providers_and_market_api.py)**
  - **What**: Offline unit and FastAPI integration tests covering symbol normalization, universe filtering, MultiIndex OHLCV parsing, corporate action capture, TTL cache hits, rate-limit errors, idempotent DB upserts, benchmark fault isolation, and all 4 new REST endpoints.

---

### Phase 3: Technical, Fundamental & Market-Regime Analysis Engine (Complete)

#### Financial & Quantitative Concepts
- **Why Three Pillars (Not Technicals Alone)**: Technical indicators capture price/volume momentum and timing, Fundamentals anchor intrinsic quality/valuation, and Market Regime prevents buying high-beta setups blindly during a `HIGH_VOL_STRESS` or `BEAR_RISK_OFF` market.
- **Technical Indicators Implemented**:
  - **RSI (14, Wilder's EWM smoothing)**: Measures speed/magnitude of gains vs. losses ($0\text{–}100$). Below $30$ = oversold; above $70$ = overbought; $45\text{–}68$ = healthy bullish zone.
  - **MACD (12, 26, 9)**: Difference between fast (`EMA 12`) and slow (`EMA 26`) trend averages plus a `9`-period signal line to detect momentum shifts.
  - **Bollinger Bands (20, $\pm 2\sigma$)**: Dynamic volatility envelope (`Bandwidth %` detects volatility squeezes; `%B` shows price position within the band).
  - **ATR (14, Wilder's True Range)**: Captures overnight gaps (`|High - PrevClose|`, `|Low - PrevClose|`) and intraday range—critical in Phase 4 for volatility-adjusted stop-losses.
  - **ADX (14, +DI / -DI)**: Measures trend *strength* regardless of direction ($\text{ADX} \ge 25$ confirms a strong directional trend).
  - **Relative Strength vs. Nifty 50**: Date-aligned excess return ($R_{\text{stock}} - R_{\text{Nifty 50}}$) and ratio (`stock / Nifty 50`) to distinguish true leaders from stocks merely drifting with the index.
  - **Swing-Pivot Support & Resistance**: Detects 5-bar local fractals across recent 6 months (`126` sessions) plus 52-week highs/lows.
- **Fundamental Ratios & ROCE**: Evaluates `P/E`, `Forward P/E`, `P/B`, `ROE`, `ROCE` ($\text{EBIT} / (\text{Total Assets} - \text{Current Liabilities})$), `Debt/Equity`, `Revenue & Earnings Growth`, `Operating Margin`, `Free Cash Flow` & `FCF Yield`, and `Dividend Yield`—strictly tracking `data_completeness_pct` and never fabricating missing values.
- **India VIX & Market Regime**: Classifies `India VIX` (`<13` Low, `13–18` Normal, `18–24` Elevated, `>24` High Stress) alongside Nifty 50 `50/200 SMA` positioning, 21-day annualized realized volatility, sector breadth, and RBI/T-Bill interest-rate backdrop.

#### File Inventory (What / Why / How)
- **[`alphasense/analysis/schemas.py`](../alphasense/analysis/schemas.py)**
  - **What**: Pydantic v2 models (`TechnicalIndicatorsSnapshot`, `SupportResistanceLevels`, `FundamentalSnapshot`, `MarketContextReport`, `SectorPerformanceItem`, `StockAnalysisReport`, `TrendDirection`, `MarketRegimeType`).
  - **Why**: Establishes clean typed contracts between the analysis engines, FastAPI endpoints, and upcoming Risk/Portfolio/Dashboard phases.
- **[`alphasense/analysis/technical.py`](../alphasense/analysis/technical.py)**
  - **What**: Vectorized indicator calculators (`compute_rsi`, `compute_macd`, `compute_bollinger_bands`, `compute_atr`, `compute_adx`, `estimate_support_resistance`, `analyze_technicals`).
  - **Why**: Computes all technical indicators using adjusted prices for true return/trend signals and raw prices for ATR/support-resistance rupee levels.
  - **How**: Uses Pandas `.ewm(alpha=1/period)` for Wilder smoothing, inner-joins stock and Nifty 50 timestamps for Relative Strength, and produces both a 0–100 `technical_score` and plain-English `signals`.
- **[`alphasense/analysis/fundamental.py`](../alphasense/analysis/fundamental.py)**
  - **What**: `FundamentalDataProvider` ABC, `YahooFundamentalProvider`, `compute_roce_from_statements()`, and `evaluate_fundamentals()`.
  - **Why**: Scores business quality, leverage, cash generation, and valuation discipline while gracefully handling partial or missing statements (`fundamental_score=None` if unavailable).
  - **How**: Caches responses via `CacheBackend`, rate-limits calls via `TokenBucketRateLimiter`, extracts `EBIT` and capital employed from financial statements, and computes `data_completeness_pct`.
- **[`alphasense/analysis/market_regime.py`](../alphasense/analysis/market_regime.py)**
  - **What**: `analyze_market_context()`, `classify_india_vix()`, `classify_interest_rate_stance()`, and `compute_sector_performance()`.
  - **Why**: Quantifies macro risk-on/risk-off regime and sector leadership before ranking individual stocks.
- **[`alphasense/analysis/service.py`](../alphasense/analysis/service.py) & [`alphasense/analysis/__init__.py`](../alphasense/analysis/__init__.py)**
  - **What**: `StockAnalysisService` combining Technical (`45%`), Fundamental (`40%`), and Market Regime (`15%`) into `StockAnalysisReport` (and penalizing uncertainty when fundamentals are absent).
  - **Why**: Guarantees the platform never ranks stocks using technical indicators alone.
- **[`alphasense/app/backend/main.py`](../alphasense/app/backend/main.py)** *(updated)*
  - **What**: Added `GET /api/v1/analysis/stock/{symbol}` and `GET /api/v1/analysis/market-context`.
- **[`tests/test_analysis_engine.py`](../tests/test_analysis_engine.py)**
  - **What**: Offline tests covering uptrend/downtrend technicals, relative strength, support/resistance, fundamental completeness & ROCE, India VIX regime classification, sector ranking, and Phase 3 FastAPI routes.

---

### Phase 4: Risk Management Engine (Complete)

#### Financial & Quantitative Concepts
- **Value at Risk (VaR) vs. Conditional VaR (CVaR / Expected Shortfall)**:
  - **VaR (95% / 99%)** answers: *"What is the threshold loss we do not expect to exceed 95% of the time?"*
  - **CVaR (Expected Shortfall)** answers the far more important tail-risk question: *"When that bad 5% tail event happens, what is our **average** expected loss?"* CVaR is coherent and sub-additive (captures diversification), which is why AlphaSense enforces risk budgets against **CVaR(95%)**, not VaR alone.
  - Both **Historical Simulation** (empirical quantile) and **Parametric Gaussian** ($\text{CVaR}_\alpha = -\mu_h + \sigma_h \frac{\phi(z_\alpha)}{1 - \alpha}$) are computed, taking the conservative maximum.
- **Maximum Drawdown & Underwater Duration**: Peak-to-trough percentage fall ($\max_t (P_t / \max_{s \le t} P_s - 1)$) and longest streak below a prior peak—crucial because a $50\%$ drawdown requires a $+100\%$ gain just to break even.
- **Beta, Sharpe & Sortino Ratios**:
  - **Beta vs. Nifty 50**: $\text{Cov}(r_i, r_m) / \text{Var}(r_m)$ measures systematic market sensitivity.
  - **Sharpe Ratio**: Excess return over India risk-free rate (`6.75%`) divided by total annualized volatility.
  - **Sortino Ratio**: Penalizes *only* downside volatility below the risk-free hurdle (avoiding penalizing upside surges).
- **ATR Stop-Loss & Gap-Risk Honesty**: Sets stop-losses at $\text{Entry} - (k \times \text{ATR}_{14})$ scaled by `RiskPreference` (`1.5x` Conservative, `2.0x` Moderate, `2.5x` Aggressive) and horizon, while explicitly warning that stop-losses cannot guarantee exact fills across overnight gaps or NSE/BSE circuit limits.
- **Three-Way Risk-Budgeted Position Sizing**: Recommends whole NSE/BSE shares taking the **strictest minimum** of:
  1. **ATR Stop-Loss Budget**: $\lfloor \text{max\_loss\_inr} / \text{risk\_per\_share} \rfloor$
  2. **CVaR(95%) Tail-Risk Budget**: $\lfloor (\text{max\_loss\_inr} / \text{CVaR}_{95\%}) / \text{Entry} \rfloor$
  3. **Concentration Cap**: $\lfloor (\text{capital\_inr} \times \text{max\_single\_weight}) / \text{Entry} \rfloor$ (`20%`/`25%`/`35%`).
  If even 1 share breaches the user's loss limit, `recommended_shares = 0` (cash preservation).
- **Concentration (HHI) & Correlation**: Herfindahl-Hirschman Index ($\text{HHI} = \sum w_i^2$, effective holdings $= 1/\text{HHI}$), sector exposure breakdown, and flagging pairs with Pearson correlation $\ge 0.75$.

#### File Inventory (What / Why / How)
- **[`alphasense/risk/schemas.py`](../alphasense/risk/schemas.py)**
  - **What**: Domain models (`VaRMetrics`, `DrawdownMetrics`, `StopLossPlan`, `PositionSizingRecommendation`, `StockRiskReport`, `CorrelationReport`, `ConcentrationMetrics`, `PortfolioRiskReport`).
  - **Why**: Guarantees every risk calculation returns structured INR & percentage exposure metrics plus mandatory disclosures.
- **[`alphasense/risk/var_cvar.py`](../alphasense/risk/var_cvar.py)**
  - **What**: `compute_historical_var_cvar()`, `compute_parametric_var_cvar()`, and `compute_var_metrics()`.
  - **Why**: Computes daily and $\sqrt{T}$ horizon-scaled tail risk bounded to `[0%, 100%]` for unleveraged cash equity.
- **[`alphasense/risk/drawdown.py`](../alphasense/risk/drawdown.py)**
  - **What**: `compute_drawdown_metrics()` and `compute_performance_ratios()` (volatility, Nifty 50 beta, Sharpe, Sortino).
  - **Why**: Quantifies historical pain and risk-adjusted return efficiency over the Indian risk-free proxy.
- **[`alphasense/risk/position_sizing.py`](../alphasense/risk/position_sizing.py)**
  - **What**: `build_atr_stop_loss()` and `calculate_risk_budgeted_position()`.
  - **Why**: Translates `max_loss_inr` into concrete, whole-share NSE/BSE sizing so recommendations never violate user loss limits under modeled assumptions.
- **[`alphasense/risk/portfolio_risk.py`](../alphasense/risk/portfolio_risk.py)**
  - **What**: `compute_correlation_report()`, `compute_concentration_metrics()`, and `evaluate_portfolio_risk()`.
  - **Why**: Evaluates portfolio-level diversification, cash buffers, HHI concentration, and strict `portfolio_cvar_95_inr <= max_loss_inr` compliance.
- **[`alphasense/risk/service.py`](../alphasense/risk/service.py) & [`alphasense/risk/__init__.py`](../alphasense/risk/__init__.py)**
  - **What**: `RiskEngineService` (`assess_stock_risk`, `assess_portfolio_risk`).
  - **Why**: Coordinates market data, ATR extraction, and risk modules into clean API-ready reports.
- **[`alphasense/app/backend/main.py`](../alphasense/app/backend/main.py)** *(updated)*
  - **What**: Added `POST /api/v1/risk/stock/{symbol}` and `POST /api/v1/risk/portfolio`.
- **[`tests/test_risk_engine.py`](../tests/test_risk_engine.py)**
  - **What**: Tests VaR/CVaR invariants, exact drawdown/beta/Sharpe/Sortino math, zero-share fallback when `max_loss_inr` is tight, portfolio correlation/HHI, and Phase 4 FastAPI routes.

---

### Phase 5: Portfolio Optimisation & Risk-First Allocation (Complete)

#### Financial & Quantitative Concepts
- **Four Complementary Portfolio Optimisers**:
  1. **Mean-Variance (`MEAN_VARIANCE`)**: Maximizes risk-adjusted utility $\mathbf{w}^T \boldsymbol{\mu} - \frac{\gamma}{2}\mathbf{w}^T \Sigma \mathbf{w}$ where risk-aversion $\gamma$ adapts to `RiskPreference`. Expected returns are shrunk conservatively toward the Indian risk-free rate + equity premium (`[-15%, +28%]` bounds) so noisy single-year rallies do not dominate allocations.
  2. **Minimum Variance (`MINIMUM_VARIANCE`)**: Minimizes $\mathbf{w}^T \Sigma \mathbf{w}$ without relying on noisy expected-return forecasts—used automatically for `Conservative` investors.
  3. **Risk Parity (`RISK_PARITY`)**: Equalizes marginal risk contribution $w_i (\Sigma \mathbf{w})_i = \frac{1}{N}\mathbf{w}^T \Sigma \mathbf{w}$ so one volatile stock cannot hijack portfolio risk—used automatically for `Moderate` investors.
  4. **CVaR Optimisation (`CVAR_OPTIMIZATION`)**: Directly minimizes empirical 95% tail loss $-\mathbf{R}\mathbf{w}$ via `SLSQP`, focusing on downside protection rather than symmetric variance.
- **Covariance Regularization**: Applies diagonal shrinkage ($0.95 \Sigma + 0.05 \bar{\sigma}^2 I$) to guarantee positive-definiteness and prevent extreme corner allocations.
- **Cash-First Constraint Enforcement**:
  1. Evaluates unscaled 100%-equity 95% horizon CVaR. If it exceeds `max_loss_pct`, scales total equity weight down by $s = \text{max\_loss\_pct} / \text{CVaR}_{95\%}$ and holds $(1-s)$ in **Cash**.
  2. Converts target rupee weights into **whole NSE/BSE shares** (`floor(target_inr / price)`).
  3. Iteratively verifies and trims discrete shares if combined ATR stop-loss risk or discrete portfolio CVaR exceeds `max_loss_inr`.
  4. If zero shares fit safely (or filters match nothing), returns `opportunity_found = False` with **100% Cash** and a clear explanation.

#### File Inventory (What / Why / How)
- **[`alphasense/portfolio/schemas.py`](../alphasense/portfolio/schemas.py)**
  - **What**: `OptimizationStrategy`, `ConfidenceLevel`, `RankedOpportunity`, `PortfolioOptimizeRequest`, `PortfolioRecommendationResponse`.
  - **Why**: Encapsulates ranked stocks with exact share counts, INR amounts, 25th/50th/75th percentile return & P&L ranges, downside CVaR, ATR stop-loss, confidence tier, and plain-English rationale.
- **[`alphasense/portfolio/optimizer.py`](../alphasense/portfolio/optimizer.py)**
  - **What**: `resolve_strategy()`, `_regularize_covariance()`, and `optimize_weights()` using `scipy.optimize.minimize(..., method="SLSQP")` with single-stock caps and sector-cap inequality constraints.
- **[`alphasense/portfolio/allocation.py`](../alphasense/portfolio/allocation.py)**
  - **What**: `CandidateAssetData` and `allocate_risk_first_portfolio()`.
  - **Why**: Bridges continuous theoretical weights $[0, 1]$ to discrete Indian equity shares while enforcing both CVaR and ATR stop-loss ceilings.
- **[`alphasense/portfolio/service.py`](../alphasense/portfolio/service.py) & [`alphasense/portfolio/__init__.py`](../alphasense/portfolio/__init__.py)**
  - **What**: `PortfolioRecommendationService` coordinating universe filtering, liquidity screening ($\ge$ ₹50 lakh daily turnover default), Phase 3 multi-pillar scoring, Phase 4 risk checks, optimization, and whole-share allocation.
- **[`alphasense/app/backend/main.py`](../alphasense/app/backend/main.py)** *(updated)*
  - **What**: Added `POST /api/v1/portfolio/recommend`.
- **[`tests/test_portfolio_optimizer.py`](../tests/test_portfolio_optimizer.py)**
  - **What**: Tests all 4 optimisers, minimum-variance lower-vol preference, tight-loss cash scaling, explicit zero-opportunity 100% cash fallback, and the `/api/v1/portfolio/recommend` API endpoint.

---

### Phase 6: Machine Learning Prediction Engine (Complete)

#### Financial & ML Engineering Concepts
- **Strict Zero-Leakage Feature Engineering**: All features at date $t$ (lagged returns, realized volatility, SMA distances, RSI, MACD histogram, ATR %, volume z-score, and Nifty 50 relative strength) depend strictly on data $\le t$.
- **Purged Walk-Forward Validation**: Standard random $k$-fold CV leaks future prices across overlapping return windows. AlphaSense uses expanding-window walk-forward folds with a mandatory **label-purge gap** ($\text{test\_start} - \text{train\_end} \ge H$), ensuring no training forward target $[t, t+H]$ ever overlaps the out-of-sample test period.
- **Transaction-Cost-Aware Evaluation**: Simulates non-overlapping horizon trades subtracting configurable one-way costs (`15 bps` default = brokerage + STT + exchange/SEBI fees + slippage) so high-turnover noise models cannot win on paper-only gross returns.
- **Honest Model Selection (No Deep-Learning Bias)**: Evaluates `historical_mean_baseline`, `linear_ridge` (`StandardScaler + Ridge`), `random_forest`, `xgboost`, and optional `lstm_pytorch` (`torch.nn.LSTM` when installed) on the exact same purged folds—picking whichever model achieves the best out-of-sample score.
- **Calibrated Return Distributions (Not Point Guesses)**: Combines the winning model's live prediction with its empirical out-of-sample residual distribution ($y_{\text{true}} - \hat{y}$) to produce `expected_return_pct`, `downside_risk_p05_pct`, `downside_cvar_95_pct`, 80% & 95% prediction intervals, and `prob_positive_return`.

#### File Inventory (What / Why / How)
- **[`alphasense/models/schemas.py`](../alphasense/models/schemas.py)**
  - **What**: `ModelPerformanceMetrics`, `ReturnDistributionForecast`, `ForecastRequest`, `TrackedPredictionItem`, `StockForecastReport`.
- **[`alphasense/models/features.py`](../alphasense/models/features.py)**
  - **What**: `build_feature_matrix()` and `build_supervised_dataset()` producing 15 strictly causal features (`FEATURE_COLUMNS`) and $H$-day forward targets.
- **[`alphasense/models/baseline.py`](../alphasense/models/baseline.py)**
  - **What**: `ReturnForecaster` ABC, `HistoricalMeanForecaster`, `LinearRegressionForecaster` (`StandardScaler + Ridge`), and `RandomForestForecaster`.
- **[`alphasense/models/xgboost_model.py`](../alphasense/models/xgboost_model.py) & [`alphasense/models/lstm_model.py`](../alphasense/models/lstm_model.py)**
  - **What**: Regularized shallow `XGBoostForecaster` and optional PyTorch `LSTMForecaster` (gracefully reporting unavailable when `torch` is omitted).
- **[`alphasense/models/evaluation.py`](../alphasense/models/evaluation.py)**
  - **What**: `generate_walk_forward_splits()` and `evaluate_model_walk_forward()` computing OOS RMSE, MAE, OOS $R^2$, directional accuracy, gross/net returns, and net Sharpe.
- **[`alphasense/models/forecasting.py`](../alphasense/models/forecasting.py) & [`alphasense/models/__init__.py`](../alphasense/models/__init__.py)**
  - **What**: `ForecastingService` (`forecast_stock()`, `get_prediction_history()`) and `build_return_distribution()`.
- **[`alphasense/database/models.py`](../alphasense/database/models.py)** *(updated)*
  - **What**: Added `MarketPredictionRecord` (`market_predictions` table) to persist forecasts and evaluate matured predictions against realized prices over time.
- **[`alphasense/app/backend/main.py`](../alphasense/app/backend/main.py)** *(updated)*
  - **What**: Added `POST /api/v1/forecast/{symbol}` and `GET /api/v1/forecast/history/{symbol}`.
- **[`tests/test_ml_forecasting.py`](../tests/test_ml_forecasting.py)**
  - **What**: Verifies causal invariance (zero future leakage), purge-gap enforcement, transaction-cost drag, distribution interval ordering, DB persistence, and realized-return evaluation.

---

### Phase 7: Financial News Intelligence & Sentiment Analysis (Complete)

#### Financial & NLP Concepts
- **Event-Driven Catalyst Tagging**: Raw headlines are categorized into actionable market event buckets (`earnings`, `mergers_and_acquisitions`, `regulatory`, `management`, `sector_specific`, `macroeconomic`, `positive_development`, `negative_development`) so users distinguish a temporary macro wobble from a company-specific regulatory penalty or earnings beat.
- **Negation-Aware Financial Lexicon Scoring**: Scores financial terminology (`beat`, `upgrade`, `approval`, `buyback` vs. `miss`, `penalty`, `probe`, `default`, `resigns`) while checking a 2-token lookback window for negations (`no penalty`, `not weak`) and amplifiers (`sharp`, `record`), producing normalized scores in `[-1.0, +1.0]`.
- **Hybrid Structured Summarization (LLM + Deterministic Fallback)**: Uses OpenAI JSON-object structured outputs when `ALPHASENSE_LLM_API_KEY` is configured, and falls back deterministically to extractive NLP impact summarization when offline/unconfigured—guaranteeing every item includes all 7 attribution fields (`headline`, `source`, `published_at_utc`, `related_stock`, `sentiment`, `potential_market_impact`, `source_reference`).
- **Non-Predictor Discipline**: Explicitly warns that sentiment measures headline tone and is **not** a guaranteed predictor of stock movement.

#### File Inventory (What / Why / How)
- **[`alphasense/providers/news_provider.py`](../alphasense/providers/news_provider.py)**
  - **What**: `RawNewsArticle`, `NewsProvider` ABC, `NewsAPIProvider`, `GDELTNewsProvider`, and `CompositeNewsProvider`.
  - **Why**: Aggregates licensed/public financial news with TTL caching, token-bucket rate limiting, headline/URL deduplication, and zero-crash outage fallback.
- **[`alphasense/analysis/sentiment.py`](../alphasense/analysis/sentiment.py)**
  - **What**: `SentimentLabel`, `NewsEventCategory`, `NewsSummaryItem`, `NewsIntelligenceReport`, `score_financial_sentiment()`, `classify_news_event()`, and `StructuredNewsSummarizer`.
- **[`alphasense/analysis/news_service.py`](../alphasense/analysis/news_service.py)**
  - **What**: `NewsIntelligenceService` (`get_stock_news_intelligence()`, `get_market_news_intelligence()`).
- **[`alphasense/app/backend/main.py`](../alphasense/app/backend/main.py)** *(updated)*
  - **What**: Added `GET /api/v1/news/stock/{symbol}` and `GET /api/v1/news/market`.
- **[`tests/test_news_intelligence.py`](../tests/test_news_intelligence.py)**
  - **What**: Offline `httpx.MockTransport` tests for NewsAPI/GDELT deduplication, HTTP 500 resilience, negation-aware sentiment & event classification, LLM JSON structured output + extractive fallback, and Phase 7 REST endpoints.

---

### Phase 8: Monte Carlo Investment Scenario Simulator (Complete)

#### Financial & Quantitative Concepts
- **Correlated Multi-Asset GBM**: Uses Cholesky decomposition of the regularized historical log-return covariance matrix ($\Sigma = LL^T$) so simulated assets move together realistically rather than independently.
- **Conservative Drift Shrinkage**: Daily drifts are shrunk 50% toward Indian risk-free + 4% equity premium to prevent extrapolating short-term bubbles.
- **Four Transparent Scenarios**: Reports **Optimistic** (90th percentile), **Base** (50th percentile), **Pessimistic** (10th percentile), and **Severe Stress** (5th percentile under a 2.2x volatility + -15% drift shock), along with `probability_of_loss_pct`, `probability_of_breaching_max_loss_pct`, and intra-horizon `max_estimated_drawdown_pct`.

#### File Inventory (What / Why / How)
- **[`alphasense/portfolio/simulator.py`](../alphasense/portfolio/simulator.py)**: `run_monte_carlo_simulation()`, `PortfolioSimulatorService`, `MonteCarloSimulationRequest`, `MonteCarloSimulationResponse`.
- **[`alphasense/app/backend/main.py`](../alphasense/app/backend/main.py)**: Added `POST /api/v1/portfolio/simulate`.

---

### Phase 9: Full Interactive Streamlit + Plotly Dashboard (Complete)

#### User Experience & Architecture
- Built a beginner-friendly 6-tab financial workstation:
  - **A. Market Overview**: Nifty 50, Sensex, Bank Nifty, India VIX, Market Regime banner, Sector Performance chart, Macro notes.
  - **B. Your Investment Opportunities**: Plain-English constraint explanations + ranked opportunities table (shares, INR investment, expected return range, downside CVaR, stop-loss, rationale).
  - **C. Portfolio & Simulator**: Allocation donut chart (with Cash buffer) + interactive Monte Carlo Scenario Simulator bar chart & breakdown.
  - **D. News Intelligence**: Stock & market-wide headline summaries with sentiment badges and source citations.
  - **E. Stock Explorer**: Interactive Plotly Candlestick + 20/50 SMA chart, composite score, RSI, ATR stop-loss sizing, and ML walk-forward model comparison.
  - **F. Tracker, Backtest & Upstox**: Transaction-cost-aware strategy backtest chart, saved constraint profiles in SQLite/PostgreSQL, and live Upstox account sync.

#### File Inventory (What / Why / How)
- **[`alphasense/app/frontend/charts.py`](../alphasense/app/frontend/charts.py)**: Reusable Plotly figure builders (`build_allocation_donut_chart`, `build_scenario_bar_chart`, `build_candlestick_chart`, `build_sector_bar_chart`, `build_backtest_equity_chart`).
- **[`alphasense/app/frontend/app.py`](../alphasense/app/frontend/app.py)**: Full 6-tab Streamlit dashboard wired via `@st.cache_resource` service orchestration.

---

### Phase 10: Upstox Live Brokerage & Real-Time Market Integration (Complete)

#### Financial & Engineering Concepts
- **OAuth2 Consent Flow**: Generates Upstox login URLs and exchanges authorization codes for access tokens via `POST /v2/login/authorization/token`.
- **ISIN-Based Instrument Keys**: Resolves Indian equities into `NSE_EQ|<ISIN>` / `BSE_EQ|<ISIN>` and indices into `NSE_INDEX|Nifty 50`, `BSE_INDEX|SENSEX`, `NSE_INDEX|India VIX`.
- **Strict Real-Time vs. Delayed Honesty**: Live Upstox quotes are stamped `DataFreshness.REAL_TIME` (`delay_minutes=0`). When Upstox is disconnected, `/api/v1/upstox/quote/{symbol}` falls back gracefully to delayed Yahoo quotes (`DataFreshness.DELAYED`) without fabricating live prices.

#### File Inventory (What / Why / How)
- **[`alphasense/providers/upstox.py`](../alphasense/providers/upstox.py)**: `UpstoxProvider(MarketDataProvider)`, `UpstoxFundsSummary`, `UpstoxHolding`, `UpstoxAccountSummary`.
- **[`alphasense/app/backend/main.py`](../alphasense/app/backend/main.py)**: Added `/api/v1/upstox/login-url`, `/api/v1/upstox/callback`, `/api/v1/upstox/account`, and `/api/v1/upstox/quote/{symbol}`.

---

### Phase 11: Transaction-Cost-Aware Backtesting, Calibration & Model Drift Monitoring (Complete)

#### Financial & Engineering Concepts
- **Indian Equity Friction Model (`IndianTransactionCostModel`)**: Models realistic delivery/swing costs—Brokerage (`0.03%` capped at ₹20/order), STT (`0.1%`), Exchange fees (`0.00325%`), SEBI fees (`0.0001%`), Stamp duty (`0.015%` buy), GST (`18%`), and slippage (`5 bps`).
- **Causal Execution**: Signals computed at close $t-1$ are shifted by 1 bar to execute at $t$, preventing look-ahead bias, and benchmarked against **Buy & Hold** and **Nifty 50**.
- **Calibration & Drift Monitoring**: Evaluates Expected Calibration Error (`ECE %`) across probability buckets and compares recent out-of-sample RMSE against baseline RMSE (`rmse_drift_ratio >= 1.35` triggers a drift alert).

#### File Inventory (What / Why / How)
- **[`alphasense/models/backtesting.py`](../alphasense/models/backtesting.py)**: `IndianTransactionCostModel`, `run_strategy_backtest()`, `monitor_model_drift()`, `BacktestingService`.
- **[`alphasense/app/backend/main.py`](../alphasense/app/backend/main.py)**: Added `POST /api/v1/backtest/run` and `GET /api/v1/models/drift/{symbol}`.

---

### Phase 12: Production Hardening, CI/CD & Final Documentation (Complete)

#### File Inventory (What / Why / How)
- **[`.github/workflows/ci.yml`](../.github/workflows/ci.yml)**: Automated GitHub Actions CI matrix (Python 3.11 & 3.13) running `pytest -v`, `py_compile`, and FastAPI route verification on every push and PR.
- **[`tests/test_phases_8_to_11.py`](../tests/test_phases_8_to_11.py)**: Deterministic offline unit & integration tests covering Monte Carlo scenarios, Plotly chart builders, Upstox OAuth2/live quotes/holdings, Indian transaction-cost backtesting, model drift monitoring, and all new FastAPI endpoints.
