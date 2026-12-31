# AlphaSense — AI-Powered Stock Intelligence & Risk-First Investment Platform

AlphaSense is a modular quantitative investment decision-support platform built for the Indian equity markets (**NSE & BSE**). It prioritises a user's **maximum acceptable financial loss** and capital constraints before ranking opportunities, sizing positions, or recommending allocations.

## Development Phases

- **Phase 1 (Complete)**: Project architecture, type-safe configuration, structured logging with secret redaction, core risk-first domain schemas, caching/rate-limiting primitives, SQLAlchemy persistence, FastAPI backend, Streamlit configuration shell, Docker setup, and automated tests.
- **Phase 2 (Complete)**: Historical market data integration — modular `MarketDataProvider` contract, curated NSE/BSE stock & benchmark registry, `YahooFinanceProvider` (with TTL caching, token-bucket rate limiting, corporate action tracking, and explicit `delayed`/`end_of_day` tagging), `MarketDataService` with idempotent SQL OHLCV storage, and REST endpoints (`/api/v1/market/*`).
- **Phase 3 (Complete)**: Technical, fundamental, and market-regime analysis engine — `RSI`, `MACD`, `EMA/SMA`, `Bollinger Bands`, `ATR`, `ADX`, Relative Strength vs. Nifty 50, Support/Resistance, Fundamental ratios (`P/E`, `P/B`, `ROE`, `ROCE`, `D/E`, `FCF`, margins, growth), India VIX & sector regime classification, and `/api/v1/analysis/*` endpoints.
- **Phase 4 (Complete)**: Risk management engine — Historical & Parametric `VaR`/`CVaR`, Max Drawdown, Volatility, Beta vs. Nifty 50, Sharpe/Sortino, ATR stop-losses with gap-risk disclosures, strict `max_loss_inr`-enforced whole-share position sizing, correlation & HHI concentration analysis, and `/api/v1/risk/*` endpoints.
- **Phase 5 (Complete)**: Portfolio optimisation — Mean-Variance, Min-Variance, Risk Parity, and CVaR optimisation via `scipy.optimize`, whole-share NSE/BSE allocation, automatic Cash buffer scaling, ranked opportunities with P&L ranges/rationale, and `POST /api/v1/portfolio/recommend`.
- **Phase 6 (Complete)**: Machine learning forecasting — strictly causal features, purged walk-forward validation, transaction-cost-aware comparison (`HistoricalMean`, `Ridge`, `RandomForest`, `XGBoost`, optional `PyTorch LSTM`), calibrated return distributions & intervals, DB accuracy tracking, and `/api/v1/forecast/*` endpoints.
- **Phase 7 (Complete)**: Financial news intelligence — modular `NewsAPI` & `GDELT` providers with caching/rate limiting, event categorization, negation-aware NLP sentiment, structured LLM/extractive summaries with citations, and `/api/v1/news/*` endpoints.
- **Phase 8 (Complete)**: Monte Carlo investment scenario simulator — correlated multi-asset GBM (`Cholesky`) with Optimistic, Base, Pessimistic & Severe Stress scenarios (`POST /api/v1/portfolio/simulate`).
- **Phase 9 (Complete)**: Full interactive Streamlit + Plotly 6-tab dashboard (`alphasense/app/frontend/app.py` & `charts.py`).
- **Phase 10 (Complete)**: Upstox v2 OAuth2, real-time quotes (`DataFreshness.REAL_TIME`), and live funds/holdings sync (`/api/v1/upstox/*`).
- **Phase 11 (Complete)**: Indian transaction-cost-aware backtesting (Brokerage, STT, Stamp Duty, GST, Slippage) vs. Buy & Hold & Nifty 50, probability calibration, and model drift monitoring (`/api/v1/backtest/run`, `/api/v1/models/drift/{symbol}`).
- **Phase 12 (Complete)**: GitHub Actions CI/CD (`.github/workflows/ci.yml`), full test coverage, and complete engineering documentation.

## Detailed Documentation

See [docs/ARCHITECTURE_AND_PHASES.md](docs/ARCHITECTURE_AND_PHASES.md) for the complete tech stack rationale, system architecture diagrams, financial concepts, and a **file-by-file breakdown (What / Why / How)** across every completed phase.

## Quickstart (Local Development)

1. Create and activate the virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. Copy environment configuration:
   ```powershell
   Copy-Item .env.example .env
   ```

3. Run the automated test suite & full verification:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest
   .\scripts\verify_all.ps1
   ```

4. Start the FastAPI backend:
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn alphasense.app.backend.main:app --reload
   ```
   Open interactive API docs at `http://127.0.0.1:8000/docs`.

5. Start the Streamlit configuration dashboard:
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run alphasense/app/frontend/app.py
   ```
