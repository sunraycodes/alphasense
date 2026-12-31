# AlphaSense — AI-Powered Stock Intelligence & Risk-First Investment Platform

AlphaSense is a modular quantitative investment decision-support platform built for the Indian equity markets (**NSE & BSE**). It prioritises a user's **maximum acceptable financial loss** and capital constraints before ranking opportunities, sizing positions, or recommending allocations.

## Executive Summary

- **Risk-First Architecture**: Every workflow starts from the user's capital (`capital_inr`) and maximum acceptable loss (`max_loss_inr` or `%`), enforcing CVaR(95%), ATR stop-losses, whole-share rounding, and automatic **Cash** buffers when opportunities exceed the risk budget.
- **Full End-to-End Stack (12 Phases Complete)**: Combines live/historical Indian market data (Upstox v2 + Yahoo Finance fallback), technical & fundamental analysis, India VIX regime context, portfolio optimisation (`Mean-Variance`, `Min-Variance`, `Risk Parity`, `CVaR`), purged walk-forward ML forecasting, news sentiment intelligence, correlated Monte Carlo stress testing, and Indian transaction-cost-aware backtesting.
- **Verified Delivery**: **29 FastAPI REST routes**, **45 automated pytest tests**, a **6-tab Streamlit + Plotly dashboard**, Docker Compose setup, and GitHub Actions CI/CD (`.github/workflows/ci.yml`).
- **Disclaimer**: AlphaSense provides quantitative decision support for research and educational use—not SEBI-registered investment advice. No return or stop-loss execution price is guaranteed.

## Tech Stack Summary

| Layer | Technologies |
| :--- | :--- |
| **Backend API** | Python 3.11/3.13, FastAPI, Uvicorn, Pydantic v2, Pydantic Settings |
| **Dashboard UI** | Streamlit, Plotly, Custom CSS |
| **Persistence & Caching** | SQLAlchemy 2.0 (SQLite local dev / PostgreSQL prod), LRU+TTL Cache / Redis, Token-Bucket Rate Limiter |
| **Quant & Risk** | Pandas, NumPy, SciPy (`optimize.minimize` SLSQP, Cholesky GBM) |
| **Machine Learning** | Scikit-learn (`Ridge`, `RandomForest`), XGBoost, optional PyTorch (`LSTM`) |
| **Market & News Data** | Upstox v2 API (OAuth2 + live quotes/holdings), Yahoo Finance (`yfinance`), NewsAPI, GDELT |
| **DevOps & QA** | Pytest, Docker, Docker Compose, GitHub Actions CI, `python-json-logger` (with secret redaction) |

## Measured Out-of-Sample ML Prediction Accuracy

Evaluated on real 2-year NSE daily data (Yahoo Finance) for a **1-Week (`1_week` / 5 trading days)** forecast horizon using **4 purged walk-forward folds** (`216` out-of-sample predictions per stock, **1,080 total OOS predictions**) after deducting `15 bps` one-way transaction costs (reproducible via `.\scripts\verify_all.ps1`):

| Stock (NSE) | Selected Model | OOS Samples | Directional Accuracy | OOS RMSE | OOS MAE | OOS R² | Net Walk-Forward Sharpe | Calibration Error (ECE) | Drift Status | Backtest (`ml_ridge`) vs. Buy & Hold |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **RELIANCE** | `random_forest` | 216 | **54.63%** | 3.704% | 2.914% | -0.2520 | -1.496 | 17.57% | Stable | -26.41% vs. -0.57% |
| **TCS** | `historical_mean_baseline` | 216 | **61.57%** | 4.716% | 3.544% | -0.0171 | 0.000 | 17.57% | Stable | -28.16% vs. -27.67% |
| **HDFCBANK** | `random_forest` | 216 | **44.91%** | 4.278% | 3.150% | -0.2722 | -1.784 | 16.14% | Stable | -14.03% vs. +1.57% |
| **INFY** | `random_forest` | 216 | **56.48%** | 5.088% | 3.953% | -0.1244 | -0.264 | 9.93% | Stable | -27.63% vs. -31.08% |
| **ITC** | `linear_ridge` | 216 | **56.02%** | 2.711% | 2.199% | -0.0734 | +0.349 | 10.46% | **Drift Alert** | **-4.41%** vs. -22.64% |

*(Mean directional accuracy across the 5 stocks: **54.72%**. Optional `lstm_pytorch` was skipped because `torch` was not installed in the lightweight benchmark environment.)*

**Honest Interpretation**: Short-horizon equity returns have a low signal-to-noise ratio, which is reflected in negative OOS R² values when forecasting from daily technicals alone with zero future leakage. On **TCS**, the selector honestly fell back to `historical_mean_baseline` (`0.0%` net return during a `-27.67%` downtrend); on **ITC**, `linear_ridge` achieved `+0.349` net Sharpe (`+3.24%` net walk-forward return) and the drift monitor flagged recent accuracy degradation. This is exactly why AlphaSense outputs calibrated **return distributions** and enforces **loss-first risk controls** rather than single price promises.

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
