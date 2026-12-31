"""Automated end-to-end verification and ML out-of-sample accuracy benchmark script."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from alphasense.core.cache import InMemoryTTLCache
from alphasense.core.schemas import InvestmentHorizon
from alphasense.models.backtesting import BacktestRequest, BacktestingService
from alphasense.models.forecasting import ForecastingService
from alphasense.providers.base import Exchange
from alphasense.providers.service import MarketDataService
from alphasense.providers.yahoo import YahooFinanceProvider


def run_pytest_and_compile() -> int:
    """Run full pytest suite, compile frontend files, and verify FastAPI app routes."""
    py = sys.executable
    cmds = [
        [py, "-m", "pytest", "-v"],
        [py, "-m", "py_compile", "alphasense/app/frontend/app.py", "alphasense/app/frontend/charts.py"],
        [
            py,
            "-c",
            (
                "from alphasense.app.backend.main import app; "
                "assert len(app.routes) >= 29; "
                "print('FastAPI routes verified:', len(app.routes))"
            ),
        ],
    ]
    for cmd in cmds:
        print(f"\n>>> Running: {' '.join(cmd)}")
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            return proc.returncode
    return 0


def evaluate_live_prediction_accuracy(
    symbols: list[str] | None = None,
    horizon: InvestmentHorizon = InvestmentHorizon.ONE_WEEK,
) -> dict[str, object]:
    """Run purged walk-forward ML evaluation & drift check on real NSE market data."""
    targets = symbols or ["RELIANCE", "TCS", "HDFCBANK", "INFY", "ITC"]
    cache = InMemoryTTLCache(max_items=256)
    market_service = MarketDataService(
        provider=YahooFinanceProvider(cache=cache),
        cache=cache,
    )
    forecast_service = ForecastingService(market_service=market_service)
    backtest_service = BacktestingService(market_service=market_service)

    results: list[dict[str, object]] = []
    errors: dict[str, str] = {}

    for sym in targets:
        try:
            report = forecast_service.forecast_stock(
                symbol=sym,
                horizon=horizon,
                exchange=Exchange.NSE,
                period="2y",
                transaction_cost_bps=15.0,
                persist_prediction=False,
            )
            drift = backtest_service.check_model_drift(
                symbol=sym,
                exchange=Exchange.NSE,
                period="2y",
            )
            bt = backtest_service.run_backtest(
                BacktestRequest(
                    symbol=sym,
                    exchange=Exchange.NSE,
                    period="2y",
                    strategy="ml_ridge",
                    initial_capital_inr=100_000.0,
                )
            )
            winner = next(
                (m for m in report.model_comparison if m.model_name == report.selected_model),
                None,
            )
            results.append(
                {
                    "symbol": sym,
                    "selected_model": report.selected_model,
                    "oos_samples": winner.oos_samples if winner else 0,
                    "directional_accuracy_pct": winner.directional_accuracy_pct if winner else None,
                    "oos_rmse_pct": winner.oos_rmse_pct if winner else None,
                    "oos_mae_pct": winner.oos_mae_pct if winner else None,
                    "oos_r2": winner.oos_r2 if winner else None,
                    "net_sharpe": winner.net_strategy_sharpe if winner else None,
                    "ece_pct": drift.expected_calibration_error_pct,
                    "drift_status": drift.drift_status,
                    "backtest_ml_net_return_pct": bt.total_return_pct,
                    "buy_hold_return_pct": bt.benchmark_buy_hold_return_pct,
                    "model_comparison": [m.model_dump() for m in report.model_comparison],
                }
            )
        except Exception as exc:
            errors[sym] = str(exc)

    return {"horizon": horizon.value, "results": results, "errors": errors}


if __name__ == "__main__":
    exit_code = run_pytest_and_compile()
    if exit_code != 0:
        sys.exit(exit_code)

    print("\n>>> Evaluating Out-of-Sample ML Prediction Accuracy on NSE Equities...")
    bench = evaluate_live_prediction_accuracy()
    out_path = Path("data/processed/ml_accuracy_benchmark.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(bench, indent=2), encoding="utf-8")
    print(json.dumps(bench, indent=2))
