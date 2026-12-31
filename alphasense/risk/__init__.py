"""Phase 4 Risk Management Engine: VaR, CVaR, drawdowns, ratios, stop-loss, and sizing."""

from alphasense.risk.drawdown import compute_drawdown_metrics, compute_performance_ratios
from alphasense.risk.portfolio_risk import (
    compute_concentration_metrics,
    compute_correlation_report,
    evaluate_portfolio_risk,
)
from alphasense.risk.position_sizing import (
    build_atr_stop_loss,
    calculate_risk_budgeted_position,
)
from alphasense.risk.schemas import (
    ConcentrationMetrics,
    CorrelationReport,
    DrawdownMetrics,
    PortfolioRiskReport,
    PositionSizingRecommendation,
    StockRiskReport,
    StopLossPlan,
    VaRMetrics,
)
from alphasense.risk.service import RiskEngineService
from alphasense.risk.var_cvar import (
    compute_historical_var_cvar,
    compute_parametric_var_cvar,
    compute_var_metrics,
)

__all__ = [
    "ConcentrationMetrics",
    "CorrelationReport",
    "DrawdownMetrics",
    "PortfolioRiskReport",
    "PositionSizingRecommendation",
    "RiskEngineService",
    "StockRiskReport",
    "StopLossPlan",
    "VaRMetrics",
    "build_atr_stop_loss",
    "calculate_risk_budgeted_position",
    "compute_concentration_metrics",
    "compute_correlation_report",
    "compute_drawdown_metrics",
    "compute_historical_var_cvar",
    "compute_parametric_var_cvar",
    "compute_performance_ratios",
    "compute_var_metrics",
    "evaluate_portfolio_risk",
]
