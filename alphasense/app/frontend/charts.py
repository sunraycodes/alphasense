"""Reusable Plotly financial chart builders for the AlphaSense Streamlit dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from alphasense.analysis.schemas import SectorPerformanceItem
from alphasense.models.backtesting import EquityCurvePoint
from alphasense.portfolio.schemas import PortfolioRecommendationResponse
from alphasense.portfolio.simulator import ScenarioOutcome


def build_allocation_donut_chart(rec: PortfolioRecommendationResponse) -> go.Figure:
    """Create a Plotly donut chart showing equity holdings + cash buffer."""
    labels = [opp.symbol for opp in rec.opportunities]
    values = [opp.estimated_investment_inr for opp in rec.opportunities]
    if rec.cash_allocation_inr > 0:
        labels.append("Cash Buffer")
        values.append(rec.cash_allocation_inr)

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.52,
                textinfo="label+percent",
                hovertemplate="%{label}: ₹%{value:,.0f} (%{percent})<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title="Recommended Portfolio Allocation (INR)",
        template="plotly_dark",
        margin=dict(t=45, b=15, l=15, r=15),
        height=360,
    )
    return fig


def build_scenario_bar_chart(scenarios: list[ScenarioOutcome]) -> go.Figure:
    """Create a Plotly bar chart comparing Monte Carlo scenario terminal values."""
    names = [s.scenario_name for s in scenarios]
    vals = [s.estimated_portfolio_value_inr for s in scenarios]
    colors = ["#22c55e", "#38bdf8", "#f59e0b", "#ef4444"][: len(scenarios)]

    fig = go.Figure(
        data=[
            go.Bar(
                x=names,
                y=vals,
                marker_color=colors,
                text=[f"₹{v:,.0f}" for v in vals],
                textposition="auto",
            )
        ]
    )
    fig.update_layout(
        title="Monte Carlo Portfolio Value by Scenario",
        yaxis_title="Estimated Portfolio Value (INR)",
        template="plotly_dark",
        margin=dict(t=45, b=20, l=20, r=20),
        height=340,
    )
    return fig


def build_candlestick_chart(df: pd.DataFrame, symbol: str) -> go.Figure:
    """Create an interactive OHLC candlestick chart with 20/50 SMA overlays."""
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name=symbol,
        )
    )
    if len(df) >= 20:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["close"].rolling(20).mean(),
                mode="lines",
                name="SMA 20",
                line=dict(width=1.4, color="#38bdf8"),
            )
        )
    if len(df) >= 50:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["close"].rolling(50).mean(),
                mode="lines",
                name="SMA 50",
                line=dict(width=1.4, color="#f59e0b"),
            )
        )

    fig.update_layout(
        title=f"{symbol} — Historical Price & Moving Averages",
        yaxis_title="Price (INR)",
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
        margin=dict(t=45, b=20, l=20, r=20),
        height=420,
    )
    return fig


def build_sector_bar_chart(sectors: list[SectorPerformanceItem]) -> go.Figure:
    """Create a horizontal bar chart of 1-month Indian sector returns."""
    valid = [s for s in sectors if s.avg_return_1m_pct is not None]
    names = [s.sector for s in valid]
    rets = [s.avg_return_1m_pct or 0.0 for s in valid]
    colors = ["#22c55e" if r >= 0 else "#ef4444" for r in rets]

    fig = go.Figure(
        data=[
            go.Bar(
                y=names,
                x=rets,
                orientation="h",
                marker_color=colors,
                text=[f"{r:+.2f}%" for r in rets],
                textposition="auto",
            )
        ]
    )
    fig.update_layout(
        title="Sector Performance (1-Month Avg Return %)",
        xaxis_title="Return (%)",
        template="plotly_dark",
        margin=dict(t=45, b=20, l=20, r=20),
        height=340,
    )
    return fig


def build_backtest_equity_chart(curve: list[EquityCurvePoint], symbol: str) -> go.Figure:
    """Plot strategy equity curve vs. Buy-and-Hold."""
    dates = [pt.date_utc for pt in curve]
    strat = [pt.strategy_value_inr for pt in curve]
    bh = [pt.buy_hold_value_inr for pt in curve]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=dates, y=strat, mode="lines", name="Strategy (Net of Costs)", line=dict(color="#22c55e", width=2))
    )
    fig.add_trace(
        go.Scatter(x=dates, y=bh, mode="lines", name=f"Buy & Hold ({symbol})", line=dict(color="#94a3b8", width=1.6, dash="dot"))
    )
    fig.update_layout(
        title=f"{symbol} — Net Strategy Equity vs. Buy & Hold",
        yaxis_title="Portfolio Value (INR)",
        template="plotly_dark",
        margin=dict(t=45, b=20, l=20, r=20),
        height=360,
    )
    return fig
