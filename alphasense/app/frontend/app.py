"""AlphaSense Interactive Financial Intelligence Dashboard (Phase 9)."""

from __future__ import annotations

from pydantic import ValidationError
import streamlit as st

from alphasense import __version__
from alphasense.analysis.news_service import NewsIntelligenceService
from alphasense.analysis.service import StockAnalysisService
from alphasense.app.frontend.charts import (
    build_allocation_donut_chart,
    build_backtest_equity_chart,
    build_candlestick_chart,
    build_scenario_bar_chart,
    build_sector_bar_chart,
)
from alphasense.app.frontend.upstox_auth import (
    disconnect_upstox_session,
    get_session_upstox_provider,
    handle_query_param_callback,
    render_upstox_auth_form,
    render_upstox_welcome_banner,
)
from alphasense.app.frontend.user_auth import (
    get_current_user,
    render_admin_usage_tab,
    render_login_gate,
    render_sidebar_account_badge,
)
from alphasense.configs.settings import get_settings
from alphasense.core.auth import AuthService
from alphasense.core.cache import create_cache_backend
from alphasense.core.schemas import (
    InvestmentConstraints,
    InvestmentHorizon,
    LossLimitType,
    MarketCapPreference,
    MarketPreference,
    RiskPreference,
)
from alphasense.database.models import ConstraintProfileRecord
from alphasense.database.session import create_db_engine, create_session_factory, init_db
from alphasense.models.backtesting import BacktestRequest, BacktestingService
from alphasense.models.forecasting import ForecastingService
from alphasense.portfolio.schemas import OptimizationStrategy
from alphasense.portfolio.service import PortfolioRecommendationService
from alphasense.portfolio.simulator import (
    MonteCarloSimulationRequest,
    PortfolioSimulatorService,
)
from alphasense.providers.base import Exchange
from alphasense.providers.service import MarketDataService
from alphasense.providers.universe import CURATED_INDIAN_UNIVERSE
from alphasense.risk.service import RiskEngineService

COMMON_NSE_SECTORS = sorted({s.sector for s in CURATED_INDIAN_UNIVERSE})


def apply_custom_theme() -> None:
    """Apply clean dark-slate financial styling to the Streamlit dashboard."""
    st.markdown(
        """
        <style>
        .main-header {
            padding: 1rem 1.25rem;
            border-radius: 12px;
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            border: 1px solid #334155;
            color: #f8fafc;
            margin-bottom: 1rem;
        }
        .badge-live {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            background-color: #14532d;
            color: #86efac;
            font-size: 0.8rem;
            font-weight: 600;
        }
        .badge-delayed {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            background-color: #78350f;
            color: #fde68a;
            font-size: 0.8rem;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def _get_services() -> dict[str, object]:
    """Initialize and cache backend services cleanly for interactive Streamlit reruns."""
    settings = get_settings()
    engine = create_db_engine(settings.database_url)
    init_db(engine)
    session_factory = create_session_factory(engine)
    cache = create_cache_backend(settings.redis_url)

    market_service = MarketDataService(cache=cache)
    analysis_service = StockAnalysisService(
        market_service=market_service,
        cache=cache,
        risk_free_rate_annual=settings.risk_free_rate_annual,
    )
    risk_service = RiskEngineService(
        market_service=market_service,
        risk_free_rate_annual=settings.risk_free_rate_annual,
    )
    portfolio_service = PortfolioRecommendationService(
        analysis_service=analysis_service,
        risk_free_rate_annual=settings.risk_free_rate_annual,
    )
    simulator_service = PortfolioSimulatorService(
        market_service=market_service,
        risk_free_rate_annual=settings.risk_free_rate_annual,
    )
    forecast_service = ForecastingService(market_service=market_service)
    news_service = NewsIntelligenceService(cache=cache, settings=settings)
    backtest_service = BacktestingService(
        market_service=market_service,
        risk_free_rate_annual=settings.risk_free_rate_annual,
    )
    auth_service = AuthService(session_factory=session_factory)
    admin_pw = settings.admin_password.get_secret_value().strip()
    if settings.admin_username.strip() and len(admin_pw) >= 6:
        auth_service.ensure_admin_user(
            username=settings.admin_username,
            password=admin_pw,
            full_name="Workspace Admin",
        )

    return {
        "settings": settings,
        "cache": cache,
        "session_factory": session_factory,
        "auth": auth_service,
        "market": market_service,
        "analysis": analysis_service,
        "risk": risk_service,
        "portfolio": portfolio_service,
        "simulator": simulator_service,
        "forecast": forecast_service,
        "news": news_service,
        "backtest": backtest_service,
    }


def render_app() -> None:
    """Render the full 6-section AlphaSense Quantitative Investment Dashboard."""
    st.set_page_config(
        page_title="AlphaSense — AI-Powered Stock Intelligence",
        page_icon="📈",
        layout="wide",
    )
    apply_custom_theme()

    services = _get_services()
    settings = services["settings"]
    cache = services["cache"]
    auth_service: AuthService = services["auth"]

    # Require username/password login so the owner knows who signed in and time spent.
    current_user = get_current_user()
    if current_user is None:
        st.markdown(
            f"""
            <div class="main-header">
                <h2 style="margin:0;">AlphaSense — AI-Powered Stock Intelligence &amp; Risk-First Investing</h2>
                <p style="margin:0.35rem 0 0 0; color:#94a3b8;">
                    Version {__version__} | Indian Equities (NSE &amp; BSE, {settings.market_timezone})
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_login_gate(auth_service)
        return

    elapsed_seconds = auth_service.record_heartbeat(
        current_user.session_uuid,
        increment_interactions=True,
    )

    # Process Upstox OAuth2 ?code=...&state=... redirect inside this visitor's session.
    handle_query_param_callback(settings, cache=cache)
    upstox = get_session_upstox_provider(settings, cache=cache)
    has_market_token = bool(settings.upstox_market_token.get_secret_value().strip())

    freshness_badge = (
        '<span class="badge-live">Upstox Live Connected</span>'
        if upstox.is_authenticated
        else (
            '<span class="badge-live">Upstox Market Feed Ready</span>'
            if has_market_token
            else '<span class="badge-delayed">Research Mode: Delayed Market Feed</span>'
        )
    )

    st.markdown(
        f"""
        <div class="main-header">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                <div>
                    <h2 style="margin:0;">AlphaSense — AI-Powered Stock Intelligence &amp; Risk-First Investing</h2>
                    <p style="margin:0.35rem 0 0 0; color:#94a3b8;">
                        Version {__version__} | Indian Equities (NSE &amp; BSE, {settings.market_timezone})
                    </p>
                </div>
                <div>{freshness_badge}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    flash = st.session_state.pop("auth_flash", None)
    if flash:
        st.success(flash)

    render_sidebar_account_badge(
        user=current_user,
        elapsed_seconds=elapsed_seconds,
        auth_service=auth_service,
        on_logout_cleanup=disconnect_upstox_session,
    )

    render_upstox_welcome_banner(settings, cache=cache, upstox=upstox)

    if "pending_capital_inr" in st.session_state:
        st.session_state["capital_inr_input"] = max(
            1_000.0,
            min(1_000_000_000.0, float(st.session_state.pop("pending_capital_inr"))),
        )
    st.session_state.setdefault("capital_inr_input", float(settings.default_capital_inr))

    with st.sidebar:
        st.header("Your Investment Constraints")
        st.caption("Enter your budget and maximum loss you can afford.")

        capital_inr = st.number_input(
            "Investment Capital (INR ₹)",
            min_value=1_000.0,
            max_value=1_000_000_000.0,
            step=5_000.0,
            key="capital_inr_input",
        )
        loss_mode = st.radio(
            "Specify Maximum Acceptable Loss In",
            options=["Percentage (%)", "Rupees (INR ₹)"],
            horizontal=True,
        )
        if loss_mode == "Percentage (%)":
            loss_limit_type = LossLimitType.PERCENTAGE
            max_loss_value = st.slider(
                "Maximum Acceptable Loss (%)",
                min_value=0.5,
                max_value=50.0,
                value=float(settings.default_max_loss_pct),
                step=0.5,
            )
        else:
            loss_limit_type = LossLimitType.INR
            default_inr = round(capital_inr * (settings.default_max_loss_pct / 100.0), 2)
            max_loss_value = st.number_input(
                "Maximum Acceptable Loss (INR ₹)",
                min_value=100.0,
                max_value=max(100.0, capital_inr - 1.0),
                value=min(default_inr, max(100.0, capital_inr - 1.0)),
                step=500.0,
            )

        horizon = st.selectbox(
            "Investment Horizon",
            options=list(InvestmentHorizon),
            index=3,
            format_func=lambda h: h.label,
        )
        risk_preference = st.selectbox(
            "Risk Preference",
            options=list(RiskPreference),
            index=1,
            format_func=lambda r: r.value.title(),
        )
        preferred_market = st.selectbox(
            "Preferred Exchange",
            options=list(MarketPreference),
            index=0,
            format_func=lambda m: m.value,
        )
        market_cap = st.selectbox(
            "Stock Size Preference",
            options=list(MarketCapPreference),
            index=0,
            format_func=lambda c: c.value.replace("_", " ").title(),
        )
        sectors = st.multiselect(
            "Sector Preferences (Optional)",
            options=COMMON_NSE_SECTORS,
        )
        strategy = st.selectbox(
            "Optimisation Method",
            options=list(OptimizationStrategy),
            index=0,
            format_func=lambda s: s.value.replace("_", " ").title(),
        )
        analyze_clicked = st.button("Analyse Market & Build Plan", type="primary", use_container_width=True)

    try:
        constraints = InvestmentConstraints(
            capital_inr=capital_inr,
            loss_limit_type=loss_limit_type,
            max_loss_value=max_loss_value,
            horizon=horizon,
            risk_preference=risk_preference,
            preferred_market=preferred_market,
            market_cap_preference=market_cap,
            sector_preferences=sectors,
        )
    except ValidationError as exc:
        st.error(f"Invalid investment constraints: {exc}")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Investment Capital", f"₹{constraints.capital_inr:,.0f}")
    c2.metric("Max Acceptable Loss", f"₹{constraints.max_loss_inr:,.0f}", f"-{constraints.max_loss_pct:.2f}%")
    c3.metric("Holding Window", f"{constraints.horizon.trading_days} sessions", constraints.horizon.value)
    c4.metric("Risk Profile", constraints.risk_preference.value.title(), constraints.preferred_market.value)

    if analyze_clicked:
        auth_service.log_activity(
            current_user.user_id,
            current_user.username,
            "analyze_market",
            f"capital={constraints.capital_inr:.0f}; max_loss={constraints.max_loss_inr:.0f}; horizon={constraints.horizon.value}",
        )
        with st.spinner("Scanning Indian equities, evaluating risk budgets, and optimising portfolio..."):
            rec = services["portfolio"].recommend_portfolio(
                constraints=constraints,
                strategy=strategy,
                max_holdings=6,
            )
            st.session_state["latest_recommendation"] = rec
            if rec.opportunity_found:
                alloc_map = {
                    opp.symbol: opp.estimated_investment_inr / rec.total_capital_inr
                    for opp in rec.opportunities
                }
                sim = services["simulator"].simulate(
                    MonteCarloSimulationRequest(
                        constraints=constraints,
                        allocations=alloc_map,
                        exchange=rec.exchange,
                        num_simulations=1500,
                    )
                )
                st.session_state["latest_simulation"] = sim
            else:
                st.session_state["latest_simulation"] = None

    tab_labels = [
        "A. Market Overview",
        "B. Opportunities",
        "C. Portfolio & Simulator",
        "D. News Intelligence",
        "E. Stock Explorer",
        "F. Tracker, Backtest & Upstox",
    ]
    if current_user.role == "admin":
        tab_labels.append("G. Admin Usage & Logs")
    tabs = st.tabs(tab_labels)
    tab_overview, tab_opps, tab_port, tab_news, tab_explorer, tab_tracker = tabs[:6]
    tab_admin = tabs[6] if current_user.role == "admin" else None

    with tab_overview:
        st.subheader("Today's Indian Market Overview")
        if st.button("Refresh Market Indices & Regime", key="btn_refresh_mkt"):
            with st.spinner("Fetching Nifty 50, Sensex, Bank Nifty, India VIX & sector breadth..."):
                st.session_state["market_benchmarks"] = services["market"].get_benchmarks_overview(period="1mo")
                st.session_state["market_context"] = services["analysis"].get_market_context(include_sectors=True)

        benchmarks_payload = st.session_state.get("market_benchmarks")
        if benchmarks_payload:
            snaps = benchmarks_payload.get("benchmarks", [])
            if snaps:
                cols = st.columns(len(snaps))
                for idx, snap in enumerate(snaps):
                    delta = f"{snap.change_pct:+.2f}%" if snap.change_pct is not None else None
                    cols[idx].metric(snap.name, f"{snap.last_value:,.2f}", delta)

        ctx = st.session_state.get("market_context")
        if ctx:
            st.info(f"**Market Regime:** {ctx.regime_label}")
            for note in ctx.macro_notes:
                st.caption(f"• {note}")
            if ctx.sector_performance:
                st.plotly_chart(build_sector_bar_chart(ctx.sector_performance), use_container_width=True)
        else:
            st.caption("Click **Refresh Market Indices & Regime** above to load live/delayed index snapshots.")

    with tab_opps:
        st.subheader("Your Risk-First Investment Opportunities")
        for line in constraints.explain_implications():
            st.info(line)
        rec = st.session_state.get("latest_recommendation")
        if rec is None:
            st.caption("Click **Analyse Market & Build Plan** in the left sidebar to rank opportunities.")
        elif not rec.opportunity_found:
            st.warning(rec.no_opportunity_reason or "No suitable opportunity satisfied your constraints.")
        else:
            rows = [
                {
                    "Rank": o.rank,
                    "Ticker": o.symbol,
                    "Price (₹)": o.current_price,
                    "Allocation (%)": o.suggested_allocation_pct,
                    "Shares": o.recommended_shares,
                    "Invested (₹)": o.estimated_investment_inr,
                    "Expected Return Range": f"{o.expected_return_low_pct:+.1f}% to {o.expected_return_high_pct:+.1f}%",
                    "Downside CVaR (₹)": o.downside_scenario_inr,
                    "Stop-Loss (₹)": o.stop_loss_price,
                    "Risk Score": o.risk_score,
                    "Confidence": o.confidence_level.value,
                    "Rationale": o.investment_rationale,
                }
                for o in rec.opportunities
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)

    with tab_port:
        st.subheader("Portfolio Recommendation & Scenario Simulator")
        rec = st.session_state.get("latest_recommendation")
        if rec is None:
            st.caption("Run **Analyse Market & Build Plan** in the sidebar to view your recommended portfolio.")
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Invested Equity", f"₹{rec.invested_equity_inr:,.0f}", f"{rec.invested_equity_pct:.1f}%")
            m2.metric("Cash Buffer", f"₹{rec.cash_allocation_inr:,.0f}", f"{rec.cash_allocation_pct:.1f}%")
            m3.metric("Expected Horizon P&L", f"₹{rec.portfolio_expected_pnl_inr:,.0f}", f"{rec.portfolio_expected_return_pct:+.2f}%")
            m4.metric("Modeled 95% CVaR", f"₹{rec.portfolio_downside_cvar_95_inr:,.0f}", f"Limit: ₹{constraints.max_loss_inr:,.0f}")

            if rec.opportunity_found:
                col_chart, col_notes = st.columns([1.1, 1.0])
                with col_chart:
                    st.plotly_chart(build_allocation_donut_chart(rec), use_container_width=True)
                with col_notes:
                    st.markdown("**Risk & Constraint Notes**")
                    for n in rec.summary_notes:
                        st.write(f"- {n}")
                    st.caption(rec.disclaimer)

            sim = st.session_state.get("latest_simulation")
            if sim:
                st.divider()
                st.markdown("### Monte Carlo Investment Scenario Simulator")
                s1, s2, s3 = st.columns(3)
                s1.metric("Probability of Any Loss", f"{sim.probability_of_loss_pct:.1f}%")
                s2.metric("Prob. of Breaching Max Loss", f"{sim.probability_of_breaching_max_loss_pct:.1f}%")
                s3.metric("Median Terminal Value", f"₹{sim.median_terminal_value_inr:,.0f}")
                st.plotly_chart(build_scenario_bar_chart(sim.scenarios), use_container_width=True)
                st.dataframe(
                    [s.model_dump() for s in sim.scenarios],
                    use_container_width=True,
                    hide_index=True,
                )
                st.caption(sim.disclaimer)

    with tab_news:
        st.subheader("Financial News Intelligence")
        news_query = st.text_input("Stock Symbol (leave blank for Market-Wide News)", value="")
        if st.button("Fetch & Summarize News", key="btn_news"):
            with st.spinner("Fetching headlines and running NLP sentiment analysis..."):
                if news_query.strip():
                    st.session_state["news_report"] = services["news"].get_stock_news_intelligence(news_query.strip())
                else:
                    st.session_state["news_report"] = services["news"].get_market_news_intelligence()
        news_rep = st.session_state.get("news_report")
        if news_rep:
            st.metric(
                f"Overall Sentiment ({news_rep.query_subject})",
                news_rep.overall_sentiment.value.title(),
                f"Score {news_rep.average_sentiment_score:+.2f} across {news_rep.article_count} articles",
            )
            for item in news_rep.summaries:
                with st.expander(f"[{item.sentiment.value.upper()}] {item.headline} — {item.source}"):
                    st.write(f"**Summary:** {item.summary}")
                    st.write(f"**Category:** `{item.event_category.value}` | **Impact:** {item.potential_market_impact}")
                    st.write(f"**Source:** {item.source_reference}")
            st.caption(news_rep.disclaimer)

    with tab_explorer:
        st.subheader("Stock Explorer (Technical, Fundamental, Risk & ML Forecast)")
        symbol_choice = st.selectbox(
            "Select Curated NSE/BSE Stock",
            options=[s.symbol for s in CURATED_INDIAN_UNIVERSE],
            index=0,
        )
        if st.button("Inspect Stock", key="btn_explore"):
            auth_service.log_activity(
                current_user.user_id,
                current_user.username,
                "explore_stock",
                symbol_choice,
            )
            exch = Exchange.BSE if preferred_market == MarketPreference.BSE else Exchange.NSE
            with st.spinner(f"Running full analysis, risk sizing, and ML forecast for {symbol_choice}..."):
                st.session_state["exp_hist"] = services["market"].get_historical_ohlcv(symbol_choice, exchange=exch, period="1y")
                st.session_state["exp_analysis"] = services["analysis"].analyze_stock(symbol_choice, exchange=exch, period="1y")
                st.session_state["exp_risk"] = services["risk"].assess_stock_risk(symbol_choice, constraints=constraints, exchange=exch)
                st.session_state["exp_forecast"] = services["forecast"].forecast_stock(symbol_choice, horizon=horizon, exchange=exch)

        if "exp_hist" in st.session_state and st.session_state["exp_hist"].symbol == symbol_choice:
            hist = st.session_state["exp_hist"]
            an = st.session_state["exp_analysis"]
            rk = st.session_state["exp_risk"]
            fc = st.session_state["exp_forecast"]

            st.plotly_chart(build_candlestick_chart(hist.to_dataframe(), symbol_choice), use_container_width=True)
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Composite Score", f"{an.composite_score:.1f}/100", an.composite_bias.value.title())
            k2.metric("RSI (14)", f"{an.technical.rsi_14 or 0:.1f}")
            k3.metric("Recommended Shares", f"{rk.position_sizing.recommended_shares}", f"SL ₹{rk.stop_loss.stop_loss_price:,.2f}")
            k4.metric("ML Expected Return", f"{fc.distribution.expected_return_pct:+.2f}%", f"P(>0): {fc.distribution.prob_positive_return:.0%}")

            with st.expander("ML Walk-Forward Model Comparison & Return Distribution"):
                st.write(fc.selection_rationale)
                st.dataframe([m.model_dump() for m in fc.model_comparison], use_container_width=True, hide_index=True)

    with tab_tracker:
        st.subheader("Portfolio Tracker, Strategy Backtesting & Upstox Account")
        col_bt, col_up = st.columns(2)
        with col_bt:
            bt_sym = st.text_input("Backtest Symbol", value="RELIANCE")
            if st.button("Run Transaction-Cost-Aware Backtest"):
                auth_service.log_activity(
                    current_user.user_id,
                    current_user.username,
                    "run_backtest",
                    bt_sym,
                )
                with st.spinner(f"Backtesting {bt_sym}..."):
                    st.session_state["bt_report"] = services["backtest"].run_backtest(
                        BacktestRequest(symbol=bt_sym, initial_capital_inr=constraints.capital_inr)
                    )
            bt = st.session_state.get("bt_report")
            if bt:
                st.metric("Net Strategy Return", f"{bt.total_return_pct:+.2f}%", f"vs Buy&Hold: {bt.excess_vs_buy_hold_pct:+.2f}%")
                st.caption(f"Total Brokerage/STT/Slippage Paid: ₹{bt.total_transaction_costs_inr:,.2f} across {bt.trades_executed} trades")
                st.plotly_chart(build_backtest_equity_chart(bt.equity_curve, bt.symbol), use_container_width=True)

        with col_up:
            st.markdown("**Upstox Account Sync**")
            if upstox.is_authenticated:
                try:
                    acct = upstox.get_account_summary()
                    if acct.connected and acct.funds:
                        st.success(acct.environment_note)
                        margin = acct.funds.available_margin_inr
                        st.metric("Available Margin", f"₹{margin:,.2f}")
                        if margin >= 1_000.0:
                            if st.button("Use Available Margin as Investment Capital", key="btn_use_upstox_margin"):
                                st.session_state["pending_capital_inr"] = float(margin)
                                st.rerun()
                        if acct.holdings:
                            st.dataframe([h.model_dump() for h in acct.holdings], use_container_width=True, hide_index=True)
                    else:
                        st.info(acct.environment_note)
                except Exception as exc:
                    st.error(f"Could not sync Upstox account (token may be expired or invalid): {exc}")
                if st.button("Disconnect Upstox", key="btn_tracker_disconnect_upstox"):
                    disconnect_upstox_session()
                    st.rerun()
            else:
                st.info("Not connected yet. Sign in below to sync your own Upstox margin & holdings.")
                render_upstox_auth_form(
                    settings,
                    cache=cache,
                    key_prefix="tracker",
                    show_skip_button=False,
                )

            if st.button("Save Current Constraint Plan to Database"):
                with services["session_factory"]() as db:
                    db.add(
                        ConstraintProfileRecord(
                            name=f"Plan ₹{constraints.capital_inr:,.0f}",
                            capital_inr=constraints.capital_inr,
                            loss_limit_type=constraints.loss_limit_type.value,
                            max_loss_value=constraints.max_loss_value,
                            max_loss_inr=constraints.max_loss_inr,
                            max_loss_pct=constraints.max_loss_pct,
                            horizon=constraints.horizon.value,
                            risk_preference=constraints.risk_preference.value,
                            preferred_market=constraints.preferred_market.value,
                            market_cap_preference=constraints.market_cap_preference.value,
                            sector_preferences_csv=",".join(constraints.sector_preferences),
                        )
                    )
                    db.commit()
                auth_service.log_activity(
                    current_user.user_id,
                    current_user.username,
                    "save_plan",
                    f"capital={constraints.capital_inr:.0f}; max_loss={constraints.max_loss_inr:.0f}",
                )
                st.success("Constraint profile saved.")

    if tab_admin is not None:
        with tab_admin:
            render_admin_usage_tab(auth_service)


if __name__ == "__main__":
    render_app()
