"""QuantEdge 3-Page Research Dashboard (Streamlit + Plotly)."""

from pathlib import Path
import sys

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from quantedge.backtesting.engine import run_purged_walk_forward_backtest
from quantedge.config import load_config
from quantedge.data.loader import load_pit_market_data
from quantedge.features.pipeline import compute_features

st.set_page_config(page_title="QuantEdge Research Desk", layout="wide")
st.title("QuantEdge — Quantitative Research Desk")

page = st.sidebar.radio("Navigation", ["Performance & Attribution", "Regime & Risk", "Ablation Lab"])

cfg = load_config("config/default.yaml" if Path("config/default.yaml").exists() else None)
optimizer_choice = st.sidebar.selectbox("Portfolio Optimizer", ["mvo", "hrp", "equal_weight"])
long_short = st.sidebar.checkbox("Dollar-Neutral Long/Short", value=True)
cfg.portfolio.optimizer = optimizer_choice  # type: ignore[assignment]
cfg.portfolio.long_short = long_short


@st.cache_data(show_spinner="Running purged walk-forward backtest...")
def run_cached_backtest(opt: str, ls: bool):
    local_cfg = load_config("config/default.yaml" if Path("config/default.yaml").exists() else None)
    local_cfg.portfolio.optimizer = opt  # type: ignore[assignment]
    local_cfg.portfolio.long_short = ls
    prices, bench = load_pit_market_data("data/sample", generate_if_missing=True)
    feats = compute_features(prices, bench, local_cfg.features)
    return run_purged_walk_forward_backtest(feats, bench, local_cfg)


result = run_cached_backtest(optimizer_choice, long_short)
df = result.daily_df.to_pandas()
s = result.summary

if page == "Performance & Attribution":
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("CAGR", f"{s.cagr:.2%}")
    c2.metric("Sharpe Ratio", f"{s.sharpe:.2f}")
    c3.metric("Max Drawdown", f"{s.max_drawdown:.2%}")
    c4.metric("Factor Alpha (t-stat)", f"{s.alpha_annualized:.2%} ({s.alpha_tstat:.2f})")
    c5.metric("Deflated Sharpe", f"{s.deflated_sharpe:.1%}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["date"], y=df["equity"], name="QuantEdge", line=dict(width=2.5)))
    fig.add_trace(go.Scatter(x=df["date"], y=df["benchmark_equity"], name="Benchmark", line=dict(dash="dot")))
    fig.update_layout(title="Cumulative Out-of-Sample Equity", template="plotly_dark", height=420)
    st.plotly_chart(fig, use_container_width=True)

    if result.feature_importance:
        imp_df = pl.DataFrame(
            {"feature": list(result.feature_importance.keys()), "importance": list(result.feature_importance.values())}
        ).sort("importance", descending=True).head(12).to_pandas()
        st.plotly_chart(
            px.bar(imp_df, x="importance", y="feature", orientation="h", title="Top LightGBM Feature Importances (Avg Across Folds)", template="plotly_dark"),
            use_container_width=True,
        )

elif page == "Regime & Risk":
    st.subheader("Causal Market Regime & Exposure Scaling")
    fig_exp = px.scatter(
        df,
        x="date",
        y="gross_exposure",
        color="regime",
        title="Regime-Conditioned Gross Portfolio Exposure",
        template="plotly_dark",
    )
    st.plotly_chart(fig_exp, use_container_width=True)

    regime_stats = (
        result.daily_df.group_by("regime")
        .agg(
            [
                pl.len().alias("days"),
                (pl.col("net_return").mean() * 252).alias("ann_return"),
                (pl.col("net_return").std() * (252**0.5)).alias("ann_vol"),
                pl.col("turnover").mean().alias("avg_turnover"),
            ]
        )
        .to_pandas()
    )
    st.dataframe(regime_stats, use_container_width=True)

else:
    st.subheader("Model Ablation & Overfitting Diagnostics")
    st.write(
        "Use `uv run quantedge ablate` in the terminal to compare Ridge, LightGBM, Ensemble+MVO, and Ensemble+HRP side by side."
    )
    st.json(
        {
            "mean_rank_ic": round(s.mean_ic, 5),
            "ic_ir": round(s.ic_ir, 3),
            "beta_to_market": round(s.beta_market, 3),
            "information_ratio": round(s.information_ratio, 3),
            "avg_daily_turnover": round(s.avg_daily_turnover, 4),
        }
    )
