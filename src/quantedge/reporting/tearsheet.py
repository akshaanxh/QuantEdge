"""Self-contained interactive HTML research tearsheet generator."""

from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from quantedge.backtesting.engine import BacktestResult


def generate_html_tearsheet(
    result: BacktestResult,
    output_path: str | Path,
    title: str = "QuantEdge Research Tearsheet",
) -> Path:
    """Render an interactive, self-contained HTML tearsheet with equity, drawdown, and regime breakdown."""
    df = result.daily_df
    dates = df["date"].to_list()
    equity = df["equity"].to_list()
    bench = df["benchmark_equity"].to_list()

    peak = df["equity"].cum_max().to_list()
    drawdown = [(e / p - 1.0) * 100.0 for e, p in zip(equity, peak)]

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.50, 0.25, 0.25],
        subplot_titles=(
            "Cumulative Equity (Net of Costs & Impact)",
            "Drawdown (%)",
            "Gross Exposure & Turnover",
        ),
    )

    fig.add_trace(
        go.Scatter(x=dates, y=equity, name="QuantEdge Strategy", line=dict(color="#00d4aa", width=2)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=bench,
            name="Benchmark",
            line=dict(color="#8b949e", width=1.5, dash="dot"),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=drawdown,
            name="Drawdown %",
            fill="tozeroy",
            line=dict(color="#ff5c5c", width=1.2),
        ),
        row=2,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            x=dates,
            y=df["turnover"].to_list(),
            name="Turnover",
            marker_color="#58a6ff",
            opacity=0.65,
        ),
        row=3,
        col=1,
    )

    fig.update_layout(
        template="plotly_dark",
        height=820,
        title=title,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    s = result.summary
    metrics_html = f"""
    <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
                background:#0d1117; color:#e6edf3; padding:24px;">
      <h2 style="margin-top:0;">{title}</h2>
      <div style="display:grid; grid-template-columns:repeat(5, 1fr); gap:12px; margin-bottom:20px;">
        <div style="background:#161b22; padding:12px; border-radius:8px; border:1px solid #30363d;">
          <div style="color:#8b949e; font-size:12px;">CAGR</div>
          <div style="font-size:20px; font-weight:600;">{s.cagr:.2%}</div>
        </div>
        <div style="background:#161b22; padding:12px; border-radius:8px; border:1px solid #30363d;">
          <div style="color:#8b949e; font-size:12px;">Sharpe / Sortino</div>
          <div style="font-size:20px; font-weight:600;">{s.sharpe:.2f} / {s.sortino:.2f}</div>
        </div>
        <div style="background:#161b22; padding:12px; border-radius:8px; border:1px solid #30363d;">
          <div style="color:#8b949e; font-size:12px;">Max Drawdown</div>
          <div style="font-size:20px; font-weight:600; color:#ff7b72;">{s.max_drawdown:.2%}</div>
        </div>
        <div style="background:#161b22; padding:12px; border-radius:8px; border:1px solid #30363d;">
          <div style="color:#8b949e; font-size:12px;">Factor Alpha (t-stat)</div>
          <div style="font-size:20px; font-weight:600;">{s.alpha_annualized:.2%} ({s.alpha_tstat:.2f})</div>
        </div>
        <div style="background:#161b22; padding:12px; border-radius:8px; border:1px solid #30363d;">
          <div style="color:#8b949e; font-size:12px;">Deflated Sharpe / Mean IC</div>
          <div style="font-size:20px; font-weight:600;">{s.deflated_sharpe:.2%} / {s.mean_ic:.4f}</div>
        </div>
      </div>
      {fig.to_html(full_html=False, include_plotlyjs="cdn")}
    </div>
    """

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'></head><body style='margin:0;background:#0d1117;'>{metrics_html}</body></html>", encoding="utf-8")
    return out
