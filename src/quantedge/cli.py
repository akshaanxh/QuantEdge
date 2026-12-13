"""QuantEdge CLI — 1-command offline demo, ablation study, and dashboard launcher."""

import subprocess
import sys
from pathlib import Path

import typer

from quantedge.backtesting.engine import run_purged_walk_forward_backtest
from quantedge.config import load_config
from quantedge.data.loader import load_pit_market_data
from quantedge.features.pipeline import compute_features
from quantedge.reporting.tearsheet import generate_html_tearsheet

app = typer.Typer(help="QuantEdge — Leakage-tested quantitative research platform.")


@app.command()
def demo(
    config: Path = typer.Option(Path("config/default.yaml"), help="Path to YAML config."),
    data_dir: Path = typer.Option(Path("data/sample"), help="Directory for sample Parquet data."),
    out: Path = typer.Option(Path("artifacts/tearsheet.html"), help="Output HTML tearsheet path."),
) -> None:
    """Run a full offline purged walk-forward backtest and generate an HTML tearsheet."""
    cfg = load_config(config if config.exists() else None)
    typer.echo("1/4 Loading point-in-time market data...")
    prices, bench = load_pit_market_data(data_dir, generate_if_missing=True)

    typer.echo("2/4 Computing strictly causal Polars features...")
    feats = compute_features(prices, bench, cfg.features)

    typer.echo("3/4 Running purged walk-forward backtest...")
    result = run_purged_walk_forward_backtest(feats, bench, cfg)

    typer.echo("4/4 Writing interactive HTML tearsheet...")
    report_path = generate_html_tearsheet(result, out)
    result.daily_df.write_parquet(out.parent / "latest_backtest.parquet")

    s = result.summary
    typer.echo("\n=== QuantEdge Out-of-Sample Summary ===")
    typer.echo(f"CAGR:              {s.cagr:.2%}")
    typer.echo(f"Sharpe / Sortino:  {s.sharpe:.2f} / {s.sortino:.2f}")
    typer.echo(f"Max Drawdown:      {s.max_drawdown:.2%}")
    typer.echo(f"Market Alpha (t):  {s.alpha_annualized:.2%} (t={s.alpha_tstat:.2f}, beta={s.beta_market:.2f})")
    typer.echo(f"Mean Rank IC:      {s.mean_ic:.4f} (ICIR={s.ic_ir:.2f})")
    typer.echo(f"Deflated Sharpe:   {s.deflated_sharpe:.2%}")
    typer.echo(f"Avg Daily Turn:    {s.avg_daily_turnover:.2%}")
    typer.echo(f"Tearsheet saved:   {report_path}")


@app.command()
def ablate(
    config: Path = typer.Option(Path("config/default.yaml"), help="Path to YAML config."),
    data_dir: Path = typer.Option(Path("data/sample"), help="Directory for sample Parquet data."),
) -> None:
    """Run an ablation study: Ridge vs LightGBM vs Ensemble vs HRP."""
    cfg = load_config(config if config.exists() else None)
    prices, bench = load_pit_market_data(data_dir, generate_if_missing=True)
    feats = compute_features(prices, bench, cfg.features)

    experiments = [
        ("Ridge + MVO", ["ridge"], "mvo"),
        ("LightGBM + MVO", ["lightgbm"], "mvo"),
        ("Ensemble + MVO", ["ridge", "lightgbm"], "mvo"),
        ("Ensemble + HRP", ["ridge", "lightgbm"], "hrp"),
    ]

    typer.echo(f"{'Strategy':<18} {'CAGR':>8} {'Sharpe':>8} {'MaxDD':>8} {'Alpha(t)':>10} {'DSR':>8}")
    typer.echo("-" * 66)
    for label, models, opt in experiments:
        exp_cfg = cfg.model_copy(deep=True)
        exp_cfg.portfolio.optimizer = opt  # type: ignore[assignment]
        res = run_purged_walk_forward_backtest(feats, bench, exp_cfg, override_models=models)
        s = res.summary
        typer.echo(
            f"{label:<18} {s.cagr:>7.2%} {s.sharpe:>8.2f} {s.max_drawdown:>7.2%} "
            f"{s.alpha_tstat:>9.2f} {s.deflated_sharpe:>7.1%}"
        )


@app.command()
def dashboard(
    host: str = typer.Option("127.0.0.1", help="Host interface."),
    port: int = typer.Option(8000, help="Port to bind."),
) -> None:
    """Launch the QuantEdge Research Terminal (FastAPI + Interactive UI)."""
    subprocess.run(
        [sys.executable, "-m", "uvicorn", "quantedge.api.main:app", "--host", host, "--port", str(port)],
        check=True,
    )


if __name__ == "__main__":
    app()
