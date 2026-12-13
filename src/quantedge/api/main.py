"""FastAPI backend for the QuantEdge Research Terminal."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

import polars as pl
from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from quantedge.backtesting.engine import BacktestResult, run_purged_walk_forward_backtest
from quantedge.config import QuantEdgeConfig, load_config
from quantedge.data.loader import load_pit_market_data
from quantedge.features.pipeline import compute_features
from quantedge.reporting.tearsheet import generate_html_tearsheet

ROOT_DIR = Path(__file__).resolve().parents[3]
FRONTEND_DIR = ROOT_DIR / "frontend"
CONFIG_PATH = ROOT_DIR / "config" / "default.yaml"
DATA_DIR = ROOT_DIR / "data" / "sample"
PRECOMPUTED_PATH = DATA_DIR / "precomputed_api.json"

app = FastAPI(
    title="QuantEdge Research API",
    description="Purged walk-forward quantitative research & portfolio optimization API.",
    version="0.1.0",
)

if (FRONTEND_DIR / "static").exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR / "static")), name="static")


class BacktestRequest(BaseModel):
    optimizer: Literal["mvo", "hrp", "equal_weight"] = "mvo"
    long_short: bool = True
    risk_aversion: float = Field(default=2.0, ge=0.1, le=20.0)
    turnover_penalty: float = Field(default=0.0025, ge=0.0, le=0.05)
    models: list[Literal["ridge", "lightgbm"]] = Field(default_factory=lambda: ["ridge", "lightgbm"])


@lru_cache(maxsize=1)
def _get_base_data() -> tuple[pl.DataFrame, pl.DataFrame, QuantEdgeConfig]:
    cfg = load_config(CONFIG_PATH if CONFIG_PATH.exists() else None)
    prices, bench = load_pit_market_data(DATA_DIR, generate_if_missing=True)
    feats = compute_features(prices, bench, cfg.features)
    return feats, bench, cfg


@lru_cache(maxsize=32)
def _run_cached(
    optimizer: str,
    long_short: bool,
    risk_aversion: float,
    turnover_penalty: float,
    models_tuple: tuple[str, ...],
) -> BacktestResult:
    feats, bench, base_cfg = _get_base_data()
    cfg = base_cfg.model_copy(deep=True)
    cfg.portfolio.optimizer = optimizer  # type: ignore[assignment]
    cfg.portfolio.long_short = long_short
    cfg.portfolio.risk_aversion = risk_aversion
    cfg.portfolio.turnover_penalty = turnover_penalty
    return run_purged_walk_forward_backtest(feats, bench, cfg, override_models=list(models_tuple))


def _serialize_result(res: BacktestResult) -> dict:
    df = res.daily_df
    dates = [str(d) for d in df["date"].to_list()]
    equity = df["equity"].to_list()
    bench_eq = df["benchmark_equity"].to_list()
    peak = df["equity"].cum_max().to_list()
    drawdown = [round((e / p - 1.0) * 100.0, 4) for e, p in zip(equity, peak)]

    regime_stats = (
        df.group_by("regime")
        .agg(
            [
                pl.len().alias("days"),
                (pl.col("net_return").mean() * 252.0).alias("ann_return"),
                (pl.col("net_return").std() * (252.0**0.5)).alias("ann_vol"),
                pl.col("turnover").mean().alias("avg_turnover"),
            ]
        )
        .sort("days", descending=True)
        .to_dicts()
    )

    sorted_imp = sorted(res.feature_importance.items(), key=lambda x: x[1], reverse=True)[:12]
    s = res.summary
    return {
        "summary": {
            "cagr": s.cagr,
            "annual_vol": s.annual_vol,
            "sharpe": s.sharpe,
            "sortino": s.sortino,
            "max_drawdown": s.max_drawdown,
            "calmar": s.calmar,
            "information_ratio": s.information_ratio,
            "mean_ic": s.mean_ic,
            "ic_ir": s.ic_ir,
            "avg_daily_turnover": s.avg_daily_turnover,
            "alpha_annualized": s.alpha_annualized,
            "beta_market": s.beta_market,
            "alpha_tstat": s.alpha_tstat,
            "deflated_sharpe": s.deflated_sharpe,
        },
        "series": {
            "dates": dates,
            "equity": [round(float(x), 5) for x in equity],
            "benchmark_equity": [round(float(x), 5) for x in bench_eq],
            "drawdown_pct": drawdown,
            "turnover_pct": [round(float(x) * 100.0, 3) for x in df["turnover"].to_list()],
            "gross_exposure": [round(float(x), 3) for x in df["gross_exposure"].to_list()],
            "regime": df["regime"].to_list(),
        },
        "regime_breakdown": regime_stats,
        "feature_importance": [{"feature": k, "importance": v} for k, v in sorted_imp],
    }


@lru_cache(maxsize=1)
def _load_precomputed() -> dict:
    if PRECOMPUTED_PATH.exists():
        return json.loads(PRECOMPUTED_PATH.read_text(encoding="utf-8"))
    return {}


def precompute_defaults() -> Path:
    """Precompute default backtest & ablation payloads for instant cold-start serving."""
    default_bt = _serialize_result(_run_cached("mvo", True, 2.0, 0.0025, ("ridge", "lightgbm")))
    ablate_rows = _compute_ablation_rows()
    payload = {"default_backtest": default_bt, "ablation": ablate_rows}
    PRECOMPUTED_PATH.parent.mkdir(parents=True, exist_ok=True)
    PRECOMPUTED_PATH.write_text(json.dumps(payload), encoding="utf-8")
    return PRECOMPUTED_PATH


def _compute_ablation_rows() -> list[dict]:
    experiments = [
        ("Ridge + MVO", ("ridge",), "mvo"),
        ("LightGBM + MVO", ("lightgbm",), "mvo"),
        ("Ensemble + MVO", ("ridge", "lightgbm"), "mvo"),
        ("Ensemble + HRP", ("ridge", "lightgbm"), "hrp"),
    ]
    rows: list[dict] = []
    for label, models, opt in experiments:
        res = _run_cached(opt, True, 2.0, 0.0025, models)
        s = res.summary
        rows.append(
            {
                "strategy": label,
                "cagr": s.cagr,
                "sharpe": s.sharpe,
                "sortino": s.sortino,
                "max_drawdown": s.max_drawdown,
                "alpha_annualized": s.alpha_annualized,
                "alpha_tstat": s.alpha_tstat,
                "mean_ic": s.mean_ic,
                "deflated_sharpe": s.deflated_sharpe,
            }
        )
    return rows


@app.get("/api/health")
@app.get("/_stcore/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/backtest")
def run_backtest(req: BacktestRequest) -> dict:
    models = tuple(req.models) if req.models else ("ridge",)
    is_default = (
        req.optimizer == "mvo"
        and req.long_short is True
        and round(req.risk_aversion, 4) == 2.0
        and round(req.turnover_penalty, 5) == 0.0025
        and models == ("ridge", "lightgbm")
    )
    if is_default:
        cached = _load_precomputed().get("default_backtest")
        if cached is not None:
            return cached

    res = _run_cached(
        req.optimizer,
        req.long_short,
        round(req.risk_aversion, 4),
        round(req.turnover_penalty, 5),
        models,
    )
    return _serialize_result(res)


@app.get("/api/ablate")
def run_ablation() -> list[dict]:
    cached = _load_precomputed().get("ablation")
    if cached is not None:
        return cached
    return _compute_ablation_rows()


@app.get("/api/tearsheet", response_class=HTMLResponse)
def get_tearsheet(
    optimizer: Literal["mvo", "hrp", "equal_weight"] = "mvo",
    long_short: bool = True,
) -> HTMLResponse:
    res = _run_cached(optimizer, long_short, 2.0, 0.0025, ("ridge", "lightgbm"))
    out = ROOT_DIR / "artifacts" / "api_tearsheet.html"
    generate_html_tearsheet(res, out)
    return HTMLResponse(content=out.read_text(encoding="utf-8"))


@app.api_route("/", methods=["GET", "HEAD"])
def serve_index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")
