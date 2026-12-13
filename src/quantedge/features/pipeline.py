"""Strictly causal Polars feature engineering pipeline (zero TA-Lib C-dependencies)."""

import polars as pl

from quantedge.config import FeaturesConfig


def compute_features(
    prices: pl.DataFrame,
    benchmark: pl.DataFrame | None = None,
    cfg: FeaturesConfig | None = None,
) -> pl.DataFrame:
    """Compute causal technical, statistical, and cross-sectional features in Polars.

    Every feature at row (date=t, ticker=i) depends ONLY on prices/volumes <= t.
    The forward target ``fwd_return`` is shifted backward in time only as a label column
    and is never used as a feature.
    """
    cfg = cfg or FeaturesConfig()
    df = prices.sort(["ticker", "date"]).with_columns(
        [
            (pl.col("close") / pl.col("close").shift(1).over("ticker") - 1.0).alias("ret_1d"),
            (pl.col("high") - pl.col("low")).alias("hl_range"),
            (pl.col("close") - pl.col("open")).alias("co_diff"),
        ]
    )

    if benchmark is not None:
        df = df.join(
            benchmark.select(["date", "benchmark_return"]),
            on="date",
            how="left",
        )
    else:
        df = df.with_columns(pl.lit(0.0).alias("benchmark_return"))

    # Momentum & volatility features
    exprs: list[pl.Expr] = []
    for w in cfg.momentum_windows:
        exprs.append((pl.col("close") / pl.col("close").shift(w).over("ticker") - 1.0).alias(f"mom_{w}d"))
    for w in cfg.volatility_windows:
        exprs.append(pl.col("ret_1d").rolling_std(window_size=w).over("ticker").alias(f"vol_{w}d"))

    # Volume & range features
    vw = cfg.volume_window
    exprs.extend(
        [
            (
                pl.col("volume")
                / (pl.col("volume").rolling_mean(window_size=vw).over("ticker") + 1e-8)
            ).alias("rel_volume"),
            (
                (pl.col("close") - pl.col("close").rolling_mean(window_size=20).over("ticker"))
                / (pl.col("close").rolling_std(window_size=20).over("ticker") + 1e-8)
            ).alias("price_z_20d"),
            (pl.col("hl_range") / (pl.col("close") + 1e-8)).rolling_mean(window_size=14).over("ticker").alias("atr_pct_14d"),
            # Causal RSI approximation using rolling mean of gains/losses
            pl.col("ret_1d").clip(lower_bound=0.0).rolling_mean(window_size=cfg.rsi_window).over("ticker").alias("_avg_gain"),
            (-pl.col("ret_1d").clip(upper_bound=0.0)).rolling_mean(window_size=cfg.rsi_window).over("ticker").alias("_avg_loss"),
            # Rolling drawdown from causal 60d peak
            (
                pl.col("close") / (pl.col("close").rolling_max(window_size=60).over("ticker") + 1e-8) - 1.0
            ).alias("dd_60d"),
            # Causal rolling beta to benchmark
            (
                pl.rolling_cov(pl.col("ret_1d"), pl.col("benchmark_return"), window_size=60).over("ticker")
                / (pl.col("benchmark_return").rolling_var(window_size=60).over("ticker") + 1e-8)
            ).alias("beta_60d"),
        ]
    )

    df = df.with_columns(exprs).with_columns(
        (100.0 - 100.0 / (1.0 + pl.col("_avg_gain") / (pl.col("_avg_loss") + 1e-8))).alias("rsi_14")
    ).drop(["_avg_gain", "_avg_loss", "hl_range", "co_diff"])

    # Cross-sectional z-scores computed strictly within each date t (zero future leakage)
    cs_cols = ["mom_5d", "mom_20d", "vol_20d", "rel_volume", "rsi_14"]
    cs_exprs = [
        (
            (pl.col(c) - pl.col(c).mean().over("date"))
            / (pl.col(c).std().over("date") + 1e-8)
        ).alias(f"{c}_cs_z")
        for c in cs_cols
    ]
    df = df.with_columns(cs_exprs)

    # Forward return label (shifted -h, only used as target y, never as feature)
    h = cfg.forward_horizon_days
    df = df.with_columns(
        (pl.col("close").shift(-h).over("ticker") / pl.col("close") - 1.0).alias("fwd_return")
    ).with_columns(
        (pl.col("fwd_return") - pl.col("fwd_return").median().over("date")).alias("fwd_excess_return")
    )

    return df.sort(["date", "ticker"])


def get_feature_columns(df: pl.DataFrame) -> list[str]:
    """Return all model input feature column names (excluding identifiers and forward labels)."""
    excluded = {
        "date",
        "ticker",
        "sector",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "ret_1d",
        "benchmark_return",
        "fwd_return",
        "fwd_excess_return",
    }
    return [c for c in df.columns if c not in excluded]
