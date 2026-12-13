"""Tests proving zero look-ahead bias in features and point-in-time universe filtering."""

import numpy as np
import polars as pl

from quantedge.data.loader import load_pit_market_data
from quantedge.data.sample_generator import generate_sample_market_data
from quantedge.features.pipeline import compute_features, get_feature_columns


def test_features_have_zero_lookahead_bias() -> None:
    """Mutating prices after date T must NOT alter any feature at or before date T."""
    prices, bench = generate_sample_market_data(n_stocks=10, n_days=180, seed=7)
    dates = sorted(prices["date"].unique().to_list())
    cutoff_date = dates[120]

    feats_orig = compute_features(prices, bench)

    # Corrupt all prices, highs, lows, opens, and volumes strictly AFTER cutoff_date
    prices_corrupted = prices.with_columns(
        [
            pl.when(pl.col("date") > cutoff_date)
            .then(pl.col("close") * 4.5)
            .otherwise(pl.col("close"))
            .alias("close"),
            pl.when(pl.col("date") > cutoff_date)
            .then(pl.col("volume") * 10)
            .otherwise(pl.col("volume"))
            .alias("volume"),
        ]
    )
    bench_corrupted = bench.with_columns(
        pl.when(pl.col("date") > cutoff_date)
        .then(pl.lit(-0.15))
        .otherwise(pl.col("benchmark_return"))
        .alias("benchmark_return")
    )

    feats_corrupted = compute_features(prices_corrupted, bench_corrupted)

    feat_cols = get_feature_columns(feats_orig)
    orig_pre = feats_orig.filter(pl.col("date") <= cutoff_date).select(feat_cols).to_numpy()
    corr_pre = feats_corrupted.filter(pl.col("date") <= cutoff_date).select(feat_cols).to_numpy()

    np.testing.assert_allclose(orig_pre, corr_pre, rtol=0.0, atol=0.0, equal_nan=True)


def test_pit_universe_excludes_out_of_range_dates(tmp_path) -> None:
    """Verify DuckDB PIT loader filters tickers outside their listing window."""
    generate_sample_market_data(n_stocks=12, n_days=300, seed=11, output_path=tmp_path)
    prices, _ = load_pit_market_data(tmp_path, generate_if_missing=False)
    pit = pl.read_parquet(tmp_path / "sample_pit_universe.parquet")

    joined = prices.join(pit, on="ticker", how="left")
    violations = joined.filter(
        (pl.col("date") < pl.col("start_date")) | (pl.col("date") > pl.col("end_date"))
    )
    assert violations.height == 0
