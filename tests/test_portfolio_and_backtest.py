"""Tests for portfolio optimization constraints, metrics, and end-to-end backtest."""

import numpy as np

from quantedge.backtesting.engine import run_purged_walk_forward_backtest
from quantedge.backtesting.metrics import compute_deflated_sharpe, compute_factor_attribution
from quantedge.config import PortfolioConfig, QuantEdgeConfig
from quantedge.data.sample_generator import generate_sample_market_data
from quantedge.features.pipeline import compute_features
from quantedge.portfolio.optimizer import construct_portfolio_weights


def test_mvo_long_short_constraints() -> None:
    rng = np.random.default_rng(123)
    n = 12
    rets = rng.normal(0.0, 0.015, size=(60, n))
    mu = rng.normal(0.0, 0.002, size=n)
    prev_w = np.zeros(n)
    cfg = PortfolioConfig(optimizer="mvo", long_short=True, gross_exposure=1.0, max_position_weight=0.15)

    w = construct_portfolio_weights(mu, rets, prev_w, cfg, gross_scale=0.8)
    assert len(w) == n
    assert abs(np.sum(w)) < 1e-6  # Dollar-neutral
    assert np.isclose(np.sum(np.abs(w)), 0.8, atol=1e-4)


def test_hrp_long_only_sums_to_gross_scale() -> None:
    rng = np.random.default_rng(456)
    rets = rng.normal(0.0, 0.015, size=(60, 8))
    cfg = PortfolioConfig(optimizer="hrp", gross_exposure=1.0)
    w = construct_portfolio_weights(np.zeros(8), rets, np.zeros(8), cfg, gross_scale=0.75)
    assert np.all(w >= 0.0)
    assert np.isclose(np.sum(w), 0.75, atol=1e-6)


def test_factor_attribution_and_dsr() -> None:
    rng = np.random.default_rng(99)
    bench = rng.normal(0.0003, 0.01, size=300)
    strat = 0.0005 + 0.5 * bench + rng.normal(0.0, 0.004, size=300)
    alpha_ann, beta, t_stat = compute_factor_attribution(strat, bench)
    assert 0.35 < beta < 0.65
    assert alpha_ann > 0.0
    assert t_stat > 1.5

    dsr = compute_deflated_sharpe(strat, n_trials=5)
    assert 0.0 <= dsr <= 1.0


def test_end_to_end_purged_backtest() -> None:
    prices, bench = generate_sample_market_data(n_stocks=14, n_days=420, seed=42)
    cfg = QuantEdgeConfig()
    cfg.backtest.train_window_days = 180
    cfg.backtest.step_days = 30
    feats = compute_features(prices, bench, cfg.features)
    res = run_purged_walk_forward_backtest(feats, bench, cfg)
    assert res.daily_df.height > 100
    assert np.isfinite(res.summary.sharpe)
    assert np.isfinite(res.summary.deflated_sharpe)
