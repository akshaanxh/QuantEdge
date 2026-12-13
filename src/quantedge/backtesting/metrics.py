"""Institutional performance, factor attribution, and overfitting metrics."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import kurtosis, norm, skew


@dataclass(frozen=True)
class PerformanceSummary:
    cagr: float
    annual_vol: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    information_ratio: float
    mean_ic: float
    ic_ir: float
    avg_daily_turnover: float
    alpha_annualized: float
    beta_market: float
    alpha_tstat: float
    deflated_sharpe: float


def compute_deflated_sharpe(
    returns: np.ndarray,
    n_trials: int = 10,
    periods_per_year: int = 252,
) -> float:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR).

    Returns probability [0, 1] that observed Sharpe exceeds the expected maximum
    false-discovery Sharpe across `n_trials` strategy configurations.
    """
    n = len(returns)
    if n < 30:
        return 0.0
    std = float(np.std(returns, ddof=1))
    if std < 1e-12:
        return 0.0

    sr_daily = float(np.mean(returns)) / std
    sr_ann = sr_daily * np.sqrt(periods_per_year)

    # Expected max Sharpe under null hypothesis across n_trials
    euler_gamma = 0.5772156649
    if n_trials <= 1:
        sr_zero = 0.0
    else:
        z1 = norm.ppf(1.0 - 1.0 / n_trials)
        z2 = norm.ppf(1.0 - 1.0 / (n_trials * np.e))
        sr_zero = np.sqrt(1.0 / periods_per_year) * ((1.0 - euler_gamma) * z1 + euler_gamma * z2) * np.sqrt(periods_per_year)

    sk = float(skew(returns))
    ku = float(kurtosis(returns, fisher=False))
    denom = max(1.0 - sk * sr_daily + ((ku - 1.0) / 4.0) * (sr_daily**2), 1e-8)
    sr_std = np.sqrt(denom / (n - 1)) * np.sqrt(periods_per_year)

    z_stat = (sr_ann - sr_zero) / max(sr_std, 1e-8)
    return float(norm.cdf(z_stat))


def compute_factor_attribution(
    strat_returns: np.ndarray,
    bench_returns: np.ndarray,
    periods_per_year: int = 252,
) -> tuple[float, float, float]:
    """OLS regression: r_strat = alpha + beta * r_bench + eps.

    Returns (annualized_alpha, beta, alpha_tstat).
    """
    n = len(strat_returns)
    if n < 10 or np.std(bench_returns) < 1e-12:
        return 0.0, 0.0, 0.0

    X = np.column_stack([np.ones(n), bench_returns])
    coef, _, _, _ = np.linalg.lstsq(X, strat_returns, rcond=None)
    alpha_d, beta = float(coef[0]), float(coef[1])

    resid = strat_returns - X @ coef
    s2 = float(np.sum(resid**2) / max(n - 2, 1))
    cov_coef = s2 * np.linalg.inv(X.T @ X)
    se_alpha = float(np.sqrt(max(cov_coef[0, 0], 1e-16)))
    t_stat = alpha_d / se_alpha

    return alpha_d * periods_per_year, beta, t_stat


def compute_performance_summary(
    strat_returns: np.ndarray,
    bench_returns: np.ndarray,
    ic_series: np.ndarray,
    turnover_series: np.ndarray,
    n_trials: int = 6,
) -> PerformanceSummary:
    """Compute comprehensive institutional backtest metrics."""
    r = np.nan_to_num(strat_returns, nan=0.0)
    b = np.nan_to_num(bench_returns, nan=0.0)
    n = len(r)

    cum = np.cumprod(1.0 + r)
    cagr = float(cum[-1] ** (252.0 / max(n, 1)) - 1.0) if n > 0 else 0.0
    ann_vol = float(np.std(r, ddof=1) * np.sqrt(252.0)) if n > 1 else 0.0
    sharpe = float((np.mean(r) / np.std(r, ddof=1)) * np.sqrt(252.0)) if np.std(r, ddof=1) > 1e-12 else 0.0

    downside = r[r < 0.0]
    down_std = float(np.std(downside, ddof=1)) if len(downside) > 1 else 0.0
    sortino = float((np.mean(r) / down_std) * np.sqrt(252.0)) if down_std > 1e-12 else 0.0

    peak = np.maximum.accumulate(cum) if n > 0 else np.array([1.0])
    dd = cum / peak - 1.0 if n > 0 else np.array([0.0])
    max_dd = float(np.min(dd))
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-8 else 0.0

    excess = r - b
    ir = float((np.mean(excess) / np.std(excess, ddof=1)) * np.sqrt(252.0)) if np.std(excess, ddof=1) > 1e-12 else 0.0

    valid_ic = ic_series[~np.isnan(ic_series)] if len(ic_series) > 0 else np.array([])
    mean_ic = float(np.mean(valid_ic)) if len(valid_ic) > 0 else 0.0
    ic_std = float(np.std(valid_ic, ddof=1)) if len(valid_ic) > 1 else 0.0
    ic_ir = float(mean_ic / ic_std) if ic_std > 1e-12 else 0.0

    avg_turnover = float(np.mean(turnover_series)) if len(turnover_series) > 0 else 0.0
    alpha_ann, beta_mkt, alpha_t = compute_factor_attribution(r, b)
    dsr = compute_deflated_sharpe(r, n_trials=n_trials)

    return PerformanceSummary(
        cagr=cagr,
        annual_vol=ann_vol,
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown=max_dd,
        calmar=calmar,
        information_ratio=ir,
        mean_ic=mean_ic,
        ic_ir=ic_ir,
        avg_daily_turnover=avg_turnover,
        alpha_annualized=alpha_ann,
        beta_market=beta_mkt,
        alpha_tstat=alpha_t,
        deflated_sharpe=dsr,
    )
