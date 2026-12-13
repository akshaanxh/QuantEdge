"""Portfolio optimization: Ledoit-Wolf Shrinkage MVO with turnover penalty & HRP."""

import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform
from sklearn.covariance import LedoitWolf

from quantedge.config import PortfolioConfig


def estimate_covariance(returns_matrix: np.ndarray) -> np.ndarray:
    """Estimate daily return covariance using Ledoit-Wolf shrinkage."""
    clean = np.nan_to_num(returns_matrix, nan=0.0)
    if clean.shape[0] < 10:
        n = clean.shape[1]
        return np.eye(n) * 1e-4
    lw = LedoitWolf().fit(clean)
    cov = lw.covariance_
    # Ensure strict positive definiteness
    cov = 0.5 * (cov + cov.T) + np.eye(cov.shape[0]) * 1e-7
    return cov


def optimize_mvo(
    mu: np.ndarray,
    cov: np.ndarray,
    prev_weights: np.ndarray,
    cfg: PortfolioConfig,
    gross_scale: float = 1.0,
) -> np.ndarray:
    """Mean-Variance Optimization with Ledoit-Wolf covariance and smooth L1 turnover penalty."""
    n = len(mu)
    if n == 0:
        return np.array([])

    target_gross = cfg.gross_exposure * gross_scale
    max_w = min(cfg.max_position_weight, target_gross)

    if cfg.long_short:
        bounds = [(-max_w, max_w) for _ in range(n)]
        # Dollar-neutral constraint: sum(w) == 0
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w)}]
        w0 = np.clip(mu - np.mean(mu), -max_w, max_w)
        gross0 = np.sum(np.abs(w0))
        if gross0 > 1e-8:
            w0 = w0 * (target_gross / gross0)
    else:
        bounds = [(0.0, max_w) for _ in range(n)]
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - target_gross}]
        w0 = np.full(n, target_gross / n)

    lam = cfg.risk_aversion
    gamma = cfg.turnover_penalty
    eps = 1e-6

    def objective(w: np.ndarray) -> float:
        ret_term = float(w @ mu)
        risk_term = float(lam * (w @ cov @ w))
        turnover_term = float(gamma * np.sum(np.sqrt((w - prev_weights) ** 2 + eps)))
        # Soft penalty to keep gross exposure near target_gross for long-short
        gross_pen = 0.5 * (np.sum(np.abs(w)) - target_gross) ** 2 if cfg.long_short else 0.0
        return -(ret_term - risk_term - turnover_term) + gross_pen

    res = minimize(
        objective,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 200, "ftol": 1e-7},
    )
    w_opt = res.x if res.success else w0

    if cfg.long_short:
        w_opt = w_opt - np.mean(w_opt)
        gross = np.sum(np.abs(w_opt))
        if gross > 1e-8:
            w_opt = w_opt * (target_gross / gross)
    else:
        w_opt = np.clip(w_opt, 0.0, max_w)
        s = np.sum(w_opt)
        if s > 1e-8:
            w_opt = w_opt * (target_gross / s)

    return w_opt


def _get_cluster_var(cov: np.ndarray, items: list[int]) -> float:
    sub_cov = cov[np.ix_(items, items)]
    inv_diag = 1.0 / np.maximum(np.diag(sub_cov), 1e-8)
    w = inv_diag / np.sum(inv_diag)
    return float(w @ sub_cov @ w)


def optimize_hrp(cov: np.ndarray, gross_scale: float = 1.0) -> np.ndarray:
    """Hierarchical Risk Parity (Lopez de Prado, 2016) long-only allocation."""
    n = cov.shape[0]
    if n == 1:
        return np.array([gross_scale])

    std = np.sqrt(np.maximum(np.diag(cov), 1e-10))
    corr = cov / np.outer(std, std)
    corr = np.clip(corr, -1.0, 1.0)
    dist = np.sqrt(np.maximum(0.5 * (1.0 - corr), 0.0))
    np.fill_diagonal(dist, 0.0)

    link = linkage(squareform(dist, checks=False), method="single")
    sort_ix = list(leaves_list(link))

    weights = np.ones(n, dtype=float)
    clusters = [sort_ix]
    while clusters:
        next_clusters: list[list[int]] = []
        for cluster in clusters:
            if len(cluster) > 1:
                mid = len(cluster) // 2
                left, right = cluster[:mid], cluster[mid:]
                v_left = _get_cluster_var(cov, left)
                v_right = _get_cluster_var(cov, right)
                alpha = 1.0 - v_left / (v_left + v_right + 1e-12)
                weights[left] *= alpha
                weights[right] *= 1.0 - alpha
                next_clusters.extend([left, right])
        clusters = next_clusters

    weights = weights / np.sum(weights) * gross_scale
    return weights


def construct_portfolio_weights(
    mu: np.ndarray,
    returns_window: np.ndarray,
    prev_weights: np.ndarray,
    cfg: PortfolioConfig,
    gross_scale: float = 1.0,
) -> np.ndarray:
    """Dispatch to configured portfolio optimizer."""
    n = len(mu)
    if n == 0:
        return np.array([])

    if cfg.optimizer == "equal_weight":
        return np.full(n, cfg.gross_exposure * gross_scale / n)

    cov = estimate_covariance(returns_window)
    if cfg.optimizer == "hrp":
        return optimize_hrp(cov, gross_scale=cfg.gross_exposure * gross_scale)

    return optimize_mvo(mu, cov, prev_weights, cfg, gross_scale=gross_scale)
