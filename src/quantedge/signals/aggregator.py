"""Signal aggregation using Grinold-Kahn Fundamental Law (alpha = IC * vol * z_score)."""

import numpy as np


def cross_sectional_zscore(scores: np.ndarray) -> np.ndarray:
    """Standardize scores cross-sectionally at a single timestamp."""
    if len(scores) < 2:
        return np.zeros_like(scores, dtype=float)
    mean = float(np.nanmean(scores))
    std = float(np.nanstd(scores))
    if std < 1e-12:
        return np.zeros_like(scores, dtype=float)
    z = (scores - mean) / std
    return np.clip(np.nan_to_num(z, nan=0.0), -3.0, 3.0)


def aggregate_signals_to_expected_returns(
    model_predictions: dict[str, np.ndarray],
    model_weights: dict[str, float],
    asset_vols: np.ndarray,
    estimated_ic: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine normalized model predictions into expected returns (mu).

    Follows Grinold-Kahn: E[r_i] = IC * sigma_i * z_i.
    Regime adjustment is intentionally NOT mixed into cross-sectional stock alpha;
    instead, regime scales portfolio-level gross exposure and risk aversion.
    """
    n_assets = len(asset_vols)
    blended_z = np.zeros(n_assets, dtype=float)
    total_w = 0.0

    for name, preds in model_predictions.items():
        w = float(model_weights.get(name, 1.0))
        blended_z += w * cross_sectional_zscore(preds)
        total_w += w

    if total_w > 0:
        blended_z /= total_w

    blended_z = cross_sectional_zscore(blended_z)
    safe_vols = np.maximum(np.nan_to_num(asset_vols, nan=0.015), 1e-4)
    mu = estimated_ic * safe_vols * blended_z
    return mu, blended_z
