"""Causal market regime detector fit strictly on historical market data."""

from dataclasses import dataclass

import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

REGIME_LABELS = ("LOW_VOL_BULL", "SIDEWAYS", "HIGH_VOL_STRESS")


@dataclass(frozen=True)
class RegimeState:
    label: str
    probabilities: dict[str, float]


class CausalRegimeDetector:
    """3-state Gaussian Mixture regime detector with deterministic vol-sorted state mapping.

    States are sorted by realized volatility (ascending) after fitting strictly on
    historical returns <= t, avoiding arbitrary cluster ID permutations across folds.
    """

    def __init__(self, n_states: int = 3, seed: int = 42) -> None:
        self.n_states = n_states
        self.seed = seed
        self.scaler = StandardScaler()
        self.gmm = GaussianMixture(
            n_components=n_states,
            covariance_type="full",
            n_init=5,
            random_state=seed,
        )
        self._state_to_label: dict[int, str] = {}

    @staticmethod
    def _extract_market_features(mkt_returns: np.ndarray) -> np.ndarray:
        """Build causal 2D features: [20d rolling return, 20d rolling vol]."""
        n = len(mkt_returns)
        feats = np.zeros((n, 2), dtype=float)
        for i in range(n):
            start = max(0, i - 19)
            window = mkt_returns[start : i + 1]
            feats[i, 0] = float(np.mean(window))
            feats[i, 1] = float(np.std(window)) if len(window) > 1 else 0.0
        return feats

    def fit(self, mkt_returns: np.ndarray) -> "CausalRegimeDetector":
        feats = self._extract_market_features(mkt_returns)
        valid = feats[20:] if len(feats) > 25 else feats
        scaled = self.scaler.fit_transform(valid)
        self.gmm.fit(scaled)

        # Map clusters deterministically by mean volatility feature (column 1)
        vols = self.gmm.means_[:, 1]
        order = np.argsort(vols)
        self._state_to_label = {
            int(cluster_id): REGIME_LABELS[min(rank, len(REGIME_LABELS) - 1)]
            for rank, cluster_id in enumerate(order)
        }
        return self

    def predict_latest(self, mkt_returns_window: np.ndarray) -> RegimeState:
        """Infer regime probabilities for the latest observation in `mkt_returns_window`."""
        if not self._state_to_label:
            return RegimeState(label="SIDEWAYS", probabilities={"SIDEWAYS": 1.0})

        feats = self._extract_market_features(mkt_returns_window)
        latest = self.scaler.transform(feats[-1:])
        probs_raw = self.gmm.predict_proba(latest)[0]

        probs: dict[str, float] = {lbl: 0.0 for lbl in REGIME_LABELS}
        for cid, p in enumerate(probs_raw):
            lbl = self._state_to_label[cid]
            probs[lbl] = probs.get(lbl, 0.0) + float(p)

        best_label = max(probs, key=lambda k: probs[k])
        return RegimeState(label=best_label, probabilities=probs)
