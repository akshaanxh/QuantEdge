"""Pydantic configuration models and YAML loader."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class UniverseConfig(BaseModel):
    name: str = "sample_us_equities_pit"
    min_history_days: int = 60
    point_in_time: bool = True


class FeaturesConfig(BaseModel):
    momentum_windows: list[int] = Field(default_factory=lambda: [5, 10, 20, 60])
    volatility_windows: list[int] = Field(default_factory=lambda: [5, 20, 60])
    volume_window: int = 20
    rsi_window: int = 14
    forward_horizon_days: int = 5


class ModelsConfig(BaseModel):
    alpha_models: list[str] = Field(default_factory=lambda: ["ridge", "lightgbm"])
    ensemble_weights: dict[str, float] = Field(
        default_factory=lambda: {"ridge": 0.4, "lightgbm": 0.6}
    )
    regime_n_states: int = 3
    regime_lookback_days: int = 252


class PortfolioConfig(BaseModel):
    optimizer: Literal["mvo", "hrp", "equal_weight"] = "mvo"
    long_short: bool = True
    gross_exposure: float = 1.0
    max_position_weight: float = 0.15
    risk_aversion: float = 2.0
    turnover_penalty: float = 0.0025
    regime_exposure_scale: dict[str, float] = Field(
        default_factory=lambda: {
            "LOW_VOL_BULL": 1.0,
            "SIDEWAYS": 0.75,
            "HIGH_VOL_STRESS": 0.40,
        }
    )


class BacktestConfig(BaseModel):
    train_window_days: int = 252
    step_days: int = 21
    purge_days: int = 5
    embargo_days: int = 2
    rebalance_frequency_days: int = 5
    execution_price: Literal["next_open", "next_close"] = "next_open"
    fee_bps: float = 2.0
    slippage_bps: float = 3.0
    market_impact_coeff: float = 0.10


class QuantEdgeConfig(BaseModel):
    universe: UniverseConfig = Field(default_factory=UniverseConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    portfolio: PortfolioConfig = Field(default_factory=PortfolioConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)


def load_config(path: str | Path | None = None) -> QuantEdgeConfig:
    """Load YAML configuration into a validated QuantEdgeConfig."""
    if path is None:
        return QuantEdgeConfig()
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return QuantEdgeConfig.model_validate(raw)
