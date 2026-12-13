"""Purged & embargoed walk-forward backtesting engine."""

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from quantedge.backtesting.metrics import PerformanceSummary, compute_performance_summary
from quantedge.config import QuantEdgeConfig
from quantedge.features.pipeline import get_feature_columns
from quantedge.models.alpha import BaseAlphaModel, build_alpha_model
from quantedge.models.regime import CausalRegimeDetector
from quantedge.portfolio.optimizer import construct_portfolio_weights
from quantedge.signals.aggregator import aggregate_signals_to_expected_returns


@dataclass
class BacktestResult:
    daily_df: pl.DataFrame
    summary: PerformanceSummary
    feature_importance: dict[str, float]


def run_purged_walk_forward_backtest(
    features_df: pl.DataFrame,
    benchmark_df: pl.DataFrame,
    cfg: QuantEdgeConfig,
    override_models: list[str] | None = None,
) -> BacktestResult:
    """Execute a strictly causal, purged walk-forward backtest.

    Timeline per fold:
    - Train on [fold_start - train_window, fold_start - purge_days - embargo_days]
    - Predict on [fold_start, fold_start + step_days)
    - Rebalance every `rebalance_frequency_days`
    - Execute at `next_open` (or `next_close`) with bps fee + slippage + impact.
    """
    feat_cols = get_feature_columns(features_df)
    model_names = override_models or cfg.models.alpha_models

    # Precompute next-day execution return: (Open[t+2]/Open[t+1] - 1) for next_open, or Close[t+1]/Close[t] - 1
    df = features_df.sort(["ticker", "date"])
    if cfg.backtest.execution_price == "next_open":
        df = df.with_columns(
            (pl.col("open").shift(-2).over("ticker") / pl.col("open").shift(-1).over("ticker") - 1.0).alias(
                "exec_ret_1d"
            )
        )
    else:
        df = df.with_columns(
            (pl.col("close").shift(-1).over("ticker") / pl.col("close") - 1.0).alias("exec_ret_1d")
        )

    dates = sorted(df["date"].unique().to_list())
    bench_map = dict(
        zip(
            benchmark_df["date"].to_list(),
            benchmark_df["benchmark_return"].to_list(),
        )
    )

    train_win = cfg.backtest.train_window_days
    purge_gap = cfg.backtest.purge_days + cfg.backtest.embargo_days
    step = cfg.backtest.step_days

    if len(dates) <= train_win + purge_gap + 5:
        raise ValueError("Not enough trading days for the configured train_window + purge_gap.")

    # Pivot daily returns matrix for fast covariance estimation
    ret_pivot = (
        df.select(["date", "ticker", "ret_1d"])
        .pivot(on="ticker", index="date", values="ret_1d")
        .sort("date")
    )

    # State across walk-forward
    prev_weights_map: dict[str, float] = {}
    daily_records: list[dict] = []
    ic_list: list[float] = []
    turnover_list: list[float] = []
    feat_imp_accum: dict[str, float] = {c: 0.0 for c in feat_cols}
    n_folds = 0

    fold_indices = range(train_win + purge_gap, len(dates) - 2, step)

    for fold_idx in fold_indices:
        train_end_idx = fold_idx - purge_gap
        train_start_idx = max(0, train_end_idx - train_win)
        train_dates = set(dates[train_start_idx:train_end_idx])
        test_end_idx = min(fold_idx + step, len(dates) - 2)
        test_dates = dates[fold_idx:test_end_idx]

        train_df = df.filter(pl.col("date").is_in(train_dates)).drop_nulls(subset=["fwd_excess_return"])
        if train_df.height < 100:
            continue

        X_train = train_df.select(feat_cols).to_numpy()
        y_train = train_df["fwd_excess_return"].to_numpy()

        # Fit alpha models strictly on purged train window
        fitted_models: dict[str, BaseAlphaModel] = {}
        for m_name in model_names:
            model = build_alpha_model(m_name).fit(X_train, y_train)
            fitted_models[m_name] = model
            if m_name == "lightgbm" and hasattr(model, "model"):
                imps = model.model.feature_importances_
                total_imp = float(np.sum(imps)) or 1.0
                for col, imp in zip(feat_cols, imps):
                    feat_imp_accum[col] += float(imp) / total_imp
        n_folds += 1

        # Fit causal regime detector strictly on market returns <= train_end_idx
        mkt_hist = np.array([bench_map.get(d, 0.0) for d in dates[:train_end_idx]], dtype=float)
        regime_det = CausalRegimeDetector(n_states=cfg.models.regime_n_states).fit(mkt_hist)

        # Simulate day-by-day within test fold
        for day_offset, cur_date in enumerate(test_dates):
            cur_global_idx = fold_idx + day_offset
            day_df = df.filter(pl.col("date") == cur_date)
            if day_df.height < 3:
                continue

            cur_tickers = day_df["ticker"].to_list()
            X_day = day_df.select(feat_cols).to_numpy()
            vols_day = day_df["vol_20d"].fill_null(0.015).to_numpy()
            fwd_actual = day_df["fwd_excess_return"].to_numpy()
            exec_rets = day_df["exec_ret_1d"].fill_null(0.0).to_numpy()

            # Model inference
            preds_by_model = {name: m.predict(X_day) for name, m in fitted_models.items()}
            mu, blended_z = aggregate_signals_to_expected_returns(
                preds_by_model,
                cfg.models.ensemble_weights,
                vols_day,
            )

            # Rank IC (Spearman) where forward actual is non-null
            valid_mask = ~np.isnan(fwd_actual)
            if np.sum(valid_mask) >= 5:
                corr, _ = spearmanr(blended_z[valid_mask], fwd_actual[valid_mask])
                ic_list.append(float(corr) if not np.isnan(corr) else np.nan)
            else:
                ic_list.append(np.nan)

            # Causal regime inference using returns up to cur_date
            mkt_to_date = np.array([bench_map.get(d, 0.0) for d in dates[: cur_global_idx + 1]], dtype=float)
            regime_state = regime_det.predict_latest(mkt_to_date)
            gross_scale = cfg.portfolio.regime_exposure_scale.get(regime_state.label, 0.75)

            # Rebalance on schedule
            if day_offset % cfg.backtest.rebalance_frequency_days == 0:
                prev_w_vec = np.array([prev_weights_map.get(t, 0.0) for t in cur_tickers], dtype=float)
                cov_start = max(0, cur_global_idx - 60)
                cov_dates = set(dates[cov_start : cur_global_idx + 1])
                ret_win_df = ret_pivot.filter(pl.col("date").is_in(cov_dates)).select(cur_tickers)
                ret_win = ret_win_df.to_numpy()

                target_w = construct_portfolio_weights(
                    mu=mu,
                    returns_window=ret_win,
                    prev_weights=prev_w_vec,
                    cfg=cfg.portfolio,
                    gross_scale=gross_scale,
                )
                turnover = float(np.sum(np.abs(target_w - prev_w_vec)))
                new_weights_map = {t: float(w) for t, w in zip(cur_tickers, target_w)}
            else:
                target_w = np.array([prev_weights_map.get(t, 0.0) for t in cur_tickers], dtype=float)
                turnover = 0.0
                new_weights_map = {t: float(w) for t, w in zip(cur_tickers, target_w)}

            # Transaction costs: fee + slippage + square-root market impact
            linear_bps = (cfg.backtest.fee_bps + cfg.backtest.slippage_bps) / 10000.0
            impact_cost = cfg.backtest.market_impact_coeff * 0.001 * (turnover ** 1.5)
            total_cost = turnover * linear_bps + impact_cost

            gross_ret = float(np.dot(target_w, exec_rets))
            net_ret = gross_ret - total_cost

            prev_weights_map = new_weights_map
            turnover_list.append(turnover)
            daily_records.append(
                {
                    "date": cur_date,
                    "gross_return": gross_ret,
                    "net_return": net_ret,
                    "benchmark_return": float(bench_map.get(cur_date, 0.0)),
                    "turnover": turnover,
                    "regime": regime_state.label,
                    "gross_exposure": float(np.sum(np.abs(target_w))),
                }
            )

    daily_df = pl.DataFrame(daily_records).sort("date")
    if daily_df.height == 0:
        raise RuntimeError("Backtest produced zero trading days.")

    daily_df = daily_df.with_columns(
        [
            (1.0 + pl.col("net_return")).cum_prod().alias("equity"),
            (1.0 + pl.col("benchmark_return")).cum_prod().alias("benchmark_equity"),
        ]
    )

    summary = compute_performance_summary(
        strat_returns=daily_df["net_return"].to_numpy(),
        bench_returns=daily_df["benchmark_return"].to_numpy(),
        ic_series=np.array(ic_list, dtype=float),
        turnover_series=np.array(turnover_list, dtype=float),
    )

    if n_folds > 0:
        feat_imp = {k: round(v / n_folds, 4) for k, v in feat_imp_accum.items()}
    else:
        feat_imp = {}

    return BacktestResult(daily_df=daily_df, summary=summary, feature_importance=feat_imp)
