"""Generate a realistic, point-in-time multi-regime equity dataset for offline demos & tests."""

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

SECTORS = ["Tech", "Financials", "Healthcare", "Energy", "Industrials"]


def generate_sample_market_data(
    n_stocks: int = 24,
    n_days: int = 900,
    seed: int = 42,
    output_path: str | Path | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Generate synthetic OHLCV + point-in-time universe membership & factor returns.

    Includes:
    - 3 market regimes (low-vol bull, sideways, high-vol stress)
    - Staggered listing/delisting dates to test survivorship-bias-free PIT filtering
    - Weak persistent momentum + mean-reversion alpha embedded in noise
    """
    rng = np.random.default_rng(seed)

    # Build business days
    dates: list[date] = []
    cur = date(2021, 1, 4)
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += timedelta(days=1)

    # Regime path: 0=LOW_VOL_BULL, 1=SIDEWAYS, 2=HIGH_VOL_STRESS
    regimes = np.zeros(n_days, dtype=int)
    for t in range(1, n_days):
        if regimes[t - 1] == 0:
            regimes[t] = rng.choice([0, 1, 2], p=[0.985, 0.010, 0.005])
        elif regimes[t - 1] == 1:
            regimes[t] = rng.choice([0, 1, 2], p=[0.015, 0.970, 0.015])
        else:
            regimes[t] = rng.choice([0, 1, 2], p=[0.010, 0.025, 0.965])

    regime_drift = np.array([0.0006, 0.0001, -0.0012])
    regime_vol = np.array([0.008, 0.012, 0.025])

    mkt_ret = np.array([rng.normal(regime_drift[r], regime_vol[r]) for r in regimes])

    tickers = [f"EQ{idx:02d}" for idx in range(1, n_stocks + 1)]
    sectors = [SECTORS[i % len(SECTORS)] for i in range(n_stocks)]

    rows: list[dict] = []
    pit_rows: list[dict] = []

    for idx, (ticker, sector) in enumerate(zip(tickers, sectors)):
        beta = rng.uniform(0.7, 1.4)
        idio_vol = rng.uniform(0.010, 0.022)
        # Staggered entry/exit for 4 tickers to simulate PIT universe changes
        start_idx = 0 if idx < n_stocks - 2 else 120
        end_idx = n_days if idx != n_stocks - 3 else n_days - 150

        pit_rows.append(
            {
                "ticker": ticker,
                "sector": sector,
                "start_date": dates[start_idx],
                "end_date": dates[end_idx - 1],
            }
        )

        price = rng.uniform(40.0, 220.0)
        prev_idio = 0.0
        for t in range(start_idx, end_idx):
            # Subtle persistent signal + noise
            alpha_component = 0.08 * prev_idio if regimes[t] != 2 else -0.05 * prev_idio
            idio = rng.normal(alpha_component, idio_vol * (1.5 if regimes[t] == 2 else 1.0))
            ret = beta * mkt_ret[t] + idio
            prev_idio = idio

            open_p = price * (1.0 + rng.normal(0.0, 0.002))
            close_p = max(1.0, price * (1.0 + ret))
            high_p = max(open_p, close_p) * (1.0 + abs(rng.normal(0.0, 0.006)))
            low_p = min(open_p, close_p) * (1.0 - abs(rng.normal(0.0, 0.006)))
            vol_base = rng.uniform(8e5, 4e6) * (1.4 if regimes[t] == 2 else 1.0)
            volume = int(vol_base * (1.0 + 3.0 * abs(ret)))

            rows.append(
                {
                    "date": dates[t],
                    "ticker": ticker,
                    "sector": sector,
                    "open": round(float(open_p), 4),
                    "high": round(float(high_p), 4),
                    "low": round(float(low_p), 4),
                    "close": round(float(close_p), 4),
                    "volume": volume,
                }
            )
            price = close_p

    prices_df = pl.DataFrame(rows).sort(["date", "ticker"])
    pit_df = pl.DataFrame(pit_rows)

    benchmark_prices = 100.0 * np.cumprod(1.0 + mkt_ret)
    bench_df = pl.DataFrame(
        {
            "date": dates,
            "benchmark_close": np.round(benchmark_prices, 4),
            "benchmark_return": np.round(mkt_ret, 6),
        }
    )

    if output_path is not None:
        out = Path(output_path)
        out.mkdir(parents=True, exist_ok=True)
        prices_df.write_parquet(out / "sample_prices.parquet")
        pit_df.write_parquet(out / "sample_pit_universe.parquet")
        bench_df.write_parquet(out / "sample_benchmark.parquet")

    return prices_df, bench_df
