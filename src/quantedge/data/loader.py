"""Point-in-time market data loader with DuckDB validation and optional yfinance ingestion."""

from pathlib import Path

import duckdb
import polars as pl

from quantedge.data.sample_generator import generate_sample_market_data


def load_pit_market_data(
    data_dir: str | Path,
    generate_if_missing: bool = True,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Load OHLCV prices and benchmark, enforcing point-in-time universe membership via DuckDB.

    Only rows where ``date BETWEEN pit.start_date AND pit.end_date`` are retained,
    eliminating survivorship bias when historical constituent ranges are provided.
    """
    data_path = Path(data_dir)
    prices_file = data_path / "sample_prices.parquet"
    pit_file = data_path / "sample_pit_universe.parquet"
    bench_file = data_path / "sample_benchmark.parquet"

    if not prices_file.exists():
        if not generate_if_missing:
            raise FileNotFoundError(f"Market data not found in {data_path}")
        generate_sample_market_data(output_path=data_path)

    con = duckdb.connect()
    try:
        if pit_file.exists():
            query = f"""
            SELECT p.*
            FROM read_parquet('{prices_file.as_posix()}') AS p
            INNER JOIN read_parquet('{pit_file.as_posix()}') AS u
              ON p.ticker = u.ticker
             AND p.date >= u.start_date
             AND p.date <= u.end_date
            WHERE p.close > 0 AND p.volume >= 0
            ORDER BY p.date, p.ticker
            """
        else:
            query = f"""
            SELECT *
            FROM read_parquet('{prices_file.as_posix()}')
            WHERE close > 0 AND volume >= 0
            ORDER BY date, ticker
            """
        prices_df = pl.from_arrow(con.execute(query).to_arrow_table())
        bench_df = pl.from_arrow(
            con.execute(
                f"SELECT * FROM read_parquet('{bench_file.as_posix()}') ORDER BY date"
            ).to_arrow_table()
        )
    finally:
        con.close()

    # Deduplicate (date, ticker) defensively
    prices_df = prices_df.unique(subset=["date", "ticker"], keep="last").sort(["date", "ticker"])
    return prices_df, bench_df
