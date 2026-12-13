<div align="center">

# QuantEdge

**Institutional-Grade Quantitative Research Desk & Purged Walk-Forward Backtester**

[![CI](https://img.shields.io/badge/CI-pytest%20%2B%20ruff-00d4aa?style=for-the-badge)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776ab?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)
[![Polars](https://img.shields.io/badge/Engine-Polars%20%2B%20DuckDB-ff6b35?style=for-the-badge)](src/quantedge/features/pipeline.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-8b949e?style=for-the-badge)](pyproject.toml)

*Not another naive stock-price predictor — a leakage-tested, regime-aware systematic research pipeline.*

</div>

---

## Philosophy: Why Most ML Trading Repos Fail

Most open-source ML trading projects fail institutional scrutiny because they optimize for impressive-looking equity curves rather than statistical validity. **QuantEdge** is engineered around five non-negotiable quantitative principles:

1. **Zero Look-Ahead Bias (CI-Enforced):** [`test_features_have_zero_lookahead_bias`](tests/test_no_lookahead_bias.py) corrupts all future prices ($> t$) and asserts that features at time $t$ remain bit-for-bit identical.
2. **Survivorship-Bias-Free Universe (DuckDB PIT):** Historical membership windows (`start_date <= date <= end_date`) are enforced at query time via DuckDB.
3. **Purged & Embargoed Walk-Forward CV:** Prevents label-overlap leakage on $h$-day forward returns by purging and embargoing samples across train/test boundaries.
4. **Grinold–Kahn Alpha Calibration:** Raw cross-sectional scores are converted to expected returns via $\mu_i = \text{IC} \cdot \sigma_i \cdot z_i$, while market regime detection scales **portfolio risk budget** rather than distorting individual stock rankings.
5. **Honest Overfitting Diagnostics:** Every run reports Market Factor Attribution ($\alpha$ $t$-stat, $\beta$), Rank IC / ICIR, and the **Deflated Sharpe Ratio (DSR)**.

---

## System Architecture

```mermaid
flowchart LR
    A["Point-in-Time Data<br/>(DuckDB + Parquet)"] --> B["Causal Feature Engine<br/>(Polars, Zero TA-Lib)"]
    B --> C["Alpha Models<br/>(Ridge · LightGBM)"]
    A --> D["Regime Detector<br/>(Causal 3-State GMM)"]
    C --> E["Grinold-Kahn Signal<br/>μ = IC · σ · z"]
    E --> F["Portfolio Optimizer<br/>(Ledoit-Wolf MVO + L1 / HRP)"]
    D -->|Gross Exposure Scale| F
    F --> G["Purged Walk-Forward<br/>Next-Open + Market Impact"]
    G --> H["HTML Tearsheet &<br/>Streamlit Research Desk"]
```

---

## Mathematical Foundation

| Component | Formulation | Purpose |
| :--- | :--- | :--- |
| **Cross-Sectional Target** | $y_{i,t} = R_{i,t \to t+5} - \operatorname{Median}(R_{\cdot,t \to t+5})$ | Isolate idiosyncratic relative alpha |
| **Signal Calibration** | $\mu_{i,t} = \widehat{\text{IC}} \cdot \sigma_{i,t} \cdot z_{i,t}$ | Map dimensionless ranks to return space |
| **Shrinkage MVO** | $\max_w \; w^T\mu - \lambda w^T\hat{\Sigma}_{\text{LW}} w - \gamma \|w - w_{\text{prev}}\|_1$ | Control estimation error & turnover |
| **Transaction Costs** | $\text{Cost}_t = \text{Turnover}_t \cdot (\text{Fee} + \text{Slip}) + \kappa \cdot \text{Turnover}_t^{1.5}$ | Penalize excessive rebalancing & impact |
| **Deflated Sharpe** | $\text{DSR} = \Phi\!\left(\frac{\widehat{\text{SR}} - \mathbb{E}[\max \text{SR}_0]}{\hat{\sigma}_{\text{SR}}}\right)$ | Adjust Sharpe for multiple testing |

---

## Empirical Ablation (Offline Sample Universe)

Run `uv run quantedge ablate` to reproduce this table on the bundled multi-regime, point-in-time dataset:

| Strategy | CAGR | Sharpe | Max Drawdown | Factor $\alpha$ ($t$-stat) | Deflated Sharpe |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ridge + MVO** | **5.24%** | **0.61** | **-9.85%** | **0.94** | **13.8%** |
| LightGBM + MVO | -2.55% | -0.22 | -13.28% | -0.41 | 0.8% |
| Ensemble + MVO | -3.41% | -0.32 | -22.98% | -0.57 | 0.5% |
| Ensemble + HRP | -9.01% | -0.42 | -45.30% | -0.70 | 0.3% |

> **Research Finding:** On noisy daily equity data, an $L_2$-regularized linear baseline (`Ridge + MVO`) outperforms tree ensembles out-of-sample—demonstrating why rigorous baselines and deflated metrics matter more than model complexity.

---

## 60-Second Offline Quickstart

No API keys, no `TA-Lib` C-library headaches, and no external downloads required.

```bash
# 1. Install dependencies
uv sync --extra dev

# 2. Run look-ahead bias & portfolio constraint tests
uv run pytest -v

# 3. Run purged walk-forward backtest + generate interactive HTML tearsheet
uv run quantedge demo

# 4. Compare Ridge, LightGBM, Ensemble+MVO, and HRP side by side
uv run quantedge ablate

# 5. Launch the 3-page Streamlit + Plotly Research Desk
uv run quantedge dashboard
```

---

## Project Structure

```text
QuantEdge/
├── config/default.yaml              # Universe, feature, model, portfolio & backtest config
├── src/quantedge/
│   ├── data/
│   │   ├── sample_generator.py      # Multi-regime PIT synthetic equity generator
│   │   └── loader.py                # DuckDB point-in-time Parquet loader
│   ├── features/pipeline.py         # Causal Polars momentum, vol, RSI, beta & CS-zscore
│   ├── models/
│   │   ├── alpha.py                 # Ridge baseline & LightGBM alpha models
│   │   └── regime.py                # Causal 3-state GMM regime detector
│   ├── signals/aggregator.py        # Grinold-Kahn signal-to-expected-return engine
│   ├── portfolio/optimizer.py       # Ledoit-Wolf MVO (with L1 turnover) & HRP
│   ├── backtesting/
│   │   ├── engine.py                # Purged & embargoed walk-forward simulator
│   │   └── metrics.py               # Sharpe, Factor Alpha t-stat, DSR, Rank IC
│   ├── reporting/tearsheet.py       # Self-contained Plotly HTML tearsheet
│   └── cli.py                       # Typer CLI (demo, ablate, dashboard)
├── dashboard/app.py                 # 3-page Streamlit + Plotly research desk
├── tests/
│   ├── test_no_lookahead_bias.py    # Strict causality & PIT survivorship tests
│   └── test_portfolio_and_backtest.py
├── Dockerfile                       # Containerized Streamlit deployment
└── railway.toml                     # One-command Railway hosting config
```
