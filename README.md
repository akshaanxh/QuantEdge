<h1 align="center">QuantEdge</h1>

<p align="center">
  <em>Systematic Alpha Discovery · Causal Feature Engineering · Purged Walk-Forward Validation</em>
</p>

<p align="center">
  <a href="https://quantedge-research-desk.onrender.com"><img src="https://img.shields.io/badge/LIVE_TERMINAL-quantedge--research--desk.onrender.com-00e5a3?style=for-the-badge&logo=fastapi&logoColor=white" alt="Live Terminal" /></a>
  <a href=".github/workflows/ci.yml"><img src="https://img.shields.io/badge/CI-pytest%20%2B%20ruff-38bdf8?style=for-the-badge&logo=githubactions&logoColor=white" alt="CI" /></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-3776ab?style=for-the-badge&logo=python&logoColor=white" alt="Python" /></a>
  <a href="src/quantedge/features/pipeline.py"><img src="https://img.shields.io/badge/Data-Polars%20%2B%20DuckDB-ff6b35?style=for-the-badge" alt="Polars + DuckDB" /></a>
</p>

<p align="center">
  <strong>Live App:</strong> <a href="https://quantedge-research-desk.onrender.com">quantedge-research-desk.onrender.com</a> ·
  <strong>Swagger API:</strong> <a href="https://quantedge-research-desk.onrender.com/docs">/docs</a>
</p>

> *QuantEdge is not another retail "stock price predictor." It is an institutional-style quantitative ML research desk engineered to prevent look-ahead bias, survivorship bias, and backtest overfitting.*

---

## Live Preview

### Overview & Interactive Explainer (ELI5 vs. Institutional Quant)
![QuantEdge Front Page](docs/assets/frontpage.png)

### Live Research Terminal
![QuantEdge Research Terminal](docs/assets/terminal.png)

---

## What QuantEdge Does

QuantEdge answers the five core questions of a systematic equity research desk:

1. **Universe Integrity:** *Which assets were actually tradable on date `t`?* (Point-in-time filtering via DuckDB)
2. **Alpha Discovery:** *Which stocks are likely to outperform the cross-sectional median over the next `h` days?* (Ridge & LightGBM on causal Polars features)
3. **Regime Intelligence:** *Are we in a calm bull, sideways, or high-volatility stress regime?* (Causal 3-state GMM fit strictly on `≤ t`)
4. **Portfolio Construction:** *How do we turn noisy predictions into risk-budgeted, turnover-controlled weights?* (Grinold–Kahn calibration + Ledoit–Wolf Shrinkage MVO / HRP)
5. **Statistical Validation:** *Does the strategy survive transaction costs, market impact, factor attribution, and multiple-testing penalties?* (Purged Walk-Forward + Deflated Sharpe Ratio)

---

## System Architecture

```mermaid
flowchart LR
    A["1. Point-in-Time Data<br/>DuckDB + Parquet<br/>start_date <= t <= end_date"] --> B["2. Causal Feature Engine<br/>Polars Vectorized Pipeline<br/>Zero TA-Lib C-Deps"]
    B --> C["3. Alpha Models<br/>Ridge L2 + LightGBM"]
    A --> D["4. Regime Detector<br/>Causal 3-State GMM<br/>Fit Strictly <= t"]
    C --> E["5. Grinold-Kahn Signal<br/>mu = IC * vol * z"]
    E --> F["6. Portfolio Optimizer<br/>Ledoit-Wolf MVO + L1 / HRP"]
    D -->|Scales Gross Exposure| F
    F --> G["7. Purged Walk-Forward<br/>Next-Open + Market Impact"]
    G --> H["8. FastAPI + QuantEdge<br/>Research Terminal & Tearsheet"]
```

---

## Quantitative & ML Methodology

### 1. Bias Prevention (CI-Enforced)

| Bias Type | How Retail Repos Fail | How QuantEdge Prevents It |
| :--- | :--- | :--- |
| **Look-Ahead Bias** | Global z-score scaling or future-peeking rolling windows | [`test_features_have_zero_lookahead_bias`](tests/test_no_lookahead_bias.py) corrupts all prices `> t` and asserts features at `≤ t` are bit-for-bit identical |
| **Survivorship Bias** | Backtesting today's winners (AAPL, NVDA) back 10 years | DuckDB enforces `start_date <= date <= end_date` per ticker ([`loader.py`](src/quantedge/data/loader.py)) |
| **Label Overlap Leakage** | Standard K-fold on overlapping 5-day forward returns | Purged & embargoed walk-forward CV (`purge=5d`, `embargo=2d`) ([`engine.py`](src/quantedge/backtesting/engine.py)) |
| **Execution Unrealism** | Trading at `Close[t]` with zero slippage | Trades execute at `Open[t+1]` with linear bps fees + square-root market impact (`κ · Turnover^1.5`) |

### 2. Mathematical Formulations

**Cross-Sectional Relative Target:**

```math
y_{i,t} = R_{i,t \to t+5} - \operatorname{Median}\!\left(R_{\cdot,t \to t+5}\right)
```

**Grinold–Kahn Fundamental Law Calibration** *(market regime scales portfolio gross exposure rather than distorting cross-sectional stock rankings)*:

```math
\mu_{i,t} = \widehat{\text{IC}} \cdot \sigma_{i,t} \cdot z_{i,t}
```

**Ledoit–Wolf Shrinkage MVO with Smooth L1 Turnover Penalty:**

```math
\max_w \; w^T\mu - \lambda\, w^T\hat{\Sigma}_{\text{LW}} w - \gamma \sum_i \sqrt{(w_i - w_{\text{prev}, i})^2 + \epsilon} \quad \text{s.t.} \quad \sum_i w_i = 0,\; |w_i| \le w_{\max}
```

**Bailey–López de Prado Deflated Sharpe Ratio (DSR):**

```math
\text{DSR} = \Phi\!\left(\frac{\widehat{\text{SR}} - \mathbb{E}[\max \text{SR}_0(N_{\text{trials}})]}{\hat{\sigma}_{\text{SR}}(\text{skew}, \text{kurtosis})}\right)
```

---

## Empirical Ablation (Offline Sample Universe)

Reproduce this exact benchmark with `uv run quantedge ablate`:

| Strategy | CAGR | Sharpe | Max Drawdown | Factor α (t-stat) | Deflated Sharpe |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ridge + MVO** | **5.24%** | **0.61** | **-9.85%** | **0.94** | **13.8%** |
| LightGBM + MVO | -2.55% | -0.22 | -13.28% | -0.41 | 0.8% |
| Ensemble + MVO | -3.41% | -0.32 | -22.98% | -0.57 | 0.5% |
| Ensemble + HRP | -9.01% | -0.42 | -45.30% | -0.70 | 0.3% |

> **Why this matters:** On noisy daily equity returns, an L2-regularized linear baseline (`Ridge + MVO`) beats gradient-boosted trees out-of-sample. QuantEdge surfaces this honestly via DSR and factor attribution instead of hiding behind curve-fit hyperparameters.

---

## 60-Second Quickstart

```bash
# 1. Install dependencies (zero TA-Lib C-build issues)
uv sync --extra dev

# 2. Run look-ahead bias, PIT universe, and portfolio constraint tests
uv run pytest -v

# 3. Run purged walk-forward demo & generate standalone HTML tearsheet
uv run quantedge demo

# 4. Run 4-strategy ablation comparison
uv run quantedge ablate

# 5. Launch the FastAPI + QuantEdge Research Terminal
uv run quantedge dashboard
```

---

## REST API & Research Terminal

QuantEdge ships with a custom **Quant Terminal UI** (with an **Explain Like I'm 5** vs **Institutional Quant** front page) backed by FastAPI:

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/` | `GET` | QuantEdge Front Page & Interactive Research Terminal |
| `/api/backtest` | `POST` | Run purged walk-forward backtest with custom optimizer, models, `λ`, and `γ` |
| `/api/ablate` | `GET` | Return 4-strategy ablation comparison matrix |
| `/api/tearsheet` | `GET` | Generate & serve standalone Plotly HTML tearsheet |
| `/api/health` | `GET` | Service health check |
| `/docs` | `GET` | Interactive OpenAPI / Swagger documentation |

---

## Repository Layout

```text
QuantEdge/
├── config/default.yaml              # Universe, feature, model, portfolio & backtest config
├── docs/assets/                     # Live UI screenshots for documentation
├── src/quantedge/
│   ├── data/                        # Multi-regime PIT generator & DuckDB loader
│   ├── features/pipeline.py         # Strictly causal Polars feature engineering
│   ├── models/                      # Ridge, LightGBM & causal 3-state GMM regime detector
│   ├── signals/aggregator.py        # Grinold-Kahn signal-to-alpha calibration
│   ├── portfolio/optimizer.py       # Ledoit-Wolf MVO (L1 turnover) & HRP
│   ├── backtesting/                 # Purged walk-forward engine, DSR & factor attribution
│   ├── reporting/tearsheet.py       # Standalone HTML tearsheet generator
│   ├── api/main.py                  # FastAPI server & precomputed cache
│   └── cli.py                       # Typer CLI (demo, ablate, dashboard)
├── frontend/                        # QuantEdge Front Page (ELI5/Quant) & Research Terminal
├── tests/                           # Look-ahead bias, PIT, portfolio & API tests
├── Dockerfile & render.yaml         # One-click Render free-tier deployment
└── pyproject.toml                   # uv + ruff + pytest configuration
```
