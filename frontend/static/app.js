// ==================== EXPLAINER CONTENT (ELI5 vs QUANT) ====================
const EXPLAIN_CONTENT = {
  eli5: {
    subtitle: "Simple everyday analogies — no finance degree or math required!",
    shieldSubtitle: "How QuantEdge makes sure it's actually smart and not just lucky or cheating.",
    pipeline: [
      {
        step: "01 · STOCK LIST",
        icon: "🏪",
        title: "Fair Lemonade Stand Contest",
        body: "Instead of only looking at the biggest, most famous shops today, we include old shops that closed too—so we don't cheat by only studying winners."
      },
      {
        step: "02 · CLUES",
        icon: "🔎",
        title: "No Peeking at Tomorrow",
        body: "To guess which stocks will do well next week, our robot only reads yesterday's and today's clues—it is strictly forbidden from peeking at tomorrow's newspaper."
      },
      {
        step: "03 · WEATHER CHECK",
        icon: "⛈️",
        title: "Sunny vs. Stormy Market",
        body: "A weather detector checks if the stock market is calm and sunny or stormy and scary. In a storm, we shrink our bets to stay safe!"
      },
      {
        step: "04 · SMART BASKET",
        icon: "🧺",
        title: "Don't Bet All Candy on One Jar",
        body: "Instead of putting all your allowance into one favorite stock, our optimizer spreads it across different companies and avoids trading too often."
      },
      {
        step: "05 · REAL SCORE",
        icon: "🚌",
        title: "Counting Candy After Bus Fare",
        body: "Every trade costs a little bus fare (fees & slippage). We check how much profit is left AFTER paying all fares—and test if it was skill or just luck."
      }
    ],
    biases: [
      {
        tag: "NO PEEKING",
        title: "Look-Ahead Bias",
        body: "Our automated test scrambles future prices and proves today's robot answers stay 100% identical."
      },
      {
        tag: "NO CHERRY-PICKING",
        title: "Survivorship Bias",
        body: "Stocks only enter the contest on the day they actually existed—just like real life."
      },
      {
        tag: "TIME GAP",
        title: "Overlapping Clues",
        body: "We leave a buffer gap between study days and test days so answers don't leak across."
      },
      {
        tag: "HONEST GRADE",
        title: "Lucky Guess Check",
        body: "If you try 100 guesses, one looks lucky. We penalize luck using the Deflated Sharpe Ratio."
      }
    ]
  },
  quant: {
    subtitle: "Institutional systematic research pipeline: causal Polars features, purged CV, and shrinkage optimization.",
    shieldSubtitle: "Every stage is engineered to eliminate the four classic backtest-overfitting failure modes.",
    pipeline: [
      {
        step: "01 · PIT UNIVERSE",
        icon: "🗄️",
        title: "DuckDB Point-in-Time Filter",
        body: "Enforces `start_date <= date <= end_date` per ticker at query time on Parquet storage, eliminating survivorship bias."
      },
      {
        step: "02 · CAUSAL FEATURES",
        icon: "⚡",
        title: "Polars Vectorized Alpha",
        body: "Computes causal momentum, vol, RSI, drawdown, rolling beta, and cross-sectional z-scores without TA-Lib C-dependencies."
      },
      {
        step: "03 · REGIME & SIGNAL",
        icon: "📈",
        title: "Grinold–Kahn + 3-State GMM",
        body: "Calibrates Ridge/LightGBM predictions via μ = IC · σ · z. A causal GMM scales portfolio gross exposure by market volatility regime."
      },
      {
        step: "04 · OPTIMIZATION",
        icon: "⚖️",
        title: "Ledoit-Wolf MVO & HRP",
        body: "Maximizes wᵀμ - λwᵀΣ_LW w - γ‖w - w_prev‖₁ with dollar-neutral constraints, benchmarked against Hierarchical Risk Parity."
      },
      {
        step: "05 · VALIDATION",
        icon: "🛡️",
        title: "Purged WF + Deflated Sharpe",
        body: "Executes at Next-Open with bps + κ·Turnover^1.5 impact, reporting OLS Factor α (t-stat), Rank IC, and Deflated Sharpe Ratio."
      }
    ],
    biases: [
      {
        tag: "CI-ENFORCED",
        title: "Zero Look-Ahead Bias",
        body: "`test_features_have_zero_lookahead_bias` mutates all prices > t and asserts features ≤ t are bit-for-bit identical."
      },
      {
        tag: "DUCKDB PIT",
        title: "Survivorship-Free Universe",
        body: "Historical listing/delisting windows prevent hindsight selection of today's mega-cap winners."
      },
      {
        tag: "PURGE + EMBARGO",
        title: "No Label-Overlap Leakage",
        body: "Walk-forward folds purge 5d forward-return overlaps and apply a 2d embargo before out-of-sample evaluation."
      },
      {
        tag: "DSR & FACTOR α",
        title: "Multiple-Testing Control",
        body: "Bailey–López de Prado Deflated Sharpe Ratio and market factor OLS t-stats expose curve-fit strategies."
      }
    ]
  }
};

function renderExplainer(mode) {
  const cfg = EXPLAIN_CONTENT[mode];
  document.getElementById("explain-subtitle").textContent = cfg.subtitle;
  document.getElementById("shield-subtitle").textContent = cfg.shieldSubtitle;

  document.getElementById("pipeline-cards").innerHTML = cfg.pipeline
    .map(
      (c) => `
      <div class="panel panel-glow rounded-xl p-4 flex flex-col justify-between transition">
        <div>
          <div class="flex items-center justify-between mb-2">
            <span class="mono text-[10px] tracking-wider text-emerald-400 font-semibold">${c.step}</span>
            <span class="text-lg">${c.icon}</span>
          </div>
          <h3 class="text-sm font-bold text-white mb-1.5">${c.title}</h3>
          <p class="text-xs text-slate-300 leading-relaxed">${c.body}</p>
        </div>
      </div>`
    )
    .join("");

  document.getElementById("bias-cards").innerHTML = cfg.biases
    .map(
      (b) => `
      <div class="rounded-xl bg-slate-900/75 border border-slate-800 p-4 space-y-1.5">
        <span class="mono text-[10px] px-2 py-0.5 rounded bg-sky-500/10 text-sky-300 border border-sky-500/20">${b.tag}</span>
        <h4 class="text-sm font-semibold text-white pt-1">${b.title}</h4>
        <p class="text-xs text-slate-400 leading-relaxed">${b.body}</p>
      </div>`
    )
    .join("");
}

// ==================== VIEW & MODE NAVIGATION ====================
function switchPrimaryView(viewName) {
  const landing = document.getElementById("view-landing");
  const terminal = document.getElementById("view-terminal");
  const navLanding = document.getElementById("nav-landing");
  const navTerminal = document.getElementById("nav-terminal");

  if (viewName === "terminal") {
    landing.classList.add("hidden");
    terminal.classList.remove("hidden");
    navTerminal.classList.add("nav-active");
    navTerminal.classList.remove("text-slate-300");
    navLanding.classList.remove("nav-active");
    navLanding.classList.add("text-slate-300");
    window.dispatchEvent(new Event("resize"));
  } else {
    terminal.classList.add("hidden");
    landing.classList.remove("hidden");
    navLanding.classList.add("nav-active");
    navLanding.classList.remove("text-slate-300");
    navTerminal.classList.remove("nav-active");
    navTerminal.classList.add("text-slate-300");
  }
}

document.getElementById("nav-landing").addEventListener("click", () => switchPrimaryView("landing"));
document.getElementById("nav-terminal").addEventListener("click", () => switchPrimaryView("terminal"));
document.getElementById("cta-launch-terminal").addEventListener("click", () => switchPrimaryView("terminal"));
document.getElementById("cta-view-ablation").addEventListener("click", () => {
  switchPrimaryView("terminal");
  document.querySelector('[data-tab="ablation"]').click();
});

document.getElementById("mode-eli5").addEventListener("click", () => {
  document.getElementById("mode-eli5").className = "explain-mode-btn px-4 py-2 rounded-lg text-xs font-bold transition bg-amber-400 text-slate-950 shadow";
  document.getElementById("mode-quant").className = "explain-mode-btn px-4 py-2 rounded-lg text-xs font-bold transition text-slate-300 hover:text-white";
  renderExplainer("eli5");
});

document.getElementById("mode-quant").addEventListener("click", () => {
  document.getElementById("mode-quant").className = "explain-mode-btn px-4 py-2 rounded-lg text-xs font-bold transition bg-emerald-400 text-slate-950 shadow";
  document.getElementById("mode-eli5").className = "explain-mode-btn px-4 py-2 rounded-lg text-xs font-bold transition text-slate-300 hover:text-white";
  renderExplainer("quant");
});

// ==================== RESEARCH TERMINAL & PLOTLY ====================
const plotlyLayoutBase = {
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "rgba(0,0,0,0)",
  font: { family: "Inter, sans-serif", color: "#cbd5e1", size: 11 },
  margin: { l: 50, r: 20, t: 38, b: 36 },
  xaxis: { gridcolor: "rgba(51,65,85,0.35)", zeroline: false },
  yaxis: { gridcolor: "rgba(51,65,85,0.35)", zeroline: false },
};

const fmtPct = (v, d = 2) => `${(v * 100).toFixed(d)}%`;
const fmtNum = (v, d = 2) => Number(v).toFixed(d);

function setColorClass(el, val) {
  el.classList.remove("text-emerald-400", "text-rose-400", "text-slate-100");
  if (val > 0) el.classList.add("text-emerald-400");
  else if (val < 0) el.classList.add("text-rose-400");
  else el.classList.add("text-slate-100");
}

function renderKPIs(s) {
  const cagrEl = document.getElementById("kpi-cagr");
  cagrEl.textContent = fmtPct(s.cagr);
  setColorClass(cagrEl, s.cagr);

  const sharpeEl = document.getElementById("kpi-sharpe");
  sharpeEl.textContent = `${fmtNum(s.sharpe)} / ${fmtNum(s.sortino)}`;
  setColorClass(sharpeEl, s.sharpe);

  document.getElementById("kpi-mdd").textContent = fmtPct(s.max_drawdown);

  const alphaEl = document.getElementById("kpi-alpha");
  alphaEl.textContent = `${fmtPct(s.alpha_annualized)} (${fmtNum(s.alpha_tstat)})`;
  setColorClass(alphaEl, s.alpha_annualized);

  document.getElementById("kpi-dsr").textContent = fmtPct(s.deflated_sharpe, 1);
  document.getElementById("kpi-ic").textContent = `${fmtNum(s.mean_ic, 3)} / ${fmtPct(s.avg_daily_turnover, 1)}`;
}

function renderCharts(data) {
  const ser = data.series;

  Plotly.newPlot(
    "chart-equity",
    [
      {
        x: ser.dates,
        y: ser.equity,
        name: "QuantEdge (Net)",
        type: "scatter",
        mode: "lines",
        line: { color: "#00e5a3", width: 2.3 },
      },
      {
        x: ser.dates,
        y: ser.benchmark_equity,
        name: "Market Benchmark",
        type: "scatter",
        mode: "lines",
        line: { color: "#64748b", width: 1.5, dash: "dot" },
      },
    ],
    {
      ...plotlyLayoutBase,
      title: { text: "Out-of-Sample Cumulative Equity (Net of Fees & Market Impact)", font: { size: 13 } },
      hovermode: "x unified",
      legend: { orientation: "h", x: 0, y: 1.12 },
    },
    { responsive: true, displayModeBar: false }
  );

  Plotly.newPlot(
    "chart-drawdown",
    [
      {
        x: ser.dates,
        y: ser.drawdown_pct,
        name: "Drawdown %",
        type: "scatter",
        fill: "tozeroy",
        fillcolor: "rgba(244, 63, 94, 0.18)",
        line: { color: "#f43f5e", width: 1.4 },
      },
    ],
    {
      ...plotlyLayoutBase,
      title: { text: "Underwater Drawdown (%)", font: { size: 13 } },
    },
    { responsive: true, displayModeBar: false }
  );

  const imp = [...data.feature_importance].reverse();
  if (imp.length > 0) {
    Plotly.newPlot(
      "chart-features",
      [
        {
          x: imp.map((d) => d.importance),
          y: imp.map((d) => d.feature),
          type: "bar",
          orientation: "h",
          marker: { color: "#38bdf8" },
        },
      ],
      {
        ...plotlyLayoutBase,
        margin: { l: 120, r: 20, t: 38, b: 36 },
        title: { text: "Top Causal Features (Avg Fold Importance)", font: { size: 13 } },
      },
      { responsive: true, displayModeBar: false }
    );
  } else {
    document.getElementById("chart-features").innerHTML =
      '<div class="h-full flex items-center justify-center text-xs text-slate-500">Feature importance shown when LightGBM is enabled.</div>';
  }

  const regimeColors = {
    LOW_VOL_BULL: "#00e5a3",
    SIDEWAYS: "#fbbf24",
    HIGH_VOL_STRESS: "#f43f5e",
  };
  const regimes = ["LOW_VOL_BULL", "SIDEWAYS", "HIGH_VOL_STRESS"];
  const traces = regimes.map((r) => {
    const idx = ser.regime.map((v, i) => (v === r ? i : -1)).filter((i) => i >= 0);
    return {
      x: idx.map((i) => ser.dates[i]),
      y: idx.map((i) => ser.gross_exposure[i]),
      mode: "markers",
      type: "scatter",
      name: r,
      marker: { color: regimeColors[r], size: 5 },
    };
  });

  Plotly.newPlot(
    "chart-regime-exposure",
    traces,
    {
      ...plotlyLayoutBase,
      title: { text: "Regime-Conditioned Gross Portfolio Exposure", font: { size: 13 } },
      yaxis: { ...plotlyLayoutBase.yaxis, title: "Gross Exposure" },
      legend: { orientation: "h", x: 0, y: 1.12 },
    },
    { responsive: true, displayModeBar: false }
  );

  const tbody = document.getElementById("regime-table-body");
  tbody.innerHTML = data.regime_breakdown
    .map(
      (row) => `
      <tr>
        <td class="py-2.5 pr-4 font-medium">${row.regime}</td>
        <td class="py-2.5 px-4">${row.days}</td>
        <td class="py-2.5 px-4 ${row.ann_return >= 0 ? "text-emerald-400" : "text-rose-400"}">${fmtPct(row.ann_return)}</td>
        <td class="py-2.5 px-4">${fmtPct(row.ann_vol)}</td>
        <td class="py-2.5 pl-4">${fmtPct(row.avg_turnover)}</td>
      </tr>`
    )
    .join("");
}

async function runBacktest() {
  const badge = document.getElementById("status-badge");
  const btn = document.getElementById("run-btn");
  badge.textContent = "RUNNING...";
  badge.className = "mono text-[11px] text-amber-400";
  btn.disabled = true;

  const models = [];
  if (document.getElementById("model-ridge").checked) models.push("ridge");
  if (document.getElementById("model-lgbm").checked) models.push("lightgbm");
  if (models.length === 0) {
    models.push("ridge");
    document.getElementById("model-ridge").checked = true;
  }

  const payload = {
    optimizer: document.getElementById("opt-select").value,
    long_short: document.getElementById("long-short").checked,
    risk_aversion: parseFloat(document.getElementById("risk-aversion").value),
    turnover_penalty: parseFloat(document.getElementById("turnover-penalty").value),
    models,
  };

  try {
    const res = await fetch("/api/backtest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}: ${res.statusText}`);
    }
    const data = await res.json();
    renderKPIs(data.summary);
    renderCharts(data);
    badge.textContent = "COMPLETE";
    badge.className = "mono text-[11px] text-emerald-400";
  } catch (err) {
    console.error(err);
    badge.textContent = "ERROR";
    badge.className = "mono text-[11px] text-rose-400";
  } finally {
    btn.disabled = false;
  }
}

let ablationLoaded = false;
async function loadAblation() {
  if (ablationLoaded) return;
  const res = await fetch("/api/ablate");
  const rows = await res.json();
  ablationLoaded = true;

  document.getElementById("ablation-table-body").innerHTML = rows
    .map(
      (r) => `
      <tr>
        <td class="py-2.5 pr-4 font-semibold text-white">${r.strategy}</td>
        <td class="py-2.5 px-3 ${r.cagr >= 0 ? "text-emerald-400" : "text-rose-400"}">${fmtPct(r.cagr)}</td>
        <td class="py-2.5 px-3 ${r.sharpe >= 0 ? "text-emerald-400" : "text-rose-400"}">${fmtNum(r.sharpe)}</td>
        <td class="py-2.5 px-3">${fmtNum(r.sortino)}</td>
        <td class="py-2.5 px-3 text-rose-400">${fmtPct(r.max_drawdown)}</td>
        <td class="py-2.5 px-3">${fmtPct(r.alpha_annualized)} (${fmtNum(r.alpha_tstat)})</td>
        <td class="py-2.5 px-3">${fmtNum(r.mean_ic, 4)}</td>
        <td class="py-2.5 pl-3 text-sky-400">${fmtPct(r.deflated_sharpe, 1)}</td>
      </tr>`
    )
    .join("");

  Plotly.newPlot(
    "chart-ablation",
    [
      {
        x: rows.map((r) => r.strategy),
        y: rows.map((r) => r.sharpe),
        name: "Sharpe Ratio",
        type: "bar",
        marker: { color: "#00e5a3" },
      },
      {
        x: rows.map((r) => r.strategy),
        y: rows.map((r) => r.deflated_sharpe),
        name: "Deflated Sharpe Prob",
        type: "bar",
        marker: { color: "#38bdf8" },
      },
    ],
    {
      ...plotlyLayoutBase,
      barmode: "group",
      title: { text: "Out-of-Sample Sharpe vs Deflated Sharpe Across Architectures", font: { size: 13 } },
      legend: { orientation: "h", x: 0, y: 1.12 },
    },
    { responsive: true, displayModeBar: false }
  );
}

// Wire controls & tabs
document.getElementById("risk-aversion").addEventListener("input", (e) => {
  document.getElementById("lambda-val").textContent = Number(e.target.value).toFixed(1);
});
document.getElementById("turnover-penalty").addEventListener("input", (e) => {
  document.getElementById("gamma-val").textContent = Number(e.target.value).toFixed(4);
});
document.getElementById("run-btn").addEventListener("click", runBacktest);

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.classList.remove("tab-active");
      b.classList.add("text-slate-300");
    });
    btn.classList.add("tab-active");
    btn.classList.remove("text-slate-300");

    const target = btn.dataset.tab;
    ["overview", "regime", "ablation"].forEach((t) => {
      document.getElementById(`tab-${t}`).classList.toggle("hidden", t !== target);
    });
    if (target === "ablation") loadAblation();
    window.dispatchEvent(new Event("resize"));
  });
});

// Initial render
renderExplainer("eli5");
runBacktest();
