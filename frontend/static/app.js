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

  // Regime exposure scatter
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

  // Regime table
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

// Initial load
runBacktest();
