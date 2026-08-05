// ============================================================
// QuantFactory Web UI — Vanilla JS
// 单文件 SPA：导航 + API + WebSocket
// ============================================================

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
const el = (tag, props = {}, ...children) => {
  const n = document.createElement(tag);
  Object.assign(n, props);
  for (const c of children) {
    if (c == null) continue;
    n.append(c.nodeType ? c : document.createTextNode(String(c)));
  }
  return n;
};

const fmtPct = (v) => (v == null || !isFinite(v)) ? "—" : `${(v * 100).toFixed(2)}%`;
const fmtNum = (v, d = 2) => (v == null || !isFinite(v)) ? "—" : Number(v).toFixed(d);
const fmtMoney = (v) => (v == null || !isFinite(v)) ? "—" : v.toLocaleString("en-US", { maximumFractionDigits: 0 });
const fmtDate = (s) => (s ? String(s).slice(0, 10) : "");
const esc = (s) => String(s == null ? "" : s)
  .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
  .replace(/"/g, "&quot;").replace(/'/g, "&#39;");

const tag = (text, kind = "mut") => el("span", { className: `tag tag-${kind}`, textContent: text });
const sign = (v) => v > 0 ? "pos" : v < 0 ? "neg" : "neutral";
const colorClass = (v) => sign(v);

// ============================================================
// 导航
// ============================================================

const PANELS = ["dashboard", "data", "universe", "generate", "strategies", "backtest", "optimize", "anti-overfit", "reports", "settings"];
const PANEL_TITLES = {
  dashboard: "Dashboard",
  data: "数据",
  universe: "股票池",
  generate: "AI 工厂",
  strategies: "策略库",
  backtest: "回测工作台",
  optimize: "双重优化",
  "anti-overfit": "反过拟合 (P5)",
  reports: "报告中心",
  settings: "设置",
};

let currentPanel = "dashboard";
let wsCurrent = null;

function showPanel(name) {
  if (!PANELS.includes(name)) name = "dashboard";
  currentPanel = name;
  $$(".panel").forEach(p => p.classList.add("hidden"));
  $(`#panel-${name}`).classList.remove("hidden");
  $$(".nav-item").forEach(a => a.classList.toggle("active", a.dataset.panel === name));
  $("#topbar-title").textContent = PANEL_TITLES[name];
  // 调用对应渲染器
  const fn = RENDERERS[name];
  if (fn) fn();
  // 关闭可能打开的报告 iframe
  if (name !== "reports" && currentReportIframe) {
    currentReportIframe.remove();
    currentReportIframe = null;
  }
}

$$(".nav-item").forEach(a => {
  a.addEventListener("click", (e) => {
    e.preventDefault();
    const name = a.dataset.panel;
    history.replaceState(null, "", `#${name}`);
    showPanel(name);
  });
});

window.addEventListener("hashchange", () => {
  const name = location.hash.replace(/^#/, "") || "dashboard";
  showPanel(name);
});

// ============================================================
// 任务状态 store：让 panel 切换不丢日志
// ============================================================

// jobId -> { panel, name, status, logBuffer: [...], progress, metrics, artifacts, result, error, refs: { logEl, progressBarEl, progressEl, metricEl, statusEl } }
const jobStates = new Map();

function getOrCreateState(jobId, panel, name) {
  let s = jobStates.get(jobId);
  if (!s) {
    s = {
      panel, name, status: "running",
      logBuffer: [], progress: null, metrics: null,
      artifacts: [], result: null, error: "",
      refs: {},
    };
    jobStates.set(jobId, s);
  }
  return s;
}

function activeJobForPanel(panel) {
  for (const [jobId, s] of jobStates) {
    if (s.panel === panel && s.status === "running") return [jobId, s];
  }
  return null;
}

function activeJobAny() {
  for (const [jobId, s] of jobStates) {
    if (s.status === "running") return [jobId, s];
  }
  return null;
}

// ============================================================
// WebSocket
// ============================================================

const ws = {
  conn: null,
  jobId: null,

  connect(jobId) {
    // 已连着同一个 job，不重连（避免把后端累积的 queue 漏掉）
    if (this.conn && this.conn.readyState === WebSocket.OPEN && this.jobId === jobId) {
      return;
    }
    if (this.conn) {
      try { this.conn.close(); } catch (e) {}
    }
    this.jobId = jobId;
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const url = `${proto}://${location.host}/ws/${jobId}`;
    this.conn = new WebSocket(url);
    wsCurrent = this.conn;
    setStatus("connecting", "连接中…");
    this.conn.onopen = () => setStatus("connected", `已连接 ${jobId.slice(0, 6)}`);
    this.conn.onclose = () => {
      this.jobId = null;
      setStatus("disconnected", "未连接");
    };
    this.conn.onerror = () => setStatus("error", "连接错误");
    this.conn.onmessage = (ev) => {
      let data;
      try { data = JSON.parse(ev.data); } catch (e) { return; }
      dispatchEvent(this.jobId, data);
    };
  },

  close() {
    if (this.conn) try { this.conn.close(); } catch (e) {}
    this.conn = null;
    this.jobId = null;
    setStatus("disconnected", "未连接");
  },
};

// 把 WS 事件分发到对应 jobState，渲染活跃的 UI 引用
function dispatchEvent(jobId, data) {
  const state = jobStates.get(jobId);
  if (!state) return;
  const t = data.type, p = data.payload || {};
  if (t === "info") return;
  if (t === "heartbeat") return;
  if (t === "log") {
    const line = { ts: new Date().toTimeString().slice(0, 8), level: p.level || "info", msg: p.message || "" };
    state.logBuffer.push(line);
    if (state.refs.logEl && state.refs.logEl.isConnected) {
      state.refs.logEl.append(makeLogLine(line.level, line.msg));
      state.refs.logEl.scrollTop = state.refs.logEl.scrollHeight;
    }
  } else if (t === "progress") {
    state.progress = p;
    const pct = p.total ? Math.min(100, (p.current / p.total) * 100) : 0;
    if (state.refs.progressBarEl?.isConnected) {
      state.refs.progressBarEl.style.width = `${pct}%`;
      state.refs.progressBarEl.classList.remove("indeterminate");
    }
    if (state.refs.progressEl?.isConnected) {
      state.refs.progressEl.textContent = `${p.current}/${p.total} ${p.label || ""}`;
    }
  } else if (t === "metric") {
    state.metrics = p;
    if (state.refs.metricEl?.isConnected) {
      renderMetricsInto(state.refs.metricEl, p);
    }
  } else if (t === "artifact") {
    state.artifacts.push(p);
    // 触发 UI 回调（如果有）
    if (state.refs.onArtifact) state.refs.onArtifact(p);
  } else if (t === "stream") {
    if (window._streamBox) {
      window._streamBox.textContent = (window._streamBox.textContent || "") + (p.text || "");
    }
  } else if (t === "done") {
    state.status = p.status || "done";
    state.result = p.result || {};
    state.error = p.error || p.message || "";
    const status = state.status;
    const endMsg = `任务结束: status=${status}${state.error ? ", error=" + state.error : ""}`;
    state.logBuffer.push({ ts: new Date().toTimeString().slice(0, 8),
      level: status === "done" ? "success" : status === "error" ? "error" : "warn",
      msg: endMsg });
    if (state.refs.logEl?.isConnected) {
      state.refs.logEl.append(makeLogLine(
        status === "done" ? "success" : status === "error" ? "error" : "warn",
        endMsg
      ));
      state.refs.logEl.scrollTop = state.refs.logEl.scrollHeight;
    }
    if (state.refs.progressBarEl?.isConnected) state.refs.progressBarEl.style.width = "100%";
    if (state.refs.statusEl?.isConnected) {
      state.refs.statusEl.textContent = status === "done" ? "✅ 完成" : `❌ ${status}`;
    }
    if (state.refs.onDone) state.refs.onDone(state.result);
    // 完成后 5 分钟清理
    setTimeout(() => jobStates.delete(jobId), 300000);
  }
}

// 后端 artifact 触发的"报告已保存"行也要进 buffer（panel 切回时不丢）
// 通过 monkey-patch 用户的 onArtifact：把它发的 message 也存进 logBuffer
function _wrapOnArtifactForBuffer(logEl, logBuffer, orig) {
  return (p) => {
    if (p.kind === "report_dir" && logEl) {
      const msg = `报告已保存: ${p.path}`;
      logBuffer.push({ ts: new Date().toTimeString().slice(0, 8), level: "success", msg });
      if (logEl.isConnected) {
        logEl.append(makeLogLine("success", msg));
        logEl.scrollTop = logEl.scrollHeight;
      }
    }
    if (orig) orig(p);
  };
}

// 把已有的 logBuffer 渲染到给定容器（panel 重渲时调用）
function rehydrateLog(logEl, logBuffer) {
  if (!logEl) return;
  logEl.innerHTML = "";
  for (const line of logBuffer) {
    logEl.append(makeLogLine(line.level, line.msg));
  }
  logEl.scrollTop = logEl.scrollHeight;
}

// Panel 切换回来时，rehydrate 所有本 panel 还在跑 / 已完成的任务
function restoreActiveJobsForPanel(panel) {
  for (const [jobId, state] of jobStates) {
    if (state.panel !== panel) continue;
    // 重新找到 DOM 容器（id 是 panel 重渲后新建的）
    const refs = resolveRefsForJob(state);
    if (!refs) continue;
    state.refs = { ...state.refs, ...refs };
    if (refs.logEl && state.logBuffer.length) rehydrateLog(refs.logEl, state.logBuffer);
    if (state.progress) {
      const pct = state.progress.total ? Math.min(100, state.progress.current / state.progress.total * 100) : 0;
      if (refs.progressBarEl) refs.progressBarEl.style.width = `${pct}%`;
    }
    if (state.metrics && refs.metricEl) renderMetricsInto(refs.metricEl, state.metrics);
    if (state.progressBarEl) state.refs.progressBarEl.style.width = state.status === "running"
      ? (state.progress ? `${Math.min(100, state.progress.current / state.progress.total * 100)}%` : "0%")
      : "100%";
    // 已完成的任务：重跑 onDone 渲染结果
    if (state.status !== "running" && state.refs.onDone) {
      state.refs.onDone(state.result);
    }
  }
  // 重新订阅 WS（切到任意一个还在跑的 job；没有就跑最近完成的）
  const active = activeJobAny();
  if (active) {
    ws.connect(active[0]);
  } else {
    // 已完成的任务：从同一 panel 找最近一个 result
    for (const [jobId, state] of jobStates) {
      if (state.panel === panel && state.status !== "running") {
        ws.connect(jobId);
        break;
      }
    }
  }
}

// 根据 panel+name 找对应的 DOM 引用
function resolveRefsForJob(state) {
  const sels = JOB_REF_SELECTORS[state.panel]?.[state.name];
  if (!sels) return null;
  const out = {};
  for (const [k, sel] of Object.entries(sels)) {
    const el = $(sel);
    if (el) out[k] = el;
  }
  return out;
}

// panel+name → { logEl: "#id", progressBarEl: "#id", ... }
const JOB_REF_SELECTORS = {
  data: {
    "data.pull": { logEl: "#data-pull-log", progressBarEl: "#data-pull-bar", statusEl: "#data-pull-status" },
    "data.pull_st": { logEl: "#data-pull-log", progressBarEl: "#data-pull-bar", statusEl: "#data-pull-status" },
    "data.convert": { logEl: "#data-convert-log", progressBarEl: "#data-convert-bar", statusEl: "#data-convert-status" },
  },
  backtest: {
    backtest: { logEl: "#bt-log", metricEl: "#bt-metrics" },
  },
  generate: {
    generate: { logEl: "#gen-log", metricEl: "#gen-metrics" },
  },
  optimize: {
    "optimize.param": { logEl: "#opt-param-log", progressBarEl: "#opt-param-bar" },
    "optimize.code_iter": { logEl: "#ci-log" },
  },
};

function setStatus(kind, text) {
  const dot = $("#ws-status");
  const txt = $("#ws-status-text");
  if (dot) dot.className = `status-dot ${kind === "connected" ? "connected" : kind === "error" ? "error" : ""}`;
  if (txt) txt.textContent = text;
}

// ============================================================
// API helpers
// ============================================================

const api = {
  async get(path) {
    const r = await fetch(path);
    if (!r.ok) throw new Error(`${path}: ${r.status}`);
    return r.json();
  },
  async post(path, body) {
    const r = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    });
    if (!r.ok) throw new Error(`${path}: ${r.status}`);
    return r.json();
  },
  async put(path, body) {
    const r = await fetch(path, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    });
    if (!r.ok) throw new Error(`${path}: ${r.status}`);
    return r.json();
  },
  async del(path) {
    const r = await fetch(path, { method: "DELETE" });
    if (!r.ok) throw new Error(`${path}: ${r.status}`);
    return r.json();
  },
};

// 通用任务启动器：POST 一个 job，注册 state，订阅 WS
// panel 重渲时不会丢日志，因为日志在 jobStates[].logBuffer
async function runJob({
  title,
  start,
  panel,
  logEl,
  progressEl,
  progressBarEl,
  metricEl,
  statusEl,
  onArtifact,
  onDone,
}) {
  // 清空 UI 容器
  if (logEl) {
    logEl.innerHTML = "";
    logEl.append(makeLogLine("info", title));
  }
  if (progressBarEl) {
    progressBarEl.style.width = "0%";
    progressBarEl.classList.remove("indeterminate");
  }
  // 先临时建一个空 state 占位，确保后续 push 能找到 buffer
  // 真正的 job_id 拿到后会重新绑定
  let res;
  try {
    res = await start();
  } catch (e) {
    if (logEl) logEl.append(makeLogLine("error", `启动失败: ${e.message}`));
    return null;
  }
  const jobId = res.job_id;
  const name = res.name || "job";
  const state = getOrCreateState(jobId, panel, name);
  // 把当前 UI refs 存到 state
  // onArtifact 包一层：自动把"报告已保存"也写进 logBuffer，避免切走时丢
  const wrappedOnArtifact = _wrapOnArtifactForBuffer(logEl, state.logBuffer, onArtifact);
  state.refs = { logEl, progressEl, progressBarEl, metricEl, statusEl,
                 onArtifact: wrappedOnArtifact, onDone };
  // 已有 buffer 的（理论上不会）先 rehydrate
  if (state.logBuffer.length) rehydrateLog(logEl, state.logBuffer);
  // 把刚才 append 的标题行也写进 buffer，避免切走时丢
  state.logBuffer.push({ ts: new Date().toTimeString().slice(0, 8), level: "info", msg: title });
  // 连接 WS
  ws.connect(jobId);
  return res;
}

function makeLogLine(level, msg) {
  const ts = new Date().toTimeString().slice(0, 8);
  return el("div", { className: `log-line ${level}` },
    el("span", { className: "log-ts", textContent: ts }),
    el("span", { className: "log-msg", textContent: msg || "" })
  );
}

function renderMetricsInto(box, metrics) {
  if (!box) return;
  box.innerHTML = "";
  const items = [
    ["总收益", fmtPct(metrics.total_return)],
    ["年化", fmtPct(metrics.annual_return)],
    ["夏普", fmtNum(metrics.sharpe)],
    ["卡玛", fmtNum(metrics.calmar)],
    ["最大回撤", fmtPct(metrics.max_drawdown)],
    ["年化波动", fmtPct(metrics.volatility)],
    ["胜率", fmtPct(metrics.win_rate)],
    ["换手率", fmtPct(metrics.turnover)],
    ["交易笔数", String(metrics.n_trades || 0)],
  ];
  for (const [label, value] of items) {
    let cls = "neutral";
    if (label === "总收益" || label === "年化" || label === "胜率" || label === "换手率") cls = sign(metrics.total_return || metrics.annual_return || 0);
    if (label === "最大回撤") cls = "neg";
    if (label === "夏普" || label === "卡玛") cls = (metrics.sharpe > 1 ? "pos" : metrics.sharpe < 0 ? "neg" : "neutral");
    box.append(
      el("div", { className: "metric-card" },
        el("div", { className: "metric-label", textContent: label }),
        el("div", { className: `metric-value ${cls}`, textContent: value }),
      )
    );
  }
}

// ============================================================
// Panel: Dashboard
// ============================================================

const RENDERERS = {};

RENDERERS.dashboard = async function () {
  const root = $("#panel-dashboard");
  root.innerHTML = `
    <h1 class="page-title">Dashboard</h1>
    <p class="page-sub">项目总览、最近回测与告警</p>
    <div id="dash-alerts"></div>
    <div class="grid grid-4 mb-3" id="dash-metrics"></div>
    <div class="grid grid-2 mb-3">
      <div class="card">
        <div class="card-title">最近净值曲线</div>
        <div id="dash-nav-chart" style="height: 280px;"></div>
      </div>
      <div class="card">
        <div class="card-title">最近回测</div>
        <div id="dash-recent"></div>
      </div>
    </div>
    <div class="card">
      <div class="card-title">数据完整性</div>
      <div id="dash-data-status"></div>
    </div>
  `;
  try {
    const data = await api.get("/api/dashboard");
    renderDashAlerts(data.alerts || []);
    renderDashMetrics(data);
    renderDashDataStatus(data.data_status || {});
    renderDashRecent(data.recent_runs || []);
    renderDashNavChart(data.recent_runs || []);
  } catch (e) {
    root.innerHTML = `<div class="alert error">加载失败: ${e.message}</div>`;
  }
};

function renderDashAlerts(alerts) {
  const box = $("#dash-alerts");
  if (!alerts || !alerts.length) return;
  for (const a of alerts) {
    box.append(el("div", { className: `alert ${a.level || "warn"}`, textContent: a.message }));
  }
}

function renderDashMetrics(data) {
  const box = $("#dash-metrics");
  box.innerHTML = "";
  const cards = [
    { label: "历史回测", value: String(data.n_runs), sub: "次" },
    { label: "策略数", value: String(data.n_strategies), sub: "种" },
    { label: "QLib 转换", value: data.data_status?.qlib_data?.exists ? "已生成" : "未生成", sub: "" },
    { label: "原始数据", value: data.data_status?.raw_daily?.exists ? "已拉取" : "未拉取", sub: "" },
  ];
  for (const c of cards) {
    box.append(
      el("div", { className: "metric-card" },
        el("div", { className: "metric-label", textContent: c.label }),
        el("div", { className: "metric-value", textContent: c.value }),
        c.sub ? el("div", { className: "metric-sub", textContent: c.sub }) : null
      )
    );
  }
}

function renderDashDataStatus(s) {
  const box = $("#dash-data-status");
  const rows = [
    ["Tushare daily", s.raw_daily],
    ["Tushare adj_factor", s.raw_adj_factor],
    ["Tushare daily_basic", s.raw_daily_basic],
    ["Tushare ST 状态", s.raw_st_status],
    ["Tushare trade_cal", s.raw_trade_cal],
    ["Qlib bin", s.qlib_data],
  ];
  const table = el("table", { className: "tbl" },
    el("thead", {}, el("tr", {},
      el("th", { textContent: "数据" }),
      el("th", { textContent: "状态" }),
      el("th", { className: "num", textContent: "行数/数量" }),
      el("th", { textContent: "起止" })
    )),
    el("tbody", {}, ...rows.map(([label, st]) => {
      const exists = st?.exists;
      return el("tr", {},
        el("td", { textContent: label }),
        el("td", {}, exists ? tag("OK", "ok") : tag("缺失", "err")),
        el("td", { className: "num", textContent: String(st?.rows || st?.instruments || st?.calendar_days || 0) }),
        el("td", { classContent: "", textContent: (st?.first_date || "") + " ~ " + (st?.last_date || "") })
      );
    }))
  );
  // 修一下 typo
  table.querySelectorAll('[textContent]').forEach(n => {});
  box.innerHTML = "";
  box.append(table);
}

function renderDashRecent(runs) {
  const box = $("#dash-recent");
  if (!runs.length) {
    box.innerHTML = `<p class="muted">暂无回测记录</p>`;
    return;
  }
  const table = el("table", { className: "tbl" },
    el("thead", {}, el("tr", {},
      el("th", { textContent: "策略" }),
      el("th", { textContent: "区间" }),
      el("th", { className: "num", textContent: "收益" }),
      el("th", { className: "num", textContent: "夏普" }),
      el("th", { className: "num", textContent: "回撤" }),
    )),
    el("tbody", {}, ...runs.map(r =>
      el("tr", { style: "cursor: pointer;", onclick: () => openReport(r.run_id) },
        el("td", { textContent: r.strategy || "—" }),
        el("td", { textContent: `${fmtDate(r.start_date)} ~ ${fmtDate(r.end_date)}` }),
        el("td", { className: `num ${colorClass(r.total_return)}`, textContent: fmtPct(r.total_return) }),
        el("td", { className: "num", textContent: fmtNum(r.sharpe) }),
        el("td", { className: "num neg", textContent: fmtPct(r.max_drawdown) }),
      )
    ))
  );
  box.innerHTML = "";
  box.append(table);
}

async function renderDashNavChart(runs) {
  const box = $("#dash-nav-chart");
  if (!runs.length) {
    box.innerHTML = `<p class="muted">无净值数据</p>`;
    return;
  }
  const first = runs[0];
  try {
    const data = await api.get(`/api/dashboard/nav-history?run_id=${encodeURIComponent(first.run_id)}`);
    if (!data.nav || !data.nav.length) {
      box.innerHTML = `<p class="muted">无净值数据</p>`;
      return;
    }
    const trace = {
      x: data.dates, y: data.nav, type: "scatter", mode: "lines",
      line: { color: "#00d9a6", width: 1.6 },
      fill: "tozeroy", fillcolor: "rgba(0,217,166,0.08)",
      name: first.strategy,
    };
    const layout = {
      paper_bgcolor: "#0f141c", plot_bgcolor: "#0f141c",
      font: { family: "IBM Plex Sans", color: "#8b95a7", size: 10 },
      margin: { t: 10, r: 20, b: 30, l: 50 },
      xaxis: { gridcolor: "#1f2738", showgrid: false, zeroline: false },
      yaxis: { gridcolor: "#1f2738", zeroline: false, tickformat: ",.0f" },
      showlegend: false,
    };
    Plotly.newPlot(box, [trace], layout, { displayModeBar: false, responsive: true });
  } catch (e) {
    box.innerHTML = `<p class="muted">净值加载失败: ${e.message}</p>`;
  }
}

function openReport(runId) {
  showPanel("reports");
  setTimeout(() => viewReport(runId), 100);
}

// ============================================================
// Panel: Data
// ============================================================

RENDERERS.data = function () {
  const root = $("#panel-data");
  root.innerHTML = `
    <h1 class="page-title">数据</h1>
    <p class="page-sub">Tushare 拉数 + Qlib 转换（任务切换页面不丢日志）</p>

    <div class="card mb-3">
      <div class="card-title">Tushare 拉数</div>
      <div class="field-row">
        <div class="field">
          <label>表</label>
          <select id="data-tables">
            <option value="daily,adj_factor,daily_basic,trade_cal" selected>全量（推荐）</option>
            <option value="daily">仅 daily</option>
            <option value="adj_factor">仅 adj_factor</option>
            <option value="daily_basic">仅 daily_basic</option>
            <option value="trade_cal">仅 trade_cal</option>
          </select>
        </div>
        <div class="field">
          <label>股票池（默认当前）</label>
          <input id="data-pool" placeholder="留空使用默认股票池" />
        </div>
      </div>
      <div class="field-row">
        <div class="field">
          <label>开始日期</label>
          <input id="data-start" value="2023-01-03" />
        </div>
        <div class="field">
          <label>结束日期</label>
          <input id="data-end" value="2025-12-31" />
        </div>
      </div>
      <div class="flex flex-gap">
        <button class="btn btn-primary" id="data-pull-btn">开始拉数</button>
        <button class="btn" id="data-st-btn">拉取 ST 状态</button>
        <button class="btn" id="data-check-btn">检查数据完整性</button>
      </div>
      <div class="progress mt-2"><div class="progress-bar" id="data-pull-bar"></div></div>
      <div class="dim mt-1" id="data-pull-status"></div>
      <div class="log mt-2" id="data-pull-log"></div>
    </div>

    <div class="card">
      <div class="card-title">Qlib 转换</div>
      <div class="field-row">
        <div class="field">
          <label>清空旧 bin</label>
          <select id="data-convert-clean">
            <option value="false" selected>否（增量）</option>
            <option value="true">是</option>
          </select>
        </div>
        <div class="field">
          <label>允许 daily 日历回退</label>
          <select id="data-convert-fallback">
            <option value="false" selected>否</option>
            <option value="true">是（缺 trade_cal 时使用）</option>
          </select>
        </div>
      </div>
      <div class="flex flex-gap">
        <button class="btn btn-primary" id="data-convert-btn">开始转换</button>
      </div>
      <div class="progress mt-2"><div class="progress-bar" id="data-convert-bar"></div></div>
      <div class="dim mt-1" id="data-convert-status"></div>
      <div class="log mt-2" id="data-convert-log"></div>
    </div>
  `;

  $("#data-pull-btn").onclick = () => startDataPull();
  $("#data-st-btn").onclick = () => startDataPullSt();
  $("#data-check-btn").onclick = () => { showPanel("dashboard"); RENDERERS.dashboard(); };
  $("#data-convert-btn").onclick = () => startDataConvert();

  // panel 重渲时，恢复当前 panel 还在跑的任务
  restoreActiveJobsForPanel("data");
};

async function startDataPull() {
  const tables = $("#data-tables").value.split(",").filter(Boolean);
  const start = $("#data-start").value;
  const end = $("#data-end").value;
  const pool_csv = $("#data-pool").value.trim();
  const logEl = $("#data-pull-log");
  const barEl = $("#data-pull-bar");
  const statusEl = $("#data-pull-status");
  statusEl.textContent = "准备中…";
  await runJob({
    title: `开始拉数 (${tables.join(", ")})`,
    panel: "data",
    start: () => api.post("/api/data/pull", { tables, start, end, pool_csv }),
    logEl, progressBarEl: barEl, progressEl: null, statusEl,
  });
}

async function startDataPullSt() {
  const start = $("#data-start").value;
  const end = $("#data-end").value;
  const logEl = $("#data-pull-log");
  const barEl = $("#data-pull-bar");
  const statusEl = $("#data-pull-status");
  await runJob({
    title: "拉取 ST 状态",
    panel: "data",
    start: () => api.post("/api/data/pull-st-status", { start, end }),
    logEl, progressBarEl: barEl, progressEl: null, statusEl,
  });
}

async function startDataConvert() {
  const clean = $("#data-convert-clean").value === "true";
  const allow_calendar_fallback = $("#data-convert-fallback").value === "true";
  const logEl = $("#data-convert-log");
  const barEl = $("#data-convert-bar");
  const statusEl = $("#data-convert-status");
  await runJob({
    title: "Qlib 转换",
    panel: "data",
    start: () => api.post("/api/data/convert", { clean, allow_calendar_fallback }),
    logEl, progressBarEl: barEl, progressEl: null, statusEl,
  });
}

// ============================================================
// Panel: Universe
// ============================================================

RENDERERS.universe = async function () {
  const root = $("#panel-universe");
  root.innerHTML = `
    <h1 class="page-title">股票池</h1>
    <p class="page-sub">多逻辑池管理。"无股票池" 选项让策略自选股</p>
    <div class="card mb-3">
      <div class="card-title">逻辑池（pools.json 注册）</div>
      <div id="universe-pools"></div>
    </div>
    <div class="card mb-3">
      <div class="card-title">默认池（fallback）</div>
      <div id="universe-default"></div>
    </div>
    <div class="card">
      <div class="card-title">所有 CSV 文件</div>
      <div id="universe-files"></div>
    </div>
  `;
  try {
    const data = await api.get("/api/universe");
    renderUniversePools(data.pools || []);
    renderUniverseDefault(data);
    renderUniverseFiles(data.available_files || []);
  } catch (e) {
    root.innerHTML = `<div class="alert error">加载失败: ${e.message}</div>`;
  }
};

function renderUniversePools(pools) {
  const box = $("#universe-pools");
  if (!pools.length) {
    box.innerHTML = `<p class="muted">未配置任何逻辑池（编辑 data/universe/pools.json）</p>`;
    return;
  }
  const table = el("table", { className: "tbl" },
    el("thead", {}, el("tr", {},
      el("th", { textContent: "名字" }),
      el("th", { textContent: "描述" }),
      el("th", { textContent: "标签" }),
      el("th", { className: "num", textContent: "股票数" }),
      el("th", { className: "num", textContent: "操作" }),
    )),
    el("tbody", {}, ...pools.map(p => {
      const tagsHtml = (p.tags || []).map(t => tag(t, "mut")).join(" ");
      return el("tr", {},
        el("td", { className: "mono", textContent: p.name }),
        el("td", { textContent: p.description || "—" }),
        el("td", {}, el("div", { className: "flex flex-gap" }, ...(p.tags || []).map(t => tag(t, "mut")))),
        el("td", { className: "num", textContent: String(p.n_stocks) }),
        el("td", { className: "num" },
          el("button", { className: "btn", onclick: () => viewPoolDetail(p.name) }, "查看明细")
        ),
      );
    }))
  );
  box.innerHTML = "";
  box.append(table);
}

async function viewPoolDetail(name) {
  try {
    const r = await api.get(`/api/universe/${encodeURIComponent(name)}`);
    if (!r.ok) {
      alert(r.error);
      return;
    }
    const rows = r.rows || [];
    const text = rows.map(x => `${x.ts_code}  ${x.name}  ${x.industry || ''}  ${x.note || ''}`).join("\n");
    alert(`股票池 ${name} (${r.n_stocks} 只)\n\n${text}`);
  } catch (e) {
    alert(`加载失败: ${e.message}`);
  }
}

function renderUniverseDefault(data) {
  const box = $("#universe-default");
  const rows = data.default_rows || [];
  if (!rows.length) {
    box.innerHTML = `<p class="muted">当前没有默认股票池</p>`;
    return;
  }
  const table = el("table", { className: "tbl" },
    el("thead", {}, el("tr", {},
      el("th", { textContent: "代码" }),
      el("th", { textContent: "名称" }),
      el("th", { textContent: "行业" }),
      el("th", { textContent: "备注" }),
    )),
    el("tbody", {}, ...rows.map(r =>
      el("tr", {},
        el("td", { className: "mono", textContent: r.ts_code }),
        el("td", { textContent: r.name }),
        el("td", { textContent: r.industry || "—" }),
        el("td", { className: "dim", textContent: r.note || "" })
      )
    ))
  );
  box.innerHTML = "";
  box.append(table);
}

function renderUniverseFiles(files) {
  const box = $("#universe-files");
  if (!files.length) {
    box.innerHTML = `<p class="muted">无其他股票池文件</p>`;
    return;
  }
  box.innerHTML = "";
  for (const f of files) {
    box.append(
      el("div", { className: "card mb-1" },
        el("div", { className: "flex-between" },
          el("div", {},
            el("div", { className: "mono", textContent: f.filename }),
            el("div", { className: "dim mt-1", textContent: `${f.n_stocks} 只 · 列: ${f.columns.join(", ")}` })
          ),
          el("div", {}, tag(`${f.n_stocks}`, "mut"))
        )
      )
    );
  }
}

// 暴露给回测/优化 panel 的"股票池"下拉选项（"无" / 已注册池 / 自定义 CSV）
// 调用方读这个常量生成下拉
const POOL_OPTIONS = [
  { value: "__none__", label: "无（用默认 universe 候选）", default: true },
];
// 异步初始化时填充
let POOL_OPTIONS_DYNAMIC = null;
async function fetchPoolOptions() {
  try {
    const data = await api.get("/api/universe");
    const list = (data.pools || []).map(p => ({ value: `named:${p.name}`, label: `${p.name} (${p.n_stocks} 只) — ${p.description || ''}` }));
    POOL_OPTIONS_DYNAMIC = [...POOL_OPTIONS, ...list];
  } catch (e) {
    POOL_OPTIONS_DYNAMIC = POOL_OPTIONS;
  }
  return POOL_OPTIONS_DYNAMIC;
}

// ============================================================
// Panel: Strategies
// ============================================================

RENDERERS.strategies = async function () {
  const root = $("#panel-strategies");
  root.innerHTML = `
    <h1 class="page-title">策略库</h1>
    <p class="page-sub">所有可用策略（baseline + AI 生成）</p>
    <div class="card" id="strat-list"></div>
  `;
  try {
    const data = await api.get("/api/strategies");
    const list = data.strategies || [];
    const box = $("#strat-list");
    box.innerHTML = "";
    for (const s of list) {
      const params = (s.params || []).map(p =>
        el("div", { className: "dim", textContent: `• ${p.name}: ${JSON.stringify(p.default)}` })
      );
      box.append(
        el("div", { className: "card mb-2" },
          el("div", { className: "flex-between" },
            el("div", {},
              el("div", { style: "font-size: 15px; font-weight: 600;", textContent: s.name }),
              el("div", { className: "muted mt-1", textContent: s.description || s.module })
            ),
            tag(s.kind, s.kind === "baseline" ? "ok" : "mut")
          ),
          el("div", { className: "mt-2" }, ...params)
        )
      );
    }
    if (!list.length) box.append(el("p", { className: "muted", textContent: "暂无策略" }));
  } catch (e) {
    root.innerHTML = `<div class="alert error">加载失败: ${e.message}</div>`;
  }
};

// ============================================================
// Panel: Generate
// ============================================================

RENDERERS.generate = function () {
  const root = $("#panel-generate");
  root.innerHTML = `
    <h1 class="page-title">AI 工厂</h1>
    <p class="page-sub">文本需求 → LLM 生成 → 校验 → 一键回测</p>
    <div class="card mb-3">
      <div class="field">
        <label>策略需求（中文）</label>
        <textarea id="gen-request" placeholder="例：5日动量 + 20日均量过滤，避开 ST">动量策略，5 日涨幅排名前 5</textarea>
      </div>
      <div class="field-row">
        <div class="field">
          <label>形态</label>
          <select id="gen-form">
            <option value="func" selected>Python 因子函数（推荐）</option>
            <option value="expr">Alpha 表达式</option>
            <option value="class">完整策略类</option>
          </select>
        </div>
        <div class="field">
          <label>LLM Backend</label>
          <select id="gen-backend">
            <option value="mock" selected>mock（无 key）</option>
            <option value="openai">OpenAI</option>
            <option value="anthropic">Anthropic</option>
            <option value="deepseek">DeepSeek</option>
            <option value="qwen">Qwen</option>
          </select>
        </div>
      </div>
      <div class="field-row">
        <div class="field">
          <label>Top N</label>
          <input id="gen-topn" type="number" value="5" min="1" max="20" />
        </div>
        <div class="field">
          <label>自动回测</label>
          <select id="gen-backtest">
            <option value="true" selected>是</option>
            <option value="false">否</option>
          </select>
        </div>
      </div>
      <div class="field">
        <label>股票池</label>
        <select id="gen-pool">
          <option value="__none__" selected>无（默认 universe）</option>
        </select>
        <div class="dim mt-1" id="gen-pool-hint"></div>
      </div>
      <button class="btn btn-primary" id="gen-btn">生成策略</button>
    </div>

    <div class="card mb-3">
      <div class="card-title">LLM 流式输出</div>
      <div class="stream-box mono" id="gen-stream">（等待生成）<span class="stream-cursor"></span></div>
    </div>

    <div class="card mb-3">
      <div class="card-title">回测指标</div>
      <div class="grid grid-3" id="gen-metrics"><p class="muted">尚无数据</p></div>
    </div>

    <div class="card">
      <div class="card-title">任务日志</div>
      <div class="log" id="gen-log"></div>
    </div>
  `;
  $("#gen-btn").onclick = () => startGenerate();
  populatePoolSelect("#gen-pool", "gen-pool-hint");
  restoreActiveJobsForPanel("generate");
};

async function startGenerate() {
  const user_request = $("#gen-request").value;
  const form = $("#gen-form").value;
  const backend = $("#gen-backend").value;
  const top_n = parseInt($("#gen-topn").value, 10) || 5;
  const auto_backtest = $("#gen-backtest").value === "true";
  const logEl = $("#gen-log");
  const metricsEl = $("#gen-metrics");
  // 重置流式输出
  const streamBox = $("#gen-stream");
  streamBox.innerHTML = ""; window._streamBox = streamBox;

  await runJob({
    title: "开始 AI 策略生成",
    panel: "generate",
    start: () => api.post("/api/generate", {
      user_request, form, backend, top_n, auto_backtest,
      start: "2024-01-02", end: "2024-12-31",
      ..._poolPayload("#gen-pool"),
    }),
    logEl,
    progressBarEl: null, progressEl: null, metricEl: metricsEl,
    onArtifact: (p) => {
      if (p.kind === "generated_code" && p.inline_code) {
        streamBox.innerHTML = p.inline_code + '<span class="stream-cursor"></span>';
      }
    },
    onDone: (p) => {
      if (p.result?.code) {
        streamBox.innerHTML = p.result.code;
      }
    },
  });
}

// ============================================================
// Panel: Backtest
// ============================================================

RENDERERS.backtest = function () {
  const root = $("#panel-backtest");
  root.innerHTML = `
    <h1 class="page-title">回测工作台</h1>
    <p class="page-sub">选策略 → 选参数 → 跑回测</p>
    <div class="card mb-3">
      <div class="field-row">
        <div class="field">
          <label>策略</label>
          <select id="bt-strategy">
            <option value="double_ma" selected>双均线 baseline</option>
          </select>
        </div>
        <div class="field">
          <label>股票池</label>
          <select id="bt-pool">
            <option value="__none__" selected>无（用默认 universe 候选）</option>
          </select>
          <div class="dim mt-1" id="bt-pool-hint"></div>
        </div>
      </div>
      <div class="field-row">
        <div class="field">
          <label>开始日期</label>
          <input id="bt-start" value="2024-01-02" />
        </div>
        <div class="field">
          <label>结束日期</label>
          <input id="bt-end" value="2024-12-31" />
        </div>
      </div>
      <div class="field-row">
        <div class="field">
          <label>初始资金</label>
          <input id="bt-cash" type="number" value="1000000" />
        </div>
        <div class="field">
          <label>滑点</label>
          <input id="bt-slippage" type="number" step="0.0001" value="0.001" />
        </div>
      </div>
      <div class="field-row">
        <div class="field">
          <label>信号价格</label>
          <select id="bt-signal">
            <option value="adjusted" selected>复权（推荐）</option>
            <option value="raw">未复权</option>
          </select>
        </div>
        <div class="field">
          <label>公司行动</label>
          <select id="bt-corp">
            <option value="factor_receivable" selected>应收（默认）</option>
            <option value="strict">遇事件报错</option>
            <option value="none">忽略</option>
          </select>
        </div>
      </div>
      <details class="mb-2">
        <summary class="muted" style="cursor: pointer;">策略参数（高级）</summary>
        <div class="mt-2">
          <div class="field-row">
            <div class="field">
              <label>short_window</label>
              <input id="bt-sw" type="number" value="5" />
            </div>
            <div class="field">
              <label>long_window</label>
              <input id="bt-lw" type="number" value="20" />
            </div>
          </div>
          <div class="field-row">
            <div class="field">
              <label>top_n</label>
              <input id="bt-tn" type="number" value="3" />
            </div>
            <div class="field">
              <label>weight_per_stock</label>
              <input id="bt-w" type="number" step="0.01" value="0.2" />
            </div>
          </div>
        </div>
      </details>
      <button class="btn btn-primary" id="bt-btn">跑回测</button>
    </div>

    <div class="card mb-3">
      <div class="card-title">回测指标</div>
      <div class="grid grid-3" id="bt-metrics"><p class="muted">尚无数据</p></div>
    </div>

    <div class="card">
      <div class="card-title">任务日志</div>
      <div class="log" id="bt-log"></div>
    </div>
  `;
  $("#bt-btn").onclick = () => startBacktest();
  populatePoolSelect("#bt-pool", "bt-pool-hint");
  restoreActiveJobsForPanel("backtest");
};

// 把逻辑池填充到指定 <select>，下拉选项含"无" + 命名池
async function populatePoolSelect(selectId, hintId) {
  const sel = $(selectId);
  if (!sel) return;
  const opts = await fetchPoolOptions();
  // 保留已选值
  const prev = sel.value;
  sel.innerHTML = "";
  for (const o of opts) {
    const opt = el("option", { value: o.value, textContent: o.label });
    if (o.value === prev) opt.selected = true;
    sel.append(opt);
  }
  // 上传自定义 CSV 选项
  const customOpt = el("option", { value: "__custom__", textContent: "自定义 CSV（下方填路径）" });
  sel.append(customOpt);
  sel.onchange = () => updatePoolHint(selectId, hintId);
  updatePoolHint(selectId, hintId);
}

function updatePoolHint(selectId, hintId) {
  const sel = $(selectId);
  const hint = $(hintId);
  if (!sel || !hint) return;
  const v = sel.value;
  if (v === "__none__") {
    hint.textContent = "未指定：使用默认 universe，策略自选股";
  } else if (v === "__custom__") {
    hint.textContent = "在下方输入自定义 CSV 路径";
  } else if (v.startsWith("named:")) {
    hint.textContent = `使用命名池: ${v.slice(6)}`;
  } else {
    hint.textContent = "";
  }
}

async function startBacktest() {
  const strategy = $("#bt-strategy").value;
  const params = {
    short_window: parseInt($("#bt-sw").value, 10),
    long_window: parseInt($("#bt-lw").value, 10),
    top_n: parseInt($("#bt-tn").value, 10),
    weight_per_stock: parseFloat($("#bt-w").value),
  };
  const poolSel = $("#bt-pool").value;
  let pool_name = null, pool_csv = null;
  if (poolSel.startsWith("named:")) pool_name = poolSel.slice(6);
  else if (poolSel === "__custom__") pool_csv = "";  // 用下面的 path 输入
  const start = $("#bt-start").value;
  const end = $("#bt-end").value;
  const init_cash = parseFloat($("#bt-cash").value);
  const slippage = parseFloat($("#bt-slippage").value);
  const signal_price = $("#bt-signal").value;
  const corporate_actions = $("#bt-corp").value;
  const logEl = $("#bt-log");
  const metricsEl = $("#bt-metrics");

  await runJob({
    title: `回测 ${strategy} (${start} ~ ${end})`,
    panel: "backtest",
    start: () => api.post("/api/backtest", {
      strategy, params, start, end, init_cash, slippage,
      signal_price, corporate_actions, pool_name, pool_csv,
    }),
    logEl, progressBarEl: null, progressEl: null, metricEl: metricsEl,
    onArtifact: () => { /* 由 runJob 的包装函数统一写日志（带 buffer） */ },
    onDone: (p) => {
      const m = p.result?.metrics;
      if (m) {
        renderMetricsInto(metricsEl, m);
        const src = p.result?.pool_source || "";
        const n = p.result?.n_stocks || "";
        const banner = `<div class="card" style="grid-column: 1 / -1; margin-bottom: 12px;">
          <div class="dim">股票池: ${n} 只 · 来源: ${src}</div>
          <a class="btn btn-primary" href="${p.result.report_url}/report.html" target="_blank">📊 在新页打开完整报告</a>
        </div>`;
        metricsEl.insertAdjacentHTML("afterbegin", banner);
      }
    },
  });
}

// ============================================================
// Panel: Optimize
// ============================================================

RENDERERS.optimize = function () {
  const root = $("#panel-optimize");
  root.innerHTML = `
    <h1 class="page-title">双重优化</h1>
    <p class="page-sub">参数寻优 + AI 代码迭代</p>
    <div class="grid grid-2 mb-3">
      <div class="card">
        <div class="card-title">参数寻优</div>
        <div class="field-row">
          <div class="field">
            <label>策略</label>
            <select id="opt-strategy"><option value="double_ma" selected>double_ma</option></select>
          </div>
          <div class="field">
            <label>模式</label>
            <select id="opt-mode">
              <option value="tpe" selected>TPE 贝叶斯</option>
              <option value="grid">网格</option>
            </select>
          </div>
        </div>
        <div class="field-row">
          <div class="field">
            <label>股票池</label>
            <select id="opt-pool">
              <option value="__none__" selected>无（默认 universe）</option>
            </select>
            <div class="dim mt-1" id="opt-pool-hint"></div>
          </div>
          <div class="field">
            <label>目标</label>
            <select id="opt-objective">
              <option value="sharpe" selected>sharpe</option>
              <option value="calmar">calmar</option>
              <option value="annual_return">annual_return</option>
            </select>
          </div>
        </div>
        <div class="field-row">
          <div class="field">
            <label>Trial 数</label>
            <input id="opt-trials" type="number" value="20" min="1" max="500" />
          </div>
          <div class="field">
            <label>train 比例 (默认 0.7)</label>
            <input id="opt-train-ratio" type="number" step="0.05" min="0.05" max="0.95" value="0.7" />
          </div>
        </div>
        <div class="field-row">
          <div class="field">
            <label>train_end <span class="dim">(留空 = 按 train 比例推导)</span></label>
            <input id="opt-train-end" placeholder="例 2024-09-30；留空则按 train 比例 + start/end 自动切 (PLAN §10 P2)" />
          </div>
          <div class="field">
            <label>valid_end</label>
            <input id="opt-valid-end" placeholder="2024-12-31" />
          </div>
        </div>
        <div id="opt-train-split-preview" class="dim mt-1" style="font-size:12px;"></div>
        <button class="btn btn-primary" id="opt-param-btn">开始寻优</button>
        <div class="progress mt-2"><div class="progress-bar" id="opt-param-bar"></div></div>
        <div class="log mt-2" id="opt-param-log"></div>
        <div id="opt-param-results" class="mt-3"></div>
      </div>

      <div class="card">
        <div class="card-title">AI 代码迭代</div>
        <div class="field-row">
          <div class="field">
            <label>形态</label>
            <select id="ci-form">
              <option value="func" selected>func</option>
              <option value="expr">expr</option>
              <option value="class">class</option>
            </select>
          </div>
          <div class="field">
            <label>Backend</label>
            <select id="ci-backend">
              <option value="mock" selected>mock</option>
              <option value="openai">openai</option>
            </select>
          </div>
        </div>
        <div class="field">
          <label>股票池</label>
          <select id="ci-pool">
            <option value="__none__" selected>无（默认 universe）</option>
          </select>
          <div class="dim mt-1" id="ci-pool-hint"></div>
        </div>
        <div class="field">
          <label>初始代码（粘贴或留空用默认）</label>
          <textarea id="ci-code" placeholder="def factor_func(df): ..."></textarea>
        </div>
        <div class="field">
          <label>需求描述</label>
          <input id="ci-request" value="5 日动量策略" />
        </div>
        <div class="field-row">
          <div class="field">
            <label>轮数</label>
            <input id="ci-rounds" type="number" value="3" min="1" max="10" />
          </div>
          <div class="field">
            <label>采纳标准</label>
            <select id="ci-criterion">
              <option value="sharpe" selected>sharpe</option>
              <option value="calmar">calmar</option>
              <option value="annual_return">annual_return</option>
            </select>
          </div>
        </div>
        <button class="btn btn-primary" id="ci-btn">开始迭代</button>
        <div class="log mt-2" id="ci-log"></div>
        <div id="ci-results" class="mt-3"></div>
      </div>
    </div>
  `;
  $("#opt-param-btn").onclick = () => startOptParam();
  $("#ci-btn").onclick = () => startCodeIter();
  populatePoolSelect("#opt-pool", "opt-pool-hint");
  populatePoolSelect("#ci-pool", "ci-pool-hint");
  restoreActiveJobsForPanel("optimize");
  // PLAN §10 P2：start/end/train_ratio 变化时刷新 train/valid 切分预览
  ["bt-start", "bt-end", "opt-train-ratio"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.addEventListener("input", _previewTrainSplit);
  });
  _previewTrainSplit();
};

function _poolPayload(selectId) {
  const v = $(selectId).value;
  if (v === "__none__") return { pool_name: null, pool_csv: null };
  if (v.startsWith("named:")) return { pool_name: v.slice(6), pool_csv: null };
  return { pool_name: null, pool_csv: "" };
}

// PLAN §10 P2：纯前端预览，按 start/end + train_ratio 推导 train_end，
// 与后端 make_default_train_end 行为一致（取整 + 夹紧到 [start+1, end-1]）。
function _previewTrainSplit() {
  // 优化面板没有自己的 start/end 输入，共享 backtest 面板的 bt-start / bt-end
  const start = (document.getElementById("bt-start") || {}).value || "";
  const end = (document.getElementById("bt-end") || {}).value || "";
  const ratio = parseFloat((document.getElementById("opt-train-ratio") || {}).value) || 0.7;
  const out = document.getElementById("opt-train-split-preview");
  if (!start || !end || !out) return;
  const s = new Date(start);
  const e = new Date(end);
  if (!(s < e)) {
    out.textContent = "⚠ start 必须早于 end";
    return;
  }
  const totalDays = Math.floor((e - s) / 86400000);
  let cutDays = Math.floor(totalDays * ratio);
  cutDays = Math.max(1, Math.min(totalDays - 1, cutDays));
  const cutDate = new Date(s.getTime() + cutDays * 86400000);
  const validStart = new Date(cutDate.getTime() + 86400000);
  out.textContent = `[PLAN §10 P2] 推导：train ${start} ~ ${cutDate.toISOString().slice(0, 10)}  |  valid ${validStart.toISOString().slice(0, 10)} ~ ${end}  (ratio=${ratio})`;
}

async function startOptParam() {
  const strategy = $("#opt-strategy").value;
  const mode = $("#opt-mode").value;
  const trials = parseInt($("#opt-trials").value, 10) || 20;
  const objective = $("#opt-objective").value;
  const train_end = $("#opt-train-end").value.trim();
  const valid_end = $("#opt-valid-end").value.trim();
  const train_ratio = parseFloat($("#opt-train-ratio").value) || 0.7;
  const logEl = $("#opt-param-log");
  const barEl = $("#opt-param-bar");
  const resultsEl = $("#opt-param-results");
  resultsEl.innerHTML = "";
  barEl.classList.add("indeterminate");
  await runJob({
    title: `参数寻优 (${strategy}, ${mode})`,
    panel: "optimize",
    start: () => api.post("/api/optimize/param", {
      strategy, mode, trials, objective, train_end, valid_end, train_ratio,
      ..._poolPayload("#opt-pool"),
    }),
    logEl, progressBarEl: barEl, progressEl: null, metricEl: null,
  });
  barEl.classList.remove("indeterminate");
}

async function startCodeIter() {
  const form = $("#ci-form").value;
  const backend = $("#ci-backend").value;
  const initial_code = $("#ci-code").value.trim();
  const user_request = $("#ci-request").value.trim() || "改进策略";
  const rounds = parseInt($("#ci-rounds").value, 10) || 3;
  const accept_criterion = $("#ci-criterion").value;
  const logEl = $("#ci-log");
  await runJob({
    title: `AI 代码迭代 (${form}, ${backend}, ${rounds} 轮)`,
    panel: "optimize",
    start: () => api.post("/api/optimize/code-iter", {
      form, backend, initial_code, user_request, rounds, accept_criterion,
      start: "2024-06-01", end: "2024-12-31",
      ..._poolPayload("#ci-pool"),
    }),
    logEl, progressBarEl: null, progressEl: null, metricEl: null,
  });
}

// ============================================================
// Panel: Anti-Overfit (P5)
// ============================================================

RENDERERS["anti-overfit"] = function () {
  const root = $("#panel-anti-overfit");
  root.innerHTML = `
    <h1 class="page-title">反过拟合 (P5)</h1>
    <p class="page-sub">6 道防线：时间切分 / Walk-forward / CPCV / Holm / 容量 / 参数高原</p>
    <div class="grid grid-2 mb-3">
      <div class="card">
        <div class="card-title">运行反过拟合评估</div>
        <div class="field-row">
          <div class="field">
            <label>策略</label>
            <select id="ao-strategy"><option value="double_ma" selected>double_ma</option></select>
          </div>
          <div class="field">
            <label>模式</label>
            <select id="ao-mode">
              <option value="quick">quick（P5.1+P5.2）</option>
              <option value="default" selected>default（P5.1/2/3/4）</option>
              <option value="full">full（全部 6 道）</option>
            </select>
          </div>
        </div>
        <div class="field-row">
          <div class="field">
            <label>股票池</label>
            <select id="ao-pool">
              <option value="__none__" selected>无（默认 universe）</option>
            </select>
            <div class="dim mt-1" id="ao-pool-hint"></div>
          </div>
          <div class="field">
            <label>区间</label>
            <input id="ao-range" type="text" value="2024-01-02 ~ 2024-12-31" />
          </div>
        </div>
        <div class="dim mt-1">P5.5 / P5.6 需要额外数据（P5.5 容量 + P5.6 参数平原），默认跳过</div>
        <button class="btn btn-primary mt-2" id="ao-run-btn">运行</button>
        <div class="progress mt-2"><div class="progress-bar" id="ao-bar"></div></div>
        <div class="log mt-2" id="ao-log"></div>
      </div>

      <div class="card">
        <div class="card-title">综合过拟合风险</div>
        <div id="ao-summary">
          <div class="dim">运行后在此查看结果</div>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-title">历史报告</div>
      <div id="ao-list" class="dim">加载中...</div>
    </div>
  `;

  // 拉股票池选项
  (async () => {
    const opts = await fetchPoolOptions();
    const sel = $("#ao-pool");
    if (sel) {
      sel.innerHTML = opts.map(o => `<option value="${o.value}">${o.label}</option>`).join("");
    }
  })();

  // 解析区间
  function parseRange() {
    const raw = $("#ao-range").value.trim();
    const m = raw.split(/[~～]/).map(s => s.trim());
    if (m.length !== 2) return { start: "2024-01-02", end: "2024-12-31" };
    return { start: m[0], end: m[1] };
  }

  $("#ao-run-btn").onclick = async () => {
    const strategy = $("#ao-strategy").value;
    const mode = $("#ao-mode").value;
    const quick = mode === "quick";
    const full = mode === "full";
    const { start, end } = parseRange();
    const payload = {
      strategy, quick, full, start, end,
      n_windows: 3,
      n_cpcv_blocks: 5, n_cpcv_k: 2,
      n_plateau_samples: 20,
      ..._poolPayload("#ao-pool"),
    };
    const logEl = $("#ao-log");
    const progressBarEl = $("#ao-bar");
    await runJob({
      title: `P5 反过拟合 (${strategy}, ${mode})`,
      panel: "anti-overfit",
      start: () => api.post("/api/anti-overfit/run", payload),
      logEl, progressBarEl, progressEl: null, metricEl: null,
      onResult: (result) => {
        renderAntiOverfitSummary(result);
        loadAntiOverfitList();
      },
    });
  };

  loadAntiOverfitList();
};

function renderAntiOverfitSummary(result) {
  const box = $("#ao-summary");
  if (!box) return;
  if (!result) {
    box.innerHTML = `<div class="dim">无结果</div>`;
    return;
  }
  const score = result.risk_score;
  const level = result.risk_level;
  const color = level === "low" ? "pos" : level === "medium" ? "warn" : "neg";
  const notes = (result.risk_notes || []).map(n => `<li>${esc(n)}</li>`).join("");
  const fmt = (v, unit = "") => (v == null || !isFinite(v)) ? "—" : `${Number(v).toFixed(3)}${unit}`;
  const pct = v => v == null ? "—" : `${(v * 100).toFixed(1)}%`;

  // PLAN §10 P1：P5 输出当前为 EXPERIMENTAL，禁止晋级。
  // 用顶部醒目 banner 阻断 "low risk ⇒ 可实盘" 的误读。
  const credibility = result.credibility || "EXPERIMENTAL";
  const promotionAllowed = result.promotion_allowed === true;
  const bannerStyle = promotionAllowed
    ? "background:#1a3d1a;border:1px solid #2a5a2a;color:#7fd07f;padding:10px 14px;border-radius:6px;margin-bottom:12px;font-weight:600;"
    : "background:#3d1a1a;border:1px solid #7a2a2a;color:#ff9b9b;padding:10px 14px;border-radius:6px;margin-bottom:12px;font-weight:600;";
  const bannerText = promotionAllowed
    ? `✅ credibility=${esc(credibility)}，允许晋级`
    : `⚠ EXPERIMENTAL — 当前 P5 输出禁止晋级 (credibility=${esc(credibility)}, promotion_allowed=false)。详见 PLAN §10 P1。`;

  box.innerHTML = `
    <div style="${bannerStyle}">${bannerText}</div>
    <div class="kv-grid">
      <div class="kv"><div class="kv-label">综合风险分</div>
        <div class="kv-value ${color}" style="font-size: 32px;">${fmt(score)}</div>
        <div class="kv-sub">${level === "low" ? "⚠ 低分（仍属 EXPERIMENTAL）" : level === "medium" ? "🟡 中等" : "❌ 高风险"}</div>
      </div>
      <div class="kv"><div class="kv-label">P5.1 test 夏普</div><div class="kv-value">${fmt(result.p51_test_sharpe)}</div></div>
      <div class="kv"><div class="kv-label">P5.2 WF 稳健性</div><div class="kv-value">${fmt(result.p52_robustness)}</div></div>
      <div class="kv"><div class="kv-label">P5.3 CPCV mean</div><div class="kv-value">${fmt(result.p53_cpcv_mean)}</div></div>
      <div class="kv"><div class="kv-label">P5.3 CI 下界</div><div class="kv-value">${fmt(result.p53_cpcv_ci_low)}</div></div>
      <div class="kv"><div class="kv-label">P5.4 Holm p_adj</div><div class="kv-value">${fmt(result.p54_holm_p_adjusted)}</div></div>
      <div class="kv"><div class="kv-label">P5.5 推荐 AUM</div>
        <div class="kv-value">${result.p55_recommended_aum == null ? "—" : (result.p55_recommended_aum / 1e6).toFixed(1) + "M"}</div>
        <div class="kv-sub">${esc(result.p55_risk_level || "—")}</div>
      </div>
      <div class="kv"><div class="kv-label">P5.6 plateau</div>
        <div class="kv-value">${pct(result.p56_plateau_ratio)}</div>
        <div class="kv-sub">${esc(result.p56_rating || "—")}</div>
      </div>
    </div>
    ${notes ? `<div class="mt-3"><div class="dim">提示</div><ul class="ao-notes">${notes}</ul></div>` : ""}
  `;
}

async function loadAntiOverfitList() {
  const box = $("#ao-list");
  if (!box) return;
  try {
    const r = await api.get("/api/anti-overfit/list");
    const groups = r.groups || [];
    if (groups.length === 0) {
      box.innerHTML = `<div class="dim">尚无报告</div>`;
      return;
    }
    box.innerHTML = groups.map(g => `
      <div class="mb-2">
        <div class="card-title-sm">${esc(g.strategy)}</div>
        <div class="file-list">
          ${g.files.map(f => `<div class="file-item">
            <span>${esc(f.name)}</span>
            <a href="#" data-strategy="${esc(g.strategy)}" data-runid="${esc(f.name)}" class="ao-load-link">查看</a>
          </div>`).join("")}
        </div>
      </div>
    `).join("");
    $$(".ao-load-link", box).forEach(a => {
      a.onclick = async (e) => {
        e.preventDefault();
        const strategy = a.dataset.strategy;
        const runId = a.dataset.runid;
        try {
          const r = await api.get(`/api/anti-overfit/${strategy}/${runId}`);
          renderAntiOverfitSummary(r);
        } catch (err) {
          console.error("加载失败:", err);
          box.innerHTML += `<div class="alert error mt-2">加载失败: ${err.message}</div>`;
        }
      };
    });
  } catch (err) {
    box.innerHTML = `<div class="dim">加载失败: ${esc(err.message)}</div>`;
  }
}

// ============================================================
// Panel: Reports
// ============================================================

let currentReportIframe = null;
RENDERERS.reports = async function () {
  const root = $("#panel-reports");
  root.innerHTML = `
    <h1 class="page-title">报告中心</h1>
    <p class="page-sub">所有历史回测、寻优、AI 迭代报告</p>
    <div class="grid mb-3" style="grid-template-columns: 360px 1fr; gap: 16px;">
      <div class="card" id="report-list" style="max-height: calc(100vh - 200px); overflow-y: auto;"></div>
      <div id="report-viewer" class="card" style="padding: 0; min-height: calc(100vh - 200px);">
        <p class="muted" style="padding: 24px;">← 选择左侧报告查看</p>
      </div>
    </div>
  `;
  try {
    const data = await api.get("/api/reports");
    const list = data.runs || [];
    const box = $("#report-list");
    box.innerHTML = "";
    if (!list.length) {
      box.innerHTML = `<p class="muted">暂无报告</p>`;
      return;
    }
    for (const r of list) {
      const item = el("div", {
        className: "card mb-1",
        style: "padding: 10px 12px; cursor: pointer;",
        onclick: () => viewReport(r.run_id),
      },
        el("div", { className: "flex-between" },
          el("div", {},
            el("div", { className: "mono", style: "font-size: 12px;", textContent: r.strategy || r.kind }),
            el("div", { className: "dim", style: "font-size: 10.5px; margin-top: 2px;",
              textContent: `${fmtDate(r.start_date || r.mtime_iso)}` })
          ),
          el("div", { className: `mono ${colorClass(r.total_return)}`, style: "font-size: 13px;",
            textContent: fmtPct(r.total_return) })
        )
      );
      box.append(item);
    }
  } catch (e) {
    root.innerHTML = `<div class="alert error">加载失败: ${e.message}</div>`;
  }
};

async function viewReport(runId) {
  const viewer = $("#report-viewer");
  if (!viewer) return;
  viewer.innerHTML = `<p class="muted" style="padding: 24px;">加载中…</p>`;
  // 优先嵌入 report.html（如果有）
  try {
    const htmlInfo = await api.get(`/api/reports/${runId}/html`);
    if (htmlInfo.url) {
      if (currentReportIframe) currentReportIframe.remove();
      const iframe = el("iframe", { src: htmlInfo.url, className: "report-frame", style: "border: none;" });
      viewer.innerHTML = "";
      viewer.append(iframe);
      currentReportIframe = iframe;
      return;
    }
  } catch (e) {
    // 没有 html，回退到 summary
  }
  // 退化：显示 summary
  try {
    const summary = await api.get(`/api/reports/${runId}/summary`);
    viewer.innerHTML = "";
    viewer.append(
      el("div", { style: "padding: 24px;" },
        el("h3", { textContent: "报告概览" }),
        el("pre", { className: "mono", style: "background: var(--bg-base); padding: 12px; border-radius: 4px; overflow: auto;",
          textContent: JSON.stringify(summary, null, 2) })
      )
    );
  } catch (e) {
    viewer.innerHTML = `<p class="muted" style="padding: 24px;">无法加载报告: ${e.message}</p>`;
  }
}

// ============================================================
// Panel: Settings
// ============================================================

RENDERERS.settings = async function () {
  const root = $("#panel-settings");
  root.innerHTML = `
    <h1 class="page-title">设置</h1>
    <p class="page-sub">API keys、路径、运行时配置</p>
    <div class="card mb-3">
      <div class="card-title">环境变量</div>
      <p class="muted mb-2">以下环境变量从 .env 或系统读取。API key 仅在内存中标识，不会上传。</p>
      <div id="env-status"></div>
    </div>
    <div class="card mb-3">
      <div class="card-title">运行时设置</div>
      <div id="runtime-settings"></div>
    </div>
    <div class="card">
      <div class="card-title">路径</div>
      <div id="path-info"></div>
    </div>
  `;
  try {
    const s = await api.get("/api/settings");
    const envBox = $("#env-status");
    envBox.innerHTML = "";
    for (const [k, v] of Object.entries(s.env || {})) {
      envBox.append(
        el("div", { className: "flex-between mb-1", style: "padding: 6px 0; border-bottom: 1px solid var(--border);" },
          el("span", { className: "mono", textContent: k }),
          v ? tag("已配置", "ok") : tag("未配置", "err")
        )
      );
    }
    const setBox = $("#runtime-settings");
    setBox.innerHTML = `<pre class="mono" style="background: var(--bg-base); padding: 12px; border-radius: 4px;">${JSON.stringify(s.settings, null, 2) || "{}"}</pre>`;
    setBox.append(
      el("button", { className: "btn mt-2", onclick: () => alert("TODO: 设置编辑") }, "编辑设置")
    );
  } catch (e) {
    root.innerHTML = `<div class="alert error">加载失败: ${e.message}</div>`;
  }
  try {
    const paths = await api.get("/api/paths");
    const box = $("#path-info");
    box.innerHTML = "";
    for (const [k, v] of Object.entries(paths)) {
      box.append(
        el("div", { className: "flex-between mb-1", style: "padding: 6px 0; border-bottom: 1px solid var(--border);" },
          el("span", { className: "muted", textContent: k }),
          el("span", { className: "mono", style: "font-size: 11px;", textContent: v })
        )
      );
    }
  } catch (e) {}
};

// ============================================================
// 启动
// ============================================================

function tick() {
  const ts = $("#ts-now");
  if (ts) ts.textContent = new Date().toLocaleString("zh-CN", { hour12: false });
}
setInterval(tick, 1000);
tick();

const initial = (location.hash || "#dashboard").replace(/^#/, "");
showPanel(initial);
