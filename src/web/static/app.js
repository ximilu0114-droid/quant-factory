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
const fmtDateTime = (s) => {
  if (!s) return "—";
  const value = new Date(s);
  return Number.isNaN(value.getTime()) ? String(s) : value.toLocaleString("zh-CN", { hour12: false });
};
const esc = (s) => String(s == null ? "" : s)
  .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
  .replace(/"/g, "&quot;").replace(/'/g, "&#39;");

const tag = (text, kind = "mut") => el("span", { className: `tag tag-${kind}`, textContent: text });
const sign = (v) => v > 0 ? "pos" : v < 0 ? "neg" : "neutral";
const colorClass = (v) => sign(v);

// ============================================================
// 导航
// ============================================================

const PANELS = ["studio", "workflow", "protocol", "dashboard", "workbench", "daily", "data", "universe", "generate", "strategies", "backtest", "optimize", "anti-overfit", "governance", "locked-oos", "reports", "settings"];
const PANEL_TITLES = {
  studio: "策略实验室",
  workflow: "研究工作流",
  protocol: "研究协议",
  dashboard: "历史总览",
  workbench: "监督工作台",
  daily: "每日操作",
  data: "数据",
  universe: "股票池",
  generate: "策略生成",
  strategies: "策略库",
  backtest: "日频回测",
  optimize: "AI 优化",
  "anti-overfit": "反过拟合",
  governance: "候选晋级与导出",
  "locked-oos": "Locked OOS",
  reports: "回测结果与证据",
  settings: "运行环境",
};

const TOOL_PANELS = new Set(["protocol", "data", "universe", "generate", "strategies", "backtest", "optimize", "anti-overfit", "governance", "locked-oos"]);
const MUTATION_CONTROLS = ["universe-upload-btn", "gen-btn", "bt-btn", "opt-run-btn", "m7-run-btn"];

let currentPanel = "studio";
let wsCurrent = null;
let workflowState = null;
let dashboardChartBox = null;

window.addEventListener("resize", () => {
  if (!dashboardChartBox?.isConnected || !window.Plotly?.Plots?.resize) return;
  window.requestAnimationFrame(() => {
    if (dashboardChartBox?.isConnected) window.Plotly.Plots.resize(dashboardChartBox);
  });
}, { passive: true });

function showPanel(name) {
  if (["workflow", "protocol", "workbench", "universe", "generate", "strategies", "backtest", "anti-overfit", "governance", "locked-oos", "dashboard"].includes(name)) name = "studio";
  if (!PANELS.includes(name)) name = "studio";
  currentPanel = name;
  $$(".panel").forEach(p => p.classList.add("hidden"));
  const panel = $(`#panel-${name}`);
  panel.classList.remove("hidden");
  $$(".nav-item[data-panel]").forEach(a => a.classList.toggle("active", a.dataset.panel === name));
  $("#rail-menu-toggle")?.classList.toggle("active", TOOL_PANELS.has(name));
  $("#topbar-kicker").textContent = name === "workflow" ? "当前研究批次" : "研究工作台";
  $("#topbar-title").textContent = name === "workflow"
    ? (workflowState?.campaign?.label || "加载研究批次…")
    : PANEL_TITLES[name];
  $("#topbar-back").classList.toggle("invisible", name === "workflow");
  if (name === "studio") {
    $("#topbar-kicker").textContent = "QUANTFACTORY";
    $("#mode-badge").textContent = "历史回测";
    $("#topbar-back").classList.add("invisible");
  }
  closeRailMenu();
  // 调用对应渲染器
  const fn = RENDERERS[name];
  if (fn) Promise.resolve(fn()).finally(() => applyReadOnlyBoundary(panel, name));
  // 关闭可能打开的报告 iframe
  if (name !== "reports" && currentReportIframe) {
    currentReportIframe.remove();
    currentReportIframe = null;
  }
}

$$(".nav-item[data-panel]").forEach(a => {
  a.addEventListener("click", (e) => {
    e.preventDefault();
    const name = a.dataset.panel;
    history.replaceState(null, "", `#${name}`);
    showPanel(name);
  });
});

window.addEventListener("hashchange", () => {
  const name = location.hash.replace(/^#/, "") || "workflow";
  showPanel(name);
});

function navigatePanel(name) {
  const target = PANELS.includes(name) ? name : "workflow";
  history.replaceState(null, "", `#${target}`);
  showPanel(target);
}

function closeRailMenu() {
  const menu = $("#rail-menu");
  const toggle = $("#rail-menu-toggle");
  if (menu) menu.classList.add("hidden");
  if (toggle) toggle.setAttribute("aria-expanded", "false");
}

$("#rail-menu-toggle")?.addEventListener("click", (event) => {
  event.stopPropagation();
  const menu = $("#rail-menu");
  const toggle = $("#rail-menu-toggle");
  const willOpen = menu?.classList.contains("hidden");
  menu?.classList.toggle("hidden", !willOpen);
  toggle?.setAttribute("aria-expanded", String(Boolean(willOpen)));
});

$$('#rail-menu [data-panel]').forEach((item) => {
  item.addEventListener("click", (event) => {
    event.preventDefault();
    navigatePanel(item.dataset.panel);
  });
});

$("#topbar-back")?.addEventListener("click", () => navigatePanel("studio"));
document.addEventListener("click", (event) => {
  if (!event.target.closest("#rail-menu") && !event.target.closest("#rail-menu-toggle")) {
    closeRailMenu();
  }
});

function openDetail({ kicker = "EVIDENCE DETAIL", title = "证据详情", body = null }) {
  const backdrop = $("#detail-backdrop");
  $("#detail-kicker").textContent = kicker;
  $("#detail-title").textContent = title;
  const target = $("#detail-body");
  target.innerHTML = "";
  if (body?.nodeType) target.append(body);
  else if (Array.isArray(body)) {
    const list = el("ul", { className: "drawer-list" });
    for (const item of body) list.append(el("li", {}, String(item)));
    target.append(list);
  } else if (body != null) {
    target.append(el("p", { className: "drawer-copy", textContent: String(body) }));
  }
  backdrop.classList.remove("hidden");
  document.body.classList.add("drawer-open");
  $("#detail-close")?.focus();
}

function closeDetail() {
  $("#detail-backdrop")?.classList.add("hidden");
  document.body.classList.remove("drawer-open");
}

$("#detail-close")?.addEventListener("click", closeDetail);
$("#detail-backdrop")?.addEventListener("click", (event) => {
  if (event.target.id === "detail-backdrop") closeDetail();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    closeDetail();
    closeRailMenu();
  }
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
    const previous = this.conn;
    if (previous) {
      try { previous.close(); } catch (e) {}
    }
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const url = `${proto}://${location.host}/ws/${jobId}`;
    const conn = new WebSocket(url);
    this.conn = conn;
    this.jobId = jobId;
    wsCurrent = conn;
    setStatus("connecting", "连接中…");
    conn.onopen = () => {
      if (this.conn === conn) setStatus("connected", `已连接 ${jobId.slice(0, 6)}`);
    };
    conn.onclose = () => {
      if (this.conn !== conn) return;
      this.conn = null;
      this.jobId = null;
      setStatus("disconnected", "未连接");
    };
    conn.onerror = () => {
      if (this.conn === conn) setStatus("error", "连接错误");
    };
    conn.onmessage = (ev) => {
      let data;
      try { data = JSON.parse(ev.data); } catch (e) { return; }
      dispatchEvent(jobId, data);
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
  } else if (t === "error") {
    state.error = p.message || "任务失败";
    const line = { ts: new Date().toTimeString().slice(0, 8), level: "error", msg: state.error };
    state.logBuffer.push(line);
    if (state.refs.logEl?.isConnected) {
      state.refs.logEl.append(makeLogLine("error", line.msg));
      state.refs.logEl.scrollTop = state.refs.logEl.scrollHeight;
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
      state.refs.statusEl.textContent = status === "done" ? "完成" : status.toUpperCase();
    }
    if (state.refs.onDone) state.refs.onDone(state.result, { status, error: state.error });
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
      state.refs.onDone(state.result, { status: state.status, error: state.error });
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
    "data.publish_snapshot": { logEl: "#data-publish-log", progressBarEl: "#data-publish-bar" },
  },
  backtest: {
    backtest: { logEl: "#bt-log", metricEl: "#bt-metrics" },
  },
  generate: {
    generate: { logEl: "#gen-log", metricEl: "#gen-metrics" },
  },
  optimize: {
    "optimize.artifact_family": { logEl: "#opt-m6-log", progressBarEl: "#opt-m6-bar" },
  },
  "anti-overfit": {
    "anti_overfit.m7_artifact_family": { logEl: "#m7-log", progressBarEl: "#m7-bar", metricEl: "#m7-result" },
  },
};

function setStatus(kind, text) {
  const dot = $("#ws-status");
  const txt = $("#ws-status-text");
  if (dot) dot.className = `status-dot ${kind === "connected" ? "connected" : kind === "error" ? "error" : ""}`;
  if (txt) txt.textContent = text;
}

async function applyReadOnlyBoundary(root, panelName) {
  if (!root || ["studio", "optimize", "data", "reports"].includes(panelName)) return;
  if (!workflowState) {
    try { await ensureWorkflow(); } catch (error) { /* Fail closed below. */ }
  }
  const writablePanels = new Set(workflowState?.capabilities?.writable_panels || []);
  if (workflowState?.capabilities?.demo_mutations_enabled && writablePanels.has(panelName)) {
    if ((panelName === "generate" || panelName === "backtest" || panelName === "optimize") && !root.querySelector(".demo-boundary-banner")) {
      const banner = el("div", { className: "boundary-banner demo-boundary-banner", role: "status" },
        el("i", { className: "ph ph-flask", ariaHidden: "true" }),
        el("div", {},
          el("strong", {}, "本机 DEMO 可执行"),
          el("p", {}, "结果固定标记为 DEMO / EXPERIMENTAL；不会访问 Locked OOS，也不能自动推动策略晋级。"),
        ),
      );
      const subtitle = root.querySelector(".page-sub");
      if (subtitle) subtitle.insertAdjacentElement("afterend", banner);
      else root.prepend(banner);
    }
    return;
  }
  const controls = MUTATION_CONTROLS
    .map((id) => root.querySelector(`#${id}`))
    .filter(Boolean);
  controls.push(...root.querySelectorAll("[data-mutation]"));

  const panelReasons = {
    data: "当前后端没有授权数据快照操作；请刷新页面并确认运行的是当前版本。",
    generate: "当前后端没有授权策略生成；请刷新页面并确认运行的是当前版本。",
    backtest: "当前后端没有授权日频回测；请刷新页面并确认运行的是当前版本。",
    optimize: "当前后端没有授权 M6 操作；请刷新页面并确认运行的是当前版本。",
    "anti-overfit": "当前后端没有授权 M7 操作；请刷新页面并确认运行的是当前版本。",
    settings: "当前后端没有授权安全设置更新；请刷新页面并确认运行的是当前版本。",
  };
  const reason = panelReasons[panelName] || workflowState?.capabilities?.blocked_reason
    || "当前后端没有授权此操作；请刷新页面并确认运行的是当前版本。";

  for (const control of controls) {
    control.disabled = true;
    control.setAttribute("aria-disabled", "true");
    control.classList.add("blocked-action");
    control.title = reason;
  }

  if ((controls.length || panelName === "settings") && !root.querySelector(".boundary-banner")) {
    const banner = el("div", { className: "boundary-banner", role: "status" },
      el("i", { className: "ph ph-lock-simple", ariaHidden: "true" }),
      el("div", {},
        el("strong", {}, "只读边界"),
        el("p", {}, reason),
      ),
    );
    const subtitle = root.querySelector(".page-sub");
    if (subtitle) subtitle.insertAdjacentElement("afterend", banner);
    else root.prepend(banner);
  }

  if ((panelName === "optimize" || panelName === "anti-overfit") && !workflowState) {
    try { await ensureWorkflow(); } catch (error) { /* The read-only boundary remains active. */ }
  }

  if (panelName === "anti-overfit" && workflowState?.sources?.m7 && !root.querySelector(".strict-m7-strip")) {
    const m7 = workflowState.sources.m7;
    const strip = el("div", { className: "strict-m7-strip" },
      el("div", {}, el("span", { className: "section-kicker", textContent: "STRICT M7 PROJECTION" }), el("strong", {}, `严格门禁：${m7.status}`)),
      el("span", { className: `event-status status-${statusKind(m7.status)}`, textContent: m7.credibility }),
      el("span", { className: "muted", textContent: `${(m7.blockers || []).length} 个 blocker · 未触碰 Locked OOS` }),
    );
    const banner = root.querySelector(".boundary-banner");
    if (banner) banner.insertAdjacentElement("afterend", strip);
    else root.prepend(strip);
  }

  if (panelName === "optimize" && workflowState?.sources?.m6 && !root.querySelector(".m6-history-strip")) {
    const m6 = workflowState.sources.m6;
    const strip = el("div", { className: "strict-m7-strip m6-history-strip" },
      el("div", {}, el("span", { className: "section-kicker", textContent: "AUTHENTICATED M6 HISTORY" }), el("strong", {}, `注册表：${m6.integrity}`)),
      el("span", { className: `event-status status-${statusKind(m6.credibility)}`, textContent: `${m6.credibility} · NOT FROZEN` }),
      el("span", { className: "muted", textContent: `${m6.family_count} 家族 · ${m6.candidate_execution_count} 候选执行 · ${m6.recommendation_event_count} 运行内推荐` }),
    );
    const banner = root.querySelector(".boundary-banner");
    if (banner) banner.insertAdjacentElement("afterend", strip);
    else root.prepend(strip);
  }
}

// ============================================================
// API helpers
// ============================================================

async function parseApiResponse(response, path) {
  const contentType = response.headers.get("content-type") || "";
  let payload = null;
  if (contentType.includes("application/json")) {
    try { payload = await response.json(); } catch (e) { payload = null; }
  } else {
    try { payload = await response.text(); } catch (e) { payload = null; }
  }
  if (!response.ok) {
    const rawDetail = payload && typeof payload === "object"
      ? (payload.detail ?? payload.error ?? payload.message)
      : payload;
    const detail = rawDetail && typeof rawDetail === "object"
      ? JSON.stringify(rawDetail)
      : String(rawDetail || "请求失败");
    throw new Error(`${response.status} · ${detail}`);
  }
  return payload;
}

function newIdempotencyKey() {
  if (globalThis.crypto?.randomUUID) return globalThis.crypto.randomUUID();
  return `web-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

const api = {
  async get(path) {
    const r = await fetch(path);
    return parseApiResponse(r, path);
  },
  async post(path, body) {
    const r = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json", "Idempotency-Key": newIdempotencyKey() },
      body: JSON.stringify(body || {}),
    });
    return parseApiResponse(r, path);
  },
  async put(path, body) {
    const r = await fetch(path, {
      method: "PUT",
      headers: { "Content-Type": "application/json", "Idempotency-Key": newIdempotencyKey() },
      body: JSON.stringify(body || {}),
    });
    return parseApiResponse(r, path);
  },
  async del(path) {
    const r = await fetch(path, {
      method: "DELETE",
      headers: { "Idempotency-Key": newIdempotencyKey() },
    });
    return parseApiResponse(r, path);
  },
  async upload(path, formData) {
    const r = await fetch(path, {
      method: "POST",
      headers: { "Idempotency-Key": newIdempotencyKey() },
      body: formData,
    });
    return parseApiResponse(r, path);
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
    ["总收益", fmtPct(metrics.total_return), "ph-trend-up"],
    ["年化", fmtPct(metrics.annual_return), "ph-chart-line-up"],
    ["夏普", fmtNum(metrics.sharpe), "ph-scales"],
    ["卡玛", fmtNum(metrics.calmar), "ph-gauge"],
    ["最大回撤", fmtPct(metrics.max_drawdown), "ph-trend-down"],
    ["年化波动", fmtPct(metrics.volatility), "ph-wave-sine"],
    ["胜率", fmtPct(metrics.win_rate), "ph-target"],
    ["换手率", fmtPct(metrics.turnover), "ph-arrows-clockwise"],
    ["交易笔数", String(metrics.n_trades || 0), "ph-receipt"],
  ];
  for (const [label, value, icon] of items) {
    let cls = "neutral";
    if (label === "总收益" || label === "年化" || label === "胜率" || label === "换手率") cls = sign(metrics.total_return || metrics.annual_return || 0);
    if (label === "最大回撤") cls = "neg";
    if (label === "夏普" || label === "卡玛") cls = (metrics.sharpe > 1 ? "pos" : metrics.sharpe < 0 ? "neg" : "neutral");
    box.append(
      el("div", { className: "metric-card" },
        el("div", { className: "metric-label" },
          el("i", { className: `ph ${icon}`, ariaHidden: "true" }),
          label,
        ),
        el("div", { className: `metric-value ${cls}`, textContent: value }),
      )
    );
  }
}

// ============================================================
// Panel: Dashboard
// ============================================================

const RENDERERS = {};

const STATUS_KINDS = {
  SEALED: "ok", VERIFIED: "ok", PASSED: "ok", COMPLETE: "ok",
  BLOCKED: "err", ERROR: "err", FAILED: "err",
  INDETERMINATE: "warn", UNVERIFIED: "warn", DEMO: "warn", EXPERIMENTAL: "warn",
  "READ ONLY": "info", "NOT EVALUATED": "mut", NOT_RUN: "mut", CANDIDATE: "info",
};

function statusKind(value) {
  return STATUS_KINDS[String(value || "").toUpperCase()] || "mut";
}

async function ensureWorkflow(force = false) {
  if (!workflowState || force) workflowState = await api.get("/api/workflow");
  return workflowState;
}

function detailGrid(entries) {
  const box = el("dl", { className: "detail-grid" });
  for (const [label, value, mono = false] of entries) {
    box.append(
      el("div", { className: "detail-row" },
        el("dt", {}, label),
        el("dd", { className: mono ? "mono" : "", textContent: value || "—" }),
      ),
    );
  }
  return box;
}

function workflowStageButton(stage, index, total) {
  const button = el("button", {
    className: `stage-step stage-${stage.state || "future"}`,
    type: "button",
    ariaLabel: `${stage.label}：${stage.status}`,
    onclick: () => navigatePanel(stage.panel),
  });
  button.append(
    el("span", { className: "stage-label", textContent: stage.label }),
    el("span", { className: "stage-track", ariaHidden: "true" },
      el("span", { className: "stage-node" },
        el("i", {
          className: stage.state === "complete" ? "ph ph-check" : stage.state === "active" ? "ph ph-dot-outline" : "",
        }),
      ),
    ),
    el("span", { className: `stage-status status-${statusKind(stage.status)}`, textContent: stage.status }),
    el("span", {
      className: "stage-time",
      textContent: stage.timestamp ? fmtDateTime(stage.timestamp) : (index === total - 1 ? "等待前置阶段" : "待开始"),
    }),
  );
  return button;
}

function openStageEvidence(stage) {
  const body = el("div", {},
    detailGrid([
      ["阶段", stage.label],
      ["状态", stage.status],
      ["只读来源", stage.endpoint, true],
      ["更新时间", fmtDateTime(stage.timestamp)],
    ]),
    el("p", { className: "drawer-copy", textContent: stage.summary }),
  );
  openDetail({ kicker: "WORKFLOW STAGE", title: stage.label, body });
}

RENDERERS.workflow = async function () {
  const root = $("#panel-workflow");
  root.innerHTML = `<div class="workflow-loading"><span></span>正在核验协议、快照与证据链…</div>`;
  try {
    const data = await ensureWorkflow(true);
    $("#topbar-title").textContent = data.campaign.label;
    $("#mode-badge").textContent = data.capabilities.mode;
    $("#mode-badge").className = "mode-badge mode-demo";
    root.innerHTML = `
      <h1 class="sr-only">QuantFactory 研究工作流</h1>
      <section class="workflow-pipeline" aria-label="研究阶段">
        <div class="workflow-pipeline-inner" id="workflow-stages"></div>
      </section>
      <section class="workflow-main">
        <div class="gate-pane">
          <header class="gate-heading">
            <div>
              <p class="section-kicker">NEXT REQUIRED DECISION</p>
              <h2>下一步：补全并封存研究协议</h2>
              <p>协议仍为 DEMO 草案。只有所有 owner 决策项被确认并形成不可变版本后，后续阶段才可进入正式研究。</p>
            </div>
            <button class="btn btn-quiet" id="workflow-protocol-btn" type="button"><i class="ph ph-clipboard-text"></i>查看研究协议</button>
          </header>
          <div class="gate-checks" id="workflow-checks"></div>
          <footer class="gate-actions">
            <button class="btn btn-primary" id="workflow-blockers-btn" type="button"><i class="ph ph-list-checks"></i>查看阻断项</button>
            <span class="gate-estimate">Web 仅允许 DEMO 策略生成/回测；不写入协议、不触碰 Locked OOS</span>
          </footer>
        </div>
        <aside class="evidence-pane">
          <header class="evidence-heading">
            <div><p class="section-kicker">VERIFIED ACTIVITY</p><h2>活动与证据日志</h2></div>
            <button class="icon-button" id="workflow-refresh" type="button" aria-label="刷新工作流" title="刷新"><i class="ph ph-arrows-clockwise"></i></button>
          </header>
          <div class="event-table-wrap"><table class="event-table">
            <thead><tr><th>时间</th><th>事件</th><th>来源</th><th>详情</th></tr></thead>
            <tbody id="workflow-events"></tbody>
          </table></div>
        </aside>
      </section>
    `;

    const stagesBox = $("#workflow-stages");
    data.stages.forEach((stage, index) => stagesBox.append(workflowStageButton(stage, index, data.stages.length)));

    const checksBox = $("#workflow-checks");
    data.checks.forEach((check) => {
      const passed = check.state === "passed";
      checksBox.append(el("div", { className: `gate-check ${passed ? "passed" : "blocked"}` },
        el("span", { className: "check-icon" }, el("i", { className: passed ? "ph ph-check" : "ph ph-x" })),
        el("div", { className: "check-copy" },
          el("strong", {}, check.title),
          el("p", {}, check.detail),
        ),
        el("span", { className: "check-source mono", textContent: check.source }),
        el("button", {
          className: "text-button", type: "button", textContent: "查看",
          onclick: () => openDetail({
            kicker: "GATE EVIDENCE",
            title: check.title,
            body: detailGrid([["结论", passed ? "PASSED" : "BLOCKED"], ["证据来源", check.source], ["说明", check.detail]]),
          }),
        }),
      ));
    });

    const eventsBox = $("#workflow-events");
    if (!data.events.length) {
      eventsBox.append(el("tr", {}, el("td", { colSpan: 4, className: "empty-state" }, "尚无可验证事件")));
    } else {
      data.events.forEach((event) => {
        eventsBox.append(el("tr", {},
          el("td", { className: "event-time", textContent: fmtDateTime(event.timestamp) }),
          el("td", {}, el("strong", {}, event.event), el("span", { className: `event-status status-${statusKind(event.status)}`, textContent: event.status })),
          el("td", { className: "mono", textContent: event.source }),
          el("td", {}, el("button", {
            className: "text-button", type: "button", textContent: "查看",
            onclick: () => openDetail({
              kicker: "PROVENANCE EVENT",
              title: event.event,
              body: detailGrid([["时间", fmtDateTime(event.timestamp)], ["状态", event.status], ["来源", event.source, true], ["对象", event.detail, true]]),
            }),
          })),
        ));
      });
    }

    $("#workflow-protocol-btn").onclick = () => navigatePanel("protocol");
    $("#workflow-blockers-btn").onclick = () => openDetail({
      kicker: "OWNER DECISIONS REQUIRED",
      title: `${data.sources.protocol.tbd_count} 项协议阻断`,
      body: data.sources.protocol.tbd_fields,
    });
    $("#workflow-refresh").onclick = () => RENDERERS.workflow();
    $$(".stage-step", stagesBox).forEach((button, index) => {
      button.addEventListener("contextmenu", (event) => {
        event.preventDefault();
        openStageEvidence(data.stages[index]);
      });
    });
  } catch (error) {
    root.innerHTML = `<div class="alert error">工作流投影加载失败：${esc(error.message)}</div>`;
  }
};

let protocolEditorState = { name: "", revision: null, versions: [] };

function protocolPayloadFromEditor() {
  let payload;
  try { payload = JSON.parse($("#protocol-editor").value); }
  catch (error) { throw new Error(`协议 JSON 无法解析：${error.message}`); }
  const name = $("#protocol-name").value.trim();
  if (!name) throw new Error("请填写协议名称");
  payload.name = name;
  if (protocolEditorState.revision === null) {
    Object.assign(payload, {
      version: "0.0.0", content_hash: "", parent_content_hash: "", created_at: "", author: "",
    });
  }
  return { name, protocol: payload, expected_revision: protocolEditorState.revision };
}

function renderProtocolIssues(result) {
  const box = $("#protocol-validation");
  if (!box) return;
  const structural = result.structural_issues || [];
  const sealIssues = result.seal_issues || [];
  box.innerHTML = "";
  box.append(el("div", { className: "flex flex-gap mb-2" },
    tag(structural.length ? `结构问题 ${structural.length}` : "结构通过", structural.length ? "err" : "ok"),
    tag(sealIssues.length ? `待确认 ${sealIssues.length}` : "可封存", sealIssues.length ? "warn" : "ok"),
  ));
  const items = sealIssues.length ? sealIssues : structural;
  if (!items.length) box.append(el("p", { className: "muted", textContent: "字段完整，可填写确认人后封存。" }));
  for (const issue of items.slice(0, 80)) {
    box.append(el("div", { className: "decision-row" },
      el("code", { textContent: issue.path }), el("span", { textContent: issue.message }),
    ));
  }
}

function renderProtocolVersions(versions) {
  protocolEditorState.versions = versions || [];
  const box = $("#protocol-versions");
  const select = $("#protocol-revision-base");
  box.innerHTML = "";
  select.innerHTML = "";
  for (const item of protocolEditorState.versions) {
    box.append(el("div", { className: "flex-between mb-1" },
      el("span", { className: "mono", textContent: `v${item.version} · ${item.content_hash.slice(0, 12)}` }),
      tag(item.author || "unknown", "mut"),
    ));
    select.append(el("option", { value: item.content_hash, textContent: `v${item.version} · ${item.content_hash.slice(0, 12)}` }));
  }
  if (!protocolEditorState.versions.length) {
    box.append(el("p", { className: "muted", textContent: "尚无封存版本" }));
    select.append(el("option", { value: "", textContent: "尚无封存版本" }));
  } else select.value = protocolEditorState.versions.at(-1).content_hash;
}

async function loadProtocolDraft(name) {
  const data = await api.get(`/api/protocols/${encodeURIComponent(name)}/draft`);
  protocolEditorState = { name, revision: data.draft_revision, versions: data.versions || [] };
  $("#protocol-name").value = name;
  $("#protocol-editor").value = JSON.stringify(data.protocol, null, 2);
  $("#protocol-revision-label").textContent = `草案版本指纹 ${data.draft_revision.slice(0, 12)}`;
  renderProtocolIssues(data);
  renderProtocolVersions(data.versions || []);
}

RENDERERS.protocol = async function () {
  const root = $("#panel-protocol");
  root.innerHTML = `<div class="workflow-loading"><span></span>正在读取研究协议…</div>`;
  try {
    const inventory = await api.get("/api/protocols");
    root.innerHTML = `
      <div class="detail-page-heading">
        <div><p class="section-kicker">RESEARCH PROTOCOL</p><h1 class="page-title">研究协议</h1><p class="page-sub">编辑草案、查看所有未决项；封存后内容不可覆盖，只能产生带父哈希的新版本。</p></div>
        <button class="btn btn-quiet" id="protocol-new" type="button"><i class="ph ph-plus"></i>另存新草案</button>
      </div>
      <div class="grid grid-2 mb-3">
        <section class="card">
          <div class="card-title">草案编辑器</div>
          <div class="field-row">
            <div class="field"><label>已有草案</label><select id="protocol-select"></select></div>
            <div class="field"><label>协议名称 <span class="required">*</span></label><input id="protocol-name" pattern="[a-z0-9_-]+" /></div>
          </div>
          <div class="dim mb-2 mono" id="protocol-revision-label">—</div>
          <div class="field"><label>协议 JSON</label><textarea id="protocol-editor" spellcheck="false" style="min-height: 640px; font-family: var(--font-mono); font-size: 11px;"></textarea></div>
          <div class="flex flex-gap mt-2">
            <button class="btn" id="protocol-validate" type="button"><i class="ph ph-check-circle"></i>校验</button>
            <button class="btn btn-primary" id="protocol-save" type="button" data-mutation><i class="ph ph-floppy-disk"></i>保存草案</button>
          </div>
        </section>
        <div>
          <section class="card mb-3"><div class="card-title">校验结果</div><div id="protocol-validation"></div></section>
          <section class="card mb-3">
            <div class="card-title">封存首版</div>
            <p class="muted mb-2">只有所有 TBD-USER 和结构问题清零后才会成功。确认人是审计身份，不是密码学签名。</p>
            <div class="field"><label>确认人 <span class="required">*</span></label><input id="protocol-author" placeholder="例如 owner / ximilu" /></div>
            <button class="btn btn-primary mt-2" id="protocol-seal" type="button" data-mutation><i class="ph ph-seal-check"></i>封存不可变首版</button>
          </section>
          <section class="card">
            <div class="card-title">不可变版本链与修订</div>
            <div id="protocol-versions" class="mb-2"></div>
            <div class="field"><label>修订基线</label><select id="protocol-revision-base"></select></div>
            <div class="field-row">
              <div class="field"><label>确认人</label><input id="protocol-revise-author" /></div>
              <div class="field"><label>版本递增</label><select id="protocol-bump"><option value="patch">patch</option><option value="minor">minor</option><option value="major">major</option></select></div>
            </div>
            <div class="field"><label>只填写变更字段的 JSON patch</label><textarea id="protocol-patch" spellcheck="false" placeholder='{"gross_exposure_cap": 0.9}' style="min-height: 150px; font-family: var(--font-mono);"></textarea></div>
            <button class="btn mt-2" id="protocol-revise" type="button" data-mutation>创建封存修订版</button>
          </section>
          <div id="protocol-action-result" class="mt-2"></div>
        </div>
      </div>
    `;
    const select = $("#protocol-select");
    for (const item of inventory.drafts || []) {
      select.append(el("option", { value: item.name, textContent: `${item.name} · ${item.seal_issues.length} 待确认` }));
    }
    const initialName = (inventory.drafts || []).find(item => item.name === "default")?.name
      || inventory.drafts?.[0]?.name;
    if (!initialName) throw new Error("没有协议模板");
    select.value = initialName;
    await loadProtocolDraft(initialName);
    select.onchange = () => loadProtocolDraft(select.value).catch(error => {
      $("#protocol-action-result").innerHTML = `<div class="alert error">${esc(error.message)}</div>`;
    });
    $("#protocol-new").onclick = () => {
      let payload = {};
      try { payload = JSON.parse($("#protocol-editor").value); } catch (error) {}
      Object.assign(payload, { name: "", version: "0.0.0", content_hash: "", parent_content_hash: "", created_at: "", author: "" });
      protocolEditorState = { name: "", revision: null, versions: [] };
      $("#protocol-name").value = "";
      $("#protocol-editor").value = JSON.stringify(payload, null, 2);
      $("#protocol-revision-label").textContent = "新草案（尚未保存）";
      renderProtocolVersions([]);
      $("#protocol-name").focus();
    };
    $("#protocol-validate").onclick = async () => {
      const box = $("#protocol-action-result");
      try {
        const result = await api.post("/api/protocols/validate", protocolPayloadFromEditor());
        renderProtocolIssues(result); box.innerHTML = `<div class="alert info">校验完成，未写入文件。</div>`;
      } catch (error) { box.innerHTML = `<div class="alert error">${esc(error.message)}</div>`; }
    };
    $("#protocol-save").onclick = async () => {
      const box = $("#protocol-action-result");
      try {
        const payload = protocolPayloadFromEditor();
        const result = await api.put(`/api/protocols/${encodeURIComponent(payload.name)}/draft`, payload);
        protocolEditorState.revision = result.draft_revision;
        protocolEditorState.name = payload.name;
        $("#protocol-editor").value = JSON.stringify(result.protocol, null, 2);
        $("#protocol-revision-label").textContent = `草案版本指纹 ${result.draft_revision.slice(0, 12)}`;
        renderProtocolIssues(result); workflowState = null;
        box.innerHTML = `<div class="alert success">草案已保存；这不会自动封存或启动研究。</div>`;
      } catch (error) { box.innerHTML = `<div class="alert error">${esc(error.message)}</div>`; }
    };
    $("#protocol-seal").onclick = async () => {
      const box = $("#protocol-action-result");
      try {
        const payload = protocolPayloadFromEditor();
        const author = $("#protocol-author").value.trim();
        if (!author || !payload.expected_revision) throw new Error("请先保存当前草案并填写确认人");
        const result = await api.post(`/api/protocols/${encodeURIComponent(payload.name)}/seal`, {
          name: payload.name, author, expected_revision: payload.expected_revision,
        });
        workflowState = null; await loadProtocolDraft(payload.name);
        box.innerHTML = `<div class="alert success">已封存 v${esc(result.version)} · ${esc(result.content_hash.slice(0, 12))}</div>`;
      } catch (error) { box.innerHTML = `<div class="alert error">${esc(error.message)}</div>`; }
    };
    $("#protocol-revise").onclick = async () => {
      const box = $("#protocol-action-result");
      try {
        const name = $("#protocol-name").value.trim();
        const author = $("#protocol-revise-author").value.trim();
        const base = $("#protocol-revision-base").value;
        if (!name || !author || !base) throw new Error("请选择封存基线并填写确认人");
        const patch = JSON.parse($("#protocol-patch").value || "{}");
        const result = await api.post(`/api/protocols/${encodeURIComponent(name)}/revise`, {
          name, base_content_hash: base, patch, author, bump: $("#protocol-bump").value,
        });
        workflowState = null; await loadProtocolDraft(name);
        box.innerHTML = `<div class="alert success">修订版 v${esc(result.version)} 已封存，原版本保持不变。</div>`;
      } catch (error) { box.innerHTML = `<div class="alert error">${esc(error.message)}</div>`; }
    };
  } catch (error) {
    root.innerHTML = `<div class="alert error">协议加载失败：${esc(error.message)}</div>`;
  }
};

function base64FromBytes(bytes) {
  let binary = "";
  for (const value of new Uint8Array(bytes)) binary += String.fromCharCode(value);
  return btoa(binary);
}

function bytesFromBase64(value) {
  const binary = atob(value);
  return Uint8Array.from(binary, character => character.charCodeAt(0));
}

function canonicalJson(value) {
  if (Array.isArray(value)) return `[${value.map(canonicalJson).join(",")}]`;
  if (value && typeof value === "object") {
    return `{${Object.keys(value).sort().map(key => `${JSON.stringify(key)}:${canonicalJson(value[key])}`).join(",")}}`;
  }
  return JSON.stringify(value);
}

function downloadJson(filename, payload) {
  const blob = new Blob([JSON.stringify(payload, null, 2) + "\n"], { type: "application/json" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob); link.download = filename; link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

async function generateLifecycleKeyBundle() {
  if (!globalThis.crypto?.subtle) throw new Error("当前浏览器不支持 WebCrypto");
  const roles = ["ENGINEERING_REVIEWER", "RESEARCH_OWNER", "INDEPENDENT_EVALUATOR", "FORWARD_REVIEWER", "EXPORT_OWNER"];
  const publicKeys = [], privateKeys = [];
  for (const role of roles) {
    const pair = await crypto.subtle.generateKey({ name: "Ed25519" }, true, ["sign", "verify"]);
    const keyId = `local-${role.toLowerCase().replaceAll("_", "-")}`;
    const publicKey = base64FromBytes(await crypto.subtle.exportKey("raw", pair.publicKey));
    const privateKey = base64FromBytes(await crypto.subtle.exportKey("pkcs8", pair.privateKey));
    publicKeys.push({ key_id: keyId, role, public_key: publicKey });
    privateKeys.push({ key_id: keyId, role, private_key_pkcs8: privateKey, public_key: publicKey });
  }
  return {
    publicPolicy: { keys: publicKeys },
    privateBundle: {
      schema_version: "quantfactory.local-lifecycle-private-keys.v1",
      warning: "PRIVATE KEYS - KEEP OFFLINE - NEVER COMMIT",
      keys: privateKeys,
    },
  };
}

async function signLifecycleRequest(request, privateBundle) {
  if (!request?.required_role) throw new Error("待签请求缺少 required_role");
  if (privateBundle?.schema_version !== "quantfactory.local-lifecycle-private-keys.v1") throw new Error("私钥包格式不正确");
  const key = (privateBundle.keys || []).find(item => item.role === request.required_role);
  if (!key) throw new Error(`私钥包不含角色 ${request.required_role}`);
  const privateKey = await crypto.subtle.importKey(
    "pkcs8", bytesFromBase64(key.private_key_pkcs8), { name: "Ed25519" }, false, ["sign"],
  );
  const signature = await crypto.subtle.sign(
    { name: "Ed25519" }, privateKey, new TextEncoder().encode(canonicalJson(request)),
  );
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(canonicalJson(request)));
  return {
    schema_version: "quantfactory.signed-lifecycle-transition.v1",
    request,
    request_hash: Array.from(new Uint8Array(digest)).map(value => value.toString(16).padStart(2, "0")).join(""),
    key_id: key.key_id,
    algorithm: "Ed25519",
    signature: base64FromBytes(signature),
  };
}

function bytesFromHex(value) {
  if (!/^[0-9a-f]{64}$/.test(value)) throw new Error("request hash 不是 SHA-256");
  return Uint8Array.from(value.match(/../g), item => Number.parseInt(item, 16));
}

async function signLockedRequest(request, requestHash, privateBundle) {
  if (privateBundle?.schema_version !== "quantfactory.local-lifecycle-private-keys.v1") throw new Error("私钥包格式不正确");
  const key = (privateBundle.keys || []).find(item => item.role === "RESEARCH_OWNER");
  if (!key) throw new Error("私钥包不含 RESEARCH_OWNER");
  const privateKey = await crypto.subtle.importKey(
    "pkcs8", bytesFromBase64(key.private_key_pkcs8), { name: "Ed25519" }, false, ["sign"],
  );
  const signature = await crypto.subtle.sign({ name: "Ed25519" }, privateKey, bytesFromHex(requestHash));
  return {
    signed: {
      schema_version: "quantfactory.signed-locked-evaluation-request.v1",
      request,
      request_hash: requestHash,
      owner_key_id: key.key_id,
      algorithm: "Ed25519",
      signature: base64FromBytes(signature),
    },
    ownerKeys: { [key.key_id]: key.public_key },
  };
}

async function generateOneTimeCredential() {
  const bytes = crypto.getRandomValues(new Uint8Array(32));
  const credential = base64FromBytes(bytes).replaceAll("+", "-").replaceAll("/", "_").replace(/=+$/, "");
  const hash = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(credential));
  return {
    credential,
    credential_hash: Array.from(new Uint8Array(hash)).map(value => value.toString(16).padStart(2, "0")).join(""),
  };
}

function governanceLifecycleByCandidate(data, candidateId) {
  return (data.lifecycle || []).find(item => item.candidate_id === candidateId)
    || { candidate_id: candidateId, stage: "IDEA", next: [] };
}

RENDERERS.governance = async function () {
  const root = $("#panel-governance");
  root.innerHTML = `<div class="workflow-loading"><span></span>正在验证候选、签名链和导出包…</div>`;
  try {
    const data = await api.get("/api/governance");
    root.innerHTML = `
      <div class="detail-page-heading"><div><p class="section-kicker">SIGNED PROMOTION</p><h1 class="page-title">候选晋级与导出</h1><p class="page-sub">冻结是人工选择；晋级是独立角色签名。页面能完成流程，但不会把缺失证据自动当作通过。</p></div><button class="btn" id="governance-refresh">刷新证据</button></div>
      <div class="card mb-3">
        <div class="card-title">1 · 冻结 M6 候选</div>
        <div class="field"><label>已验证 M6 候选</label><select id="freeze-candidate"><option value="">请选择</option></select></div>
        <div id="m6-freeze-blockers" class="mb-2"></div>
        <div class="field-row"><div class="field"><label>确认人</label><input id="freeze-owner" placeholder="owner identity" /></div><div class="field"><label>审批依据</label><input id="freeze-reference" placeholder="为什么冻结这个候选；原文只做哈希" /></div></div>
        <button class="btn btn-primary" id="freeze-btn" data-mutation>冻结所选候选</button><div id="freeze-result" class="mt-2"></div>
      </div>
      <div class="grid grid-2 mb-3">
        <section class="card">
          <div class="card-title">2 · 初始化五角色公钥信任策略</div>
          <p class="muted mb-2">服务器只保存公钥。可在浏览器本地生成五把独立密钥；私钥包会下载到你的电脑，不会上传。</p>
          <textarea id="trust-policy-json" spellcheck="false" style="min-height:280px;font-family:var(--font-mono);font-size:11px;"></textarea>
          <div class="flex flex-gap mt-2"><button class="btn" id="trust-generate">本地生成密钥包</button><button class="btn btn-primary" id="trust-save" data-mutation>封存公钥策略</button></div>
          <div id="trust-result" class="mt-2"></div>
        </section>
        <section class="card">
          <div class="card-title">当前信任状态</div><div id="trust-status"></div>
          <div class="card-title mt-3">候选生命周期</div><div id="lifecycle-list"></div>
        </section>
      </div>
      <div class="grid grid-2 mb-3">
        <section class="card">
          <div class="card-title">3 · 生成待签晋级请求</div>
          <div class="field"><label>候选</label><select id="lifecycle-candidate"><option value="">请选择</option></select></div>
          <div class="field"><label>目标阶段</label><select id="lifecycle-stage"><option value="">先选择候选</option></select></div>
          <div class="field"><label>证据哈希 JSON（字段名必须精确匹配）</label><textarea id="lifecycle-evidence" spellcheck="false" style="min-height:220px;font-family:var(--font-mono);"></textarea></div>
          <div class="field-row"><div class="field"><label>审批人</label><input id="lifecycle-actor" /></div><div class="field"><label>唯一 nonce</label><input id="lifecycle-nonce" /></div></div>
          <div class="field"><label>理由</label><input id="lifecycle-reason" /></div>
          <button class="btn" id="lifecycle-build" data-mutation>生成规范请求</button>
        </section>
        <section class="card">
          <div class="card-title">4 · 在浏览器签名并导入</div>
          <div class="field"><label>规范待签请求 JSON</label><textarea id="lifecycle-request" spellcheck="false" style="min-height:260px;font-family:var(--font-mono);font-size:11px;"></textarea></div>
          <div class="field"><label>选择本机私钥包（不会上传）</label><input id="lifecycle-private-file" type="file" accept="application/json,.json" /></div>
          <button class="btn btn-primary" id="lifecycle-sign-import" data-mutation>本地签名并导入</button>
          <details class="mt-2"><summary class="muted">导入外部签名 JSON</summary><textarea id="lifecycle-signed" spellcheck="false" style="min-height:180px;font-family:var(--font-mono);"></textarea><button class="btn mt-1" id="lifecycle-import" data-mutation>验证并导入</button></details>
          <div id="lifecycle-result" class="mt-2"></div>
        </section>
      </div>
      <div class="card">
        <div class="card-title">5 · 导出候选与审批</div>
        <p class="muted mb-2">只有生命周期已到 LOCKED_OOS_PASS、干净重放和执行合同齐备的封存包才会出现在这里。批准仍使用上面的本地签名流程。</p>
        <div id="export-list"></div>
      </div>
    `;
    const m6Select = $("#freeze-candidate");
    const lifecycleSelect = $("#lifecycle-candidate");
    const candidateIds = new Set();
    for (const item of data.m6_candidates || []) {
      for (const ranked of item.ranked_candidates || []) {
        const candidate = ranked.candidate_id;
        candidateIds.add(candidate);
        const frozen = (data.frozen_candidates || []).some(entry => entry.candidate_id === candidate);
        m6Select.append(el("option", {
          value: `${item.m6_run_id}|${candidate}`,
          textContent: `#${ranked.rank} ${candidate.slice(0, 12)} · ${ranked.recommended ? "M6 推荐" : "合格候选"} · ${frozen ? "已冻结" : "待选择"}`,
          disabled: frozen,
        }));
      }
    }
    const m6Blockers = $("#m6-freeze-blockers");
    if (!(data.m6_candidates || []).length) {
      m6Blockers.append(el("div", { className: "alert warn", textContent: "当前没有可冻结的完整 M6 证据。请在 M6 页面重新运行一次当前版本；旧目录不会被静默补写。" }));
    }
    if ((data.invalid_m6 || []).length) {
      const details = el("details", {}, el("summary", { className: "muted", textContent: `${data.invalid_m6.length} 份旧 M6 证据未通过当前校验` }));
      for (const blocker of data.invalid_m6) details.append(el("div", { className: "dim mono mt-1", textContent: blocker }));
      m6Blockers.append(details);
    }
    for (const item of data.lifecycle || []) candidateIds.add(item.candidate_id);
    for (const candidate of candidateIds) lifecycleSelect.append(el("option", { value: candidate, textContent: candidate }));
    const trust = data.trust_policy || {};
    $("#trust-policy-json").value = JSON.stringify({ keys: [] }, null, 2);
    const trustStatus = $("#trust-status");
    trustStatus.append(tag(trust.configured ? "PUBLIC POLICY SEALED" : "NOT CONFIGURED", trust.configured ? "ok" : "warn"));
    if (trust.configured) {
      trustStatus.append(detailGrid([["policy hash", trust.policy_hash, true], ["公钥数", trust.keys.length], ["服务器私钥", "无"]]));
      for (const item of trust.keys) trustStatus.append(el("div", { className: "dim mono mt-1", textContent: `${item.role} · ${item.key_id} · ${item.public_key_sha256.slice(0, 12)}` }));
    } else trustStatus.append(el("p", { className: "muted mt-2", textContent: trust.blocker || "尚未初始化" }));
    const lifecycleList = $("#lifecycle-list");
    if (!(data.lifecycle || []).length) lifecycleList.append(el("p", { className: "muted", textContent: "尚无候选生命周期事件" }));
    for (const item of data.lifecycle || []) lifecycleList.append(el("div", { className: "flex-between mb-1" },
      el("span", { className: "mono", textContent: item.candidate_id.slice(0, 12) }), tag(item.stage, statusKind(item.stage)),
    ));
    const updateStage = () => {
      const candidate = lifecycleSelect.value;
      const state = governanceLifecycleByCandidate(data, candidate);
      const stageSelect = $("#lifecycle-stage"); stageSelect.innerHTML = "";
      for (const item of state.next || []) stageSelect.append(el("option", { value: item.stage, textContent: `${item.stage} · ${item.required_role}` }));
      if (!(state.next || []).length) stageSelect.append(el("option", { value: "", textContent: "当前没有可进入的下一阶段" }));
      const next = state.next?.[0];
      $("#lifecycle-evidence").value = JSON.stringify(Object.fromEntries((next?.required_evidence_keys || []).map(key => [key, ""])), null, 2);
      $("#lifecycle-nonce").value = `web-${Date.now()}-${Math.random().toString(16).slice(2)}`;
    };
    lifecycleSelect.onchange = updateStage;
    $("#lifecycle-stage").onchange = () => {
      const state = governanceLifecycleByCandidate(data, lifecycleSelect.value);
      const next = (state.next || []).find(item => item.stage === $("#lifecycle-stage").value);
      $("#lifecycle-evidence").value = JSON.stringify(Object.fromEntries((next?.required_evidence_keys || []).map(key => [key, ""])), null, 2);
    };
    $("#governance-refresh").onclick = () => RENDERERS.governance();
    $("#freeze-btn").onclick = async () => {
      const box = $("#freeze-result");
      try {
        const [m6_run_id, candidate_id] = m6Select.value.split("|");
        if (!candidate_id) throw new Error("请选择待冻结候选");
        const result = await api.post("/api/governance/freeze", {
          m6_run_id, candidate_id, approved_by: $("#freeze-owner").value.trim(), approval_reference: $("#freeze-reference").value.trim(),
        });
        box.innerHTML = `<div class="alert success">候选已冻结 · freeze ${esc(result.freeze_hash.slice(0, 12))}</div>`;
        setTimeout(() => RENDERERS.governance(), 600);
      } catch (error) { box.innerHTML = `<div class="alert error">${esc(error.message)}</div>`; }
    };
    $("#trust-generate").onclick = async () => {
      const box = $("#trust-result");
      try {
        const generated = await generateLifecycleKeyBundle();
        $("#trust-policy-json").value = JSON.stringify(generated.publicPolicy, null, 2);
        downloadJson("quantfactory-lifecycle-private-keys.json", generated.privateBundle);
        box.innerHTML = `<div class="alert warn"><strong>私钥包已下载。</strong>请移到安全位置，绝对不要提交 Git；服务器尚未保存任何内容。</div>`;
      } catch (error) { box.innerHTML = `<div class="alert error">${esc(error.message)}</div>`; }
    };
    $("#trust-save").onclick = async () => {
      const box = $("#trust-result");
      try {
        const payload = JSON.parse($("#trust-policy-json").value);
        const result = await api.post("/api/governance/trust-policy", payload);
        box.innerHTML = `<div class="alert success">公钥策略已封存 · ${esc(result.policy_hash.slice(0, 12))}</div>`;
        setTimeout(() => RENDERERS.governance(), 600);
      } catch (error) { box.innerHTML = `<div class="alert error">${esc(error.message)}</div>`; }
    };
    $("#lifecycle-build").onclick = async () => {
      const box = $("#lifecycle-result");
      try {
        const result = await api.post("/api/governance/transitions/request", {
          candidate_id: lifecycleSelect.value, to_stage: $("#lifecycle-stage").value,
          evidence_hashes: JSON.parse($("#lifecycle-evidence").value), actor: $("#lifecycle-actor").value.trim(),
          reason: $("#lifecycle-reason").value.trim(), nonce: $("#lifecycle-nonce").value.trim(),
        });
        $("#lifecycle-request").value = JSON.stringify(result.request, null, 2);
        box.innerHTML = `<div class="alert info">待签请求已生成 · 角色 ${esc(result.required_role)} · ${esc(result.request_hash.slice(0, 12))}</div>`;
      } catch (error) { box.innerHTML = `<div class="alert error">${esc(error.message)}</div>`; }
    };
    const importSigned = async signed => {
      const result = await api.post("/api/governance/transitions/import", { signed_transition: signed });
      $("#lifecycle-result").innerHTML = `<div class="alert success">签名验证通过，当前阶段 ${esc(result.state.stage)}</div>`;
      setTimeout(() => RENDERERS.governance(), 700);
    };
    $("#lifecycle-sign-import").onclick = async () => {
      const box = $("#lifecycle-result");
      try {
        const request = JSON.parse($("#lifecycle-request").value);
        const file = $("#lifecycle-private-file").files?.[0];
        if (!file) throw new Error("请选择本机私钥包");
        const signed = await signLifecycleRequest(request, JSON.parse(await file.text()));
        $("#lifecycle-signed").value = JSON.stringify(signed, null, 2);
        await importSigned(signed);
      } catch (error) { box.innerHTML = `<div class="alert error">${esc(error.message)}</div>`; }
    };
    $("#lifecycle-import").onclick = async () => {
      const box = $("#lifecycle-result");
      try { await importSigned(JSON.parse($("#lifecycle-signed").value)); }
      catch (error) { box.innerHTML = `<div class="alert error">${esc(error.message)}</div>`; }
    };
    const exportList = $("#export-list");
    if (!(data.exports || []).length) exportList.append(el("div", { className: "alert info", textContent: "当前没有满足封装前置条件的 export candidate；这里不是隐藏功能，而是尚无合格输入。" }));
    for (const item of data.exports || []) {
      const row = el("div", { className: "card mb-2" },
        el("div", { className: "flex-between" }, el("span", { className: "mono", textContent: item.package_id }), tag(item.status, item.status === "EXPORT_APPROVED" ? "ok" : "warn")),
        el("div", { className: "dim mt-1", textContent: `candidate ${item.candidate_id} · ${item.file_count} files` }),
        el("div", { className: "flex flex-gap mt-2" },
          el("a", { className: "btn", href: `/api/exports/${item.package_id}/download`, textContent: "下载 ZIP" }),
          ...(!item.approval ? [el("button", { className: "btn", textContent: "生成导出审批请求", onclick: async () => {
            try {
              const actor = prompt("EXPORT_OWNER 审批人标识") || "";
              const reason = prompt("审批理由") || "";
              const nonce = `export-${Date.now()}`;
              const result = await api.post(`/api/exports/${item.package_id}/approval-request`, { actor, reason, nonce });
              $("#lifecycle-request").value = JSON.stringify(result.request, null, 2);
              $("#lifecycle-request").scrollIntoView({ behavior: "smooth" });
            } catch (error) { $("#lifecycle-result").innerHTML = `<div class="alert error">${esc(error.message)}</div>`; }
          } })] : []),
        ),
      );
      exportList.append(row);
    }
    if (lifecycleSelect.options.length > 1) { lifecycleSelect.selectedIndex = 1; updateStage(); }
  } catch (error) {
    root.innerHTML = `<div class="alert error">晋级中心加载失败：${esc(error.message)}</div>`;
  }
};

RENDERERS["locked-oos"] = async function () {
  const root = $("#panel-locked-oos");
  root.innerHTML = `<div class="workflow-loading"><span></span>正在加载隔离评估签名入口…</div>`;
  try {
    const governance = await api.get("/api/governance");
    root.innerHTML = `
      <div class="detail-page-heading"><div><p class="section-kicker">ISOLATED EVALUATION</p><h1 class="page-title">Locked OOS</h1><p class="page-sub">页面负责发起、签名和接收回执；真正的评估只在隔离 evaluator 上运行，Web 永不读取 Locked 原始数据。</p></div><span class="large-status status-mut">EXTERNAL ONLY</span></div>
      <div class="alert info mb-3">操作顺序：生成并签名一次性请求 → 下载请求和凭据交给隔离 evaluator → evaluator 运行一次 → 导入回执 → 签署 LOCKED_OOS_PASS 晋级。</div>
      <div class="card mb-3">
        <div class="card-title">1 · 创建并签名 Locked 请求</div>
        <div class="field"><label>RESEARCH_CANDIDATE</label><select id="locked-candidate"><option value="">请选择</option></select></div>
        <div class="field"><label>未签名请求 JSON（所有身份、窗口和哈希都必须来自已封存 evaluator/vault，不会自动猜）</label><textarea id="locked-unsigned" spellcheck="false" style="min-height:320px;font-family:var(--font-mono);font-size:11px;"></textarea></div>
        <div class="flex flex-gap mb-2"><button class="btn" id="locked-template">生成空白模板</button><button class="btn" id="locked-credential">本地生成一次性凭据</button></div>
        <div class="field"><label>选择本机生命周期私钥包（只在浏览器读取）</label><input id="locked-private-file" type="file" accept="application/json,.json" /></div>
        <button class="btn btn-primary" id="locked-sign" data-mutation>校验、签名并下载请求</button><div id="locked-sign-result" class="mt-2"></div>
      </div>
      <div class="grid grid-2">
        <section class="card">
          <div class="card-title">2 · 已签名请求</div>
          <div class="field"><label>Owner 签名的 Locked 请求 JSON</label><textarea id="locked-request" spellcheck="false" style="min-height:260px;font-family:var(--font-mono);font-size:11px;"></textarea></div>
          <div class="field"><label>Owner 公钥 JSON mapping（key_id → base64 raw key）</label><textarea id="locked-owner-keys" spellcheck="false" placeholder='{"research-owner":"...base64..."}' style="min-height:120px;font-family:var(--font-mono);"></textarea></div>
          <div class="field"><label>Evaluator 公钥（base64 raw Ed25519）</label><input id="locked-evaluator-key" /></div>
        </section>
        <section class="card">
          <div class="card-title">3 · 导入 evaluator 回执</div>
          <div class="field"><label>Evaluator 回执 JSON</label><textarea id="locked-receipt" spellcheck="false" style="min-height:300px;font-family:var(--font-mono);font-size:11px;"></textarea></div>
          <div class="field-row"><div class="field"><label>生命周期审批人</label><input id="locked-actor" /></div><div class="field"><label>唯一 nonce</label><input id="locked-nonce" value="locked-web-${Date.now()}" /></div></div>
          <div class="field"><label>理由</label><input id="locked-reason" value="independent locked OOS receipt verified" /></div>
          <button class="btn btn-primary" id="locked-import" data-mutation>验证并保存签名链</button><div id="locked-result" class="mt-2"></div>
        </section>
      </div>
      <div class="card mt-3"><div class="card-title">当前候选准入状态</div><div id="locked-lifecycle"></div></div>
    `;
    const candidateSelect = $("#locked-candidate");
    for (const item of governance.lifecycle || []) {
      if (item.stage === "RESEARCH_CANDIDATE") candidateSelect.append(el("option", { value: item.candidate_id, textContent: item.candidate_id }));
    }
    $("#locked-template").onclick = () => {
      const candidate = candidateSelect.value;
      const state = (governance.lifecycle || []).find(item => item.candidate_id === candidate);
      if (!state) {
        $("#locked-sign-result").innerHTML = `<div class="alert error">请先选择 RESEARCH_CANDIDATE；若列表为空，请先完成前两次签名晋级。</div>`;
        return;
      }
      const research = state.evidence_hashes?.RESEARCH_CANDIDATE || {};
      const m6 = (governance.m6_candidates || []).find(item => item.recommended_candidate_id === candidate);
      $("#locked-unsigned").value = JSON.stringify({
        schema_version: "quantfactory.locked-evaluation-request.v1",
        reservation_id: "",
        candidate_id: candidate,
        protocol_hash: research.sealed_protocol_hash || "",
        snapshot_id: m6?.snapshot_id || "",
        window: { start: "", end: "" },
        locked_manifest_hash: "",
        candidate_package_hash: "",
        decision_policy_hash: "",
        evaluator_identity_hash: research.external_evaluator_identity_hash || "",
        evaluator_environment_hash: "",
        credential_hash: "",
        issued_at: "",
        expires_at: "",
        nonce: `locked-${Date.now()}-${Math.random().toString(16).slice(2)}`,
      }, null, 2);
      $("#locked-sign-result").innerHTML = `<div class="alert warn">模板只填入已知候选身份；空白项必须由隔离 evaluator/vault 的真实配置填写。</div>`;
    };
    $("#locked-credential").onclick = async () => {
      const box = $("#locked-sign-result");
      try {
        const generated = await generateOneTimeCredential();
        const request = JSON.parse($("#locked-unsigned").value || "{}");
        request.credential_hash = generated.credential_hash;
        $("#locked-unsigned").value = JSON.stringify(request, null, 2);
        downloadJson(`locked-credential-${Date.now()}.json`, {
          schema_version: "quantfactory.local-one-time-credential.v1",
          warning: "SECRET - transfer only to isolated evaluator - never commit",
          credential: generated.credential,
          credential_hash: generated.credential_hash,
        });
        box.innerHTML = `<div class="alert warn"><strong>一次性凭据已下载。</strong>页面不会保存明文；丢失后不得对同一请求自行重试。</div>`;
      } catch (error) { box.innerHTML = `<div class="alert error">${esc(error.message)}</div>`; }
    };
    $("#locked-sign").onclick = async () => {
      const box = $("#locked-sign-result");
      try {
        const file = $("#locked-private-file").files?.[0];
        if (!file) throw new Error("请选择本机生命周期私钥包");
        const checked = await api.post("/api/locked-oos/requests/validate", { request: JSON.parse($("#locked-unsigned").value) });
        const signed = await signLockedRequest(checked.request, checked.request_hash, JSON.parse(await file.text()));
        $("#locked-request").value = JSON.stringify(signed.signed, null, 2);
        $("#locked-owner-keys").value = JSON.stringify(signed.ownerKeys, null, 2);
        downloadJson(`locked-request-${checked.request_hash.slice(0, 12)}.json`, signed.signed);
        downloadJson(`locked-owner-public-key-${checked.request_hash.slice(0, 12)}.json`, signed.ownerKeys);
        box.innerHTML = `<div class="alert success">请求已校验并签名 · ${esc(checked.request_hash)}。接下来把请求、公钥和一次性凭据交给隔离 evaluator。</div>`;
      } catch (error) { box.innerHTML = `<div class="alert error">${esc(error.message)}</div>`; }
    };
    const lifecycle = $("#locked-lifecycle");
    if (!(governance.lifecycle || []).length) lifecycle.append(el("p", { className: "muted", textContent: "尚无生命周期候选；先在“候选晋级与导出”冻结并晋级。" }));
    for (const item of governance.lifecycle || []) lifecycle.append(el("div", { className: "flex-between mb-1" },
      el("span", { className: "mono", textContent: item.candidate_id }), tag(item.stage, statusKind(item.stage)),
    ));
    $("#locked-import").onclick = async () => {
      const box = $("#locked-result");
      try {
        const result = await api.post("/api/locked-oos/chains/import", {
          signed_request: JSON.parse($("#locked-request").value), owner_public_keys: JSON.parse($("#locked-owner-keys").value),
          receipt: JSON.parse($("#locked-receipt").value), evaluator_public_key: $("#locked-evaluator-key").value.trim(),
          actor: $("#locked-actor").value.trim(), reason: $("#locked-reason").value.trim(), nonce: $("#locked-nonce").value.trim(),
        });
        if (result.lifecycle_request) {
          box.innerHTML = `<div class="alert success">签名链验证通过 · outcome ${esc(result.outcome_status)} · 已生成待签晋级请求</div><pre class="mono" style="white-space:pre-wrap;max-height:300px;overflow:auto;">${esc(JSON.stringify(result.lifecycle_request, null, 2))}</pre>`;
          downloadJson(`locked-oos-pass-${result.candidate_id.slice(0, 12)}.json`, result.lifecycle_request);
        } else box.innerHTML = `<div class="alert warn">签名链已验证并保存。${esc(result.blocker)}</div>`;
      } catch (error) { box.innerHTML = `<div class="alert error">${esc(error.message)}</div>`; }
    };
  } catch (error) {
    root.innerHTML = `<div class="alert error">Locked OOS 入口加载失败：${esc(error.message)}</div>`;
  }
};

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
  const inventory = data.run_inventory || {};
  const reportScope = `${inventory.canonical_runs ?? data.n_runs} 次规范运行 · ${inventory.legacy_reports ?? 0} 份旧格式`;
  const cards = [
    { label: "可读取历史报告", value: String(data.n_runs), sub: reportScope },
    { label: "已注册策略", value: String(data.n_strategies), sub: `${data.recent_strategy_identity_count ?? 0} 个最近运行身份` },
    {
      label: "QLib 转换",
      value: data.data_status?.qlib_data?.exists === true
        ? "已生成" : data.data_status?.qlib_data?.exists === false ? "未生成" : "不可核验",
      sub: "",
    },
    {
      label: "原始数据",
      value: data.data_status?.raw_daily?.exists === true
        ? "已拉取" : data.data_status?.raw_daily?.exists === false ? "未拉取" : "不可核验",
      sub: "",
    },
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
    ["历史 ST 缓存（只读）", s.raw_st_status],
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
      const statusTag = exists === true
        ? tag("OK", "ok")
        : exists === false ? tag("缺失", "err") : tag("BLOCKED", "warn");
      return el("tr", {},
        el("td", { textContent: label }),
        el("td", {}, statusTag),
        el("td", {
          className: "num",
          textContent: exists == null ? "—" : String(st?.rows || st?.instruments || st?.calendar_days || 0),
        }),
        el("td", {
          textContent: exists == null ? "未授权读取" : `${st?.first_date || "—"} ~ ${st?.last_date || "—"}`,
        })
      );
    }))
  );
  box.innerHTML = "";
  if (s.access === "BLOCKED") {
    box.append(el("div", { className: "alert warn" },
      el("strong", {}, "数据访问被研究边界阻断"),
      el("div", { className: "mt-1", textContent: s.reason || "缺少显式 DevDataSession" }),
    ));
  }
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
  dashboardChartBox = box;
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
// Panel: Read-only workbench
// ============================================================

RENDERERS.workbench = async function () {
  const root = $("#panel-workbench");
  root.innerHTML = `
    <h1 class="page-title">监督工作台</h1>
    <div class="card mb-3"><div class="flex-between"><div><strong>每日操作</strong><p class="muted">交易日 09:00 更新操作清单，并核对上一交易日的模拟成交。</p></div><button class="btn btn-primary" id="workbench-daily">查看每日操作</button></div></div>
    <p class="page-sub">持久作业身份、状态链和结果摘要（本机只读）</p>
    <div class="alert warn mb-3">前向观察仅为可选诊断，不阻塞导出；这里不会启动、取消或批准任务，线程式作业的 cancel_requested 也不代表底层已终止。</div>
    <div class="grid mb-3" style="grid-template-columns: minmax(460px, 1.2fr) minmax(360px, 1fr); gap: 16px;">
      <div class="card">
        <div class="flex-between mb-2">
          <div class="card-title" style="margin-bottom: 0;">持久作业</div>
          <button class="btn" id="workbench-refresh">刷新</button>
        </div>
        <div id="workbench-jobs"></div>
      </div>
      <div class="card">
        <div class="card-title">选中作业的核验状态链</div>
        <div id="workbench-detail"><p class="muted">选择左侧作业查看完整 hash-chain。</p></div>
      </div>
    </div>
  `;
  $("#workbench-refresh").onclick = () => RENDERERS.workbench();
  $("#workbench-daily").onclick = () => navigatePanel("daily");
  try {
    const payload = await api.get("/api/jobs");
    renderWorkbenchJobs(payload.jobs || []);
  } catch (e) {
    $("#workbench-jobs").innerHTML = `<div class="alert error">加载失败: ${esc(e.message)}</div>`;
  }
};

function renderWorkbenchJobs(jobs) {
  const box = $("#workbench-jobs");
  if (!jobs.length) {
    box.innerHTML = `<p class="muted">暂无持久作业。</p>`;
    return;
  }
  const statusKinds = {
    done: "ok", cancelled: "warn", cancel_requested: "warn",
    running: "info", pending: "mut", error: "err", interrupted: "err",
  };
  const table = el("table", { className: "tbl" },
    el("thead", {}, el("tr", {},
      el("th", { textContent: "任务" }),
      el("th", { textContent: "状态" }),
      el("th", { textContent: "提交时间" }),
      el("th", { textContent: "请求 hash" }),
    )),
    el("tbody", {}, ...jobs.map(job =>
      el("tr", {
        style: "cursor: pointer;",
        onclick: () => loadWorkbenchJob(job.job_id),
      },
        el("td", { textContent: job.name }),
        el("td", {}, tag(job.status, statusKinds[job.status] || "mut")),
        el("td", { textContent: fmtDate(job.submitted_at) }),
        el("td", { textContent: String(job.request_hash || "").slice(0, 12) + "…" }),
      )
    ))
  );
  box.innerHTML = "";
  box.append(table);
}

async function loadWorkbenchJob(jobId) {
  const box = $("#workbench-detail");
  box.innerHTML = `<p class="muted">正在复验状态链…</p>`;
  try {
    const payload = await api.get(`/api/jobs/${encodeURIComponent(jobId)}`);
    const registry = payload.registry || {};
    box.innerHTML = "";
    box.append(
      el("div", { className: "grid grid-2 mb-2" },
        el("div", { className: "metric-card" },
          el("div", { className: "metric-label", textContent: "全局事件数" }),
          el("div", { className: "metric-value", textContent: String(registry.event_count || 0) }),
        ),
        el("div", { className: "metric-card" },
          el("div", { className: "metric-label", textContent: "全局链头" }),
          el("div", { className: "mono", style: "font-size: 11px; overflow-wrap: anywhere;", textContent: registry.chain_head_hash || "—" }),
        ),
      ),
      el("pre", {
        className: "mono",
        style: "background: var(--bg-base); padding: 12px; border-radius: 4px; max-height: 520px; overflow: auto; white-space: pre-wrap; overflow-wrap: anywhere;",
        textContent: JSON.stringify({ job: payload.job, events: payload.events }, null, 2),
      }),
    );
  } catch (e) {
    box.innerHTML = `<div class="alert error">加载失败: ${esc(e.message)}</div>`;
  }
}

// ============================================================
// Panel: Data
// ============================================================

RENDERERS.data = async function () {
  const root = $("#panel-data");
  root.innerHTML = `
    <h1 class="page-title">数据</h1>
    <p class="page-sub">先预估请求量，再一次性拉取、转换并原子发布不可变 DEV snapshot</p>

    <div class="card mb-3 data-projection-card">
      <div class="card-title">已发布数据投影</div>
      <div id="data-access-projection"><p class="muted">正在核验 snapshot manifests 与 DevDataSession…</p></div>
    </div>

    <div class="card mb-3">
      <div class="flex-between mb-2"><div class="card-title">新建不可变快照</div><button class="btn btn-quiet" id="data-template-btn" type="button">填入沪深300完整日频模板</button></div>
      <div class="alert info mb-2">模板按钮只负责显式填表，不会联网。必须先点“预估”，确认请求数和最低耗时后，发布按钮才会开放。</div>
      <div class="field-row">
        <div class="field"><label>快照 ID <span class="required">*</span></label><input id="data-snapshot-id" placeholder="例如 csi300-dev-20260101-20261231-v1" /></div>
        <div class="field"><label>股票池 <span class="required">*</span></label><select id="data-pool"><option value="">请选择已注册股票池</option></select></div>
      </div>
      <div class="field"><label>绑定封存研究协议</label><select id="data-protocol"><option value="">不绑定（仅 DEMO 草案来源）</option></select><p class="field-hint">选择后，快照 provenance 会绑定该不可变协议；这本身不等于研究晋级。</p></div>
      <div class="field-row">
        <div class="field"><label>开始日期 <span class="required">*</span></label><input id="data-start" type="date" /></div>
        <div class="field"><label>结束日期 <span class="required">*</span></label><input id="data-end" type="date" /></div>
      </div>
      <div class="field"><label>数据表 <span class="required">*</span></label><div id="data-table-options" class="grid grid-3"></div></div>
      <div class="field"><label>转换为 Qlib 的字段（逗号分隔） <span class="required">*</span></label><input id="data-fields" placeholder="close,volume,amount,adj_factor,up_limit,down_limit" /></div>
      <div class="field-row">
        <div class="field"><label>历史成分指数代码</label><input id="data-index-codes" placeholder="使用 index_weight 时填写，如 000300.SH" /></div>
        <div class="field"><label>基准指数代码</label><input id="data-benchmark-codes" placeholder="使用 index_daily 时填写，如 000300.SH" /></div>
      </div>
      <div class="flex flex-gap mt-2">
        <button class="btn" id="data-plan-btn" type="button" data-mutation><i class="ph ph-calculator"></i>预估并校验</button>
        <button class="btn btn-primary" id="data-publish-btn" type="button" data-mutation disabled><i class="ph ph-cloud-arrow-down"></i>确认并发布快照</button>
      </div>
      <div id="data-plan-result" class="mt-2"></div>
    </div>
    <div class="card">
      <div class="flex-between"><div class="card-title">发布任务</div><span class="mono" id="data-publish-status">IDLE</span></div>
      <div class="progress-track mt-2"><div class="progress-bar" id="data-publish-bar"></div></div>
      <div class="job-log mt-2" id="data-publish-log"></div>
      <div id="data-publish-result" class="mt-2"></div>
    </div>
  `;
  renderDataAccessProjection();
  try {
    const options = await api.get("/api/data/snapshots/options");
    const pool = $("#data-pool");
    for (const item of options.pools || []) {
      pool.append(el("option", { value: item.name, textContent: `${item.name} · ${item.n_stocks} 只 · ${item.description || ""}` }));
    }
    const protocol = $("#data-protocol");
    for (const item of options.sealed_protocols || []) {
      protocol.append(el("option", { value: `${item.name}|${item.content_hash}`, textContent: `${item.label} · ${item.content_hash.slice(0, 12)}` }));
    }
    const tableBox = $("#data-table-options");
    for (const name of options.tables || []) {
      const id = `data-table-${name}`;
      tableBox.append(el("label", { className: "flex flex-gap", htmlFor: id, style: "align-items:center; padding:6px 0;" },
        el("input", { id, type: "checkbox", value: name, className: "data-table" }),
        el("span", { className: "mono", textContent: name }),
      ));
    }
    let plannedRequest = null;
    const readList = (selector) => selector.value.split(",").map(item => item.trim()).filter(Boolean);
    const requestPayload = () => {
      const payload = {
        snapshot_id: $("#data-snapshot-id").value.trim(),
        start: $("#data-start").value,
        end: $("#data-end").value,
        pool_name: $("#data-pool").value,
        tables: $$(".data-table:checked").map(item => item.value),
        fields: readList($("#data-fields")),
        index_codes: readList($("#data-index-codes")).map(item => item.toUpperCase()),
        benchmark_codes: readList($("#data-benchmark-codes")).map(item => item.toUpperCase()),
      };
      if (protocol.value) {
        [payload.protocol_name, payload.protocol_content_hash] = protocol.value.split("|");
      } else {
        payload.protocol_name = null;
        payload.protocol_content_hash = null;
      }
      if (!payload.snapshot_id || !payload.start || !payload.end || !payload.pool_name) throw new Error("请填写快照 ID、日期和股票池");
      if (!payload.tables.length || !payload.fields.length) throw new Error("请明确选择数据表和转换字段");
      return payload;
    };
    const invalidatePlan = () => {
      plannedRequest = null;
      $("#data-publish-btn").disabled = true;
      $("#data-plan-result").innerHTML = `<p class="muted">参数已变化，请重新预估。</p>`;
    };
    $$("input,select", root).forEach(item => item.addEventListener("change", invalidatePlan));
    $("#data-template-btn").onclick = () => {
      const tables = new Set(["stock_basic", "trade_cal", "daily", "adj_factor", "daily_basic", "stk_limit", "suspend_d", "dividend", "index_daily", "index_weight"]);
      $$(".data-table").forEach(item => { item.checked = tables.has(item.value); });
      $("#data-fields").value = "open,high,low,close,pre_close,volume,amount,turnover_rate,adj_factor,up_limit,down_limit";
      $("#data-index-codes").value = "000300.SH";
      $("#data-benchmark-codes").value = "000300.SH";
      invalidatePlan();
    };
    $("#data-plan-btn").onclick = async () => {
      const box = $("#data-plan-result");
      try {
        const payload = requestPayload();
        const result = await api.post("/api/data/snapshots/plan", payload);
        plannedRequest = JSON.stringify(payload);
        $("#data-publish-btn").disabled = false;
        const byEndpoint = Object.entries(result.requests_by_endpoint || {}).map(([key, value]) => `${key}: ${value}`).join(" · ");
        const protocolLabel = result.protocol_binding?.sealed ? `${result.protocol_binding.label || result.protocol_binding.name} · ${result.protocol_binding.content_hash.slice(0, 12)}` : "DEMO 草案来源";
        box.innerHTML = `<div class="alert success"><strong>计划校验通过</strong><div class="mt-1">${esc(result.pool_size)} 只股票 · ${esc(result.request_count)} 次请求 · 限速最低 ${esc(Math.ceil(result.minimum_rate_limit_seconds))} 秒</div><div class="dim mt-1 mono">协议 ${esc(protocolLabel)} · ${esc(byEndpoint)} · plan ${esc(result.request_plan_hash.slice(0, 12))}</div></div>`;
      } catch (error) {
        plannedRequest = null; $("#data-publish-btn").disabled = true;
        box.innerHTML = `<div class="alert error">${esc(error.message)}</div>`;
      }
    };
    $("#data-publish-btn").onclick = async () => {
      const box = $("#data-publish-result");
      try {
        const payload = requestPayload();
        if (!plannedRequest || JSON.stringify(payload) !== plannedRequest) throw new Error("参数与上次预估不同，请重新预估");
        if (!confirm(`确认联网并发布不可变快照 ${payload.snapshot_id}？同名快照不会被覆盖。`)) return;
        $("#data-publish-status").textContent = "RUNNING";
        $("#data-publish-bar").classList.add("indeterminate");
        await runJob({
          title: `开始发布不可变快照 ${payload.snapshot_id}`,
          start: () => api.post("/api/data/snapshots/publish", payload),
          panel: "data", logEl: $("#data-publish-log"), progressBarEl: $("#data-publish-bar"), statusEl: $("#data-publish-status"),
          onDone: (result, terminal) => {
            $("#data-publish-bar")?.classList.remove("indeterminate");
            if (terminal.status !== "done") {
              box.innerHTML = `<div class="alert error">发布失败：${esc(terminal.error || "请查看日志")}</div>`;
              return;
            }
            workflowState = null;
            const output = result.stdout || "发布完成";
            box.innerHTML = `<div class="alert success"><strong>快照发布完成</strong><pre class="mono" style="white-space:pre-wrap; max-height:260px; overflow:auto;">${esc(output)}</pre></div>`;
            renderDataAccessProjection();
          },
        });
      } catch (error) { box.innerHTML = `<div class="alert error">${esc(error.message)}</div>`; }
    };
    restoreActiveJobsForPanel("data");
  } catch (error) {
    $("#data-plan-result").innerHTML = `<div class="alert error">数据准备入口加载失败：${esc(error.message)}</div>`;
  }
};

async function renderDataAccessProjection() {
  const box = $("#data-access-projection");
  if (!box) return;
  box.innerHTML = "";
  try {
    const workflow = await ensureWorkflow();
    const snapshots = workflow.sources.snapshots;
    box.append(
      el("div", { className: "grid grid-3 mb-2" },
        el("div", { className: "metric-card" },
          el("div", { className: "metric-label", textContent: "发现的 DEV manifests" }),
          el("div", { className: "metric-value", textContent: String(snapshots.discovered_count ?? snapshots.count) }),
          el("div", { className: "metric-sub", textContent: `${snapshots.projected_count ?? 0} 可解析 · ${snapshots.blocked_count ?? 0} 阻断` }),
        ),
        el("div", { className: "metric-card" },
          el("div", { className: "metric-label", textContent: "快照可信度" }),
          el("div", { className: "metric-value warn", textContent: snapshots.credibility }),
        ),
        el("div", { className: "metric-card" },
          el("div", { className: "metric-label", textContent: "正式研究认证" }),
          el("div", { className: "metric-value neg", textContent: snapshots.research_ready ? "READY" : "BLOCKED" }),
        ),
      ),
      detailGrid([
        ["最新已发现目录", snapshots.newest_discovered?.directory_id || "—", true],
        ["投影状态", snapshots.newest_discovered?.projection_status || "—"],
        ["manifest 大小", snapshots.newest_discovered?.manifest_size_bytes == null ? "—" : `${snapshots.newest_discovered.manifest_size_bytes.toLocaleString()} bytes`, true],
        ["最新可解析 snapshot", snapshots.latest?.snapshot_id || "—", true],
        ["claimed manifest hash", snapshots.latest?.manifest_hash || "—", true],
        ["max event date", snapshots.latest?.max_event_date || "—", true],
      ]),
    );
    for (const blocker of snapshots.blockers || []) {
      box.append(el("p", { className: "data-blocker", textContent: blocker }));
    }
    const access = workflow.sources.data_access || {};
    box.append(el("div", { className: `data-access-result ${access.access === "BLOCKED" ? "blocked" : ""}` },
      tag(access.access === "BLOCKED" ? "EXPECTED-BLOCKED" : (access.access || "AVAILABLE"), access.access === "BLOCKED" ? "warn" : "ok"),
      el("span", {
        textContent: `/api/workflow → data_access · ${access.reason || "已通过显式 data session 读取"}`,
      }),
    ));
  } catch (error) {
    box.append(el("div", { className: "alert error", textContent: `数据投影加载失败：${error.message}` }));
  }
}

// ============================================================
// Panel: Universe
// ============================================================

RENDERERS.universe = async function () {
  const root = $("#panel-universe");
  root.innerHTML = `
    <h1 class="page-title">股票池</h1>
    <p class="page-sub">上传并注册本机股票池；每次生成、回测或优化时显式选择，不存在隐式全局切换</p>
    <div class="card mb-3">
      <div class="card-title">上传自定义股票池</div>
      <div class="field-row">
        <div class="field">
          <label>逻辑池名称 <span class="required">*</span></label>
          <input id="universe-upload-name" placeholder="例如 my_a_share_pool" />
          <div class="dim mt-1">小写字母开头，只能使用小写字母、数字和下划线；上传不会覆盖同名池。</div>
        </div>
        <div class="field">
          <label>说明</label>
          <input id="universe-upload-description" maxlength="160" placeholder="例如：我人工筛选的 2026 成长股池" />
        </div>
      </div>
      <div class="field">
        <label>CSV 文件 <span class="required">*</span></label>
        <input id="universe-upload-file" type="file" accept=".csv,text/csv" />
        <div class="dim mt-1">必须包含唯一的 <span class="mono">ts_code</span> 列值，例如 <span class="mono">600000.SH</span>；仅接受 A 股代码。</div>
      </div>
      <button class="btn btn-primary mt-2" id="universe-upload-btn" data-mutation>校验并注册</button>
      <div id="universe-upload-result" class="mt-2"></div>
    </div>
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
  $("#universe-upload-btn").onclick = () => uploadUniversePool();
  try {
    const data = await api.get("/api/universe");
    renderUniversePools(data.pools || []);
    renderUniverseDefault(data);
    renderUniverseFiles(data.available_files || []);
  } catch (e) {
    root.innerHTML = `<div class="alert error">加载失败: ${e.message}</div>`;
  }
};

async function uploadUniversePool() {
  const resultBox = $("#universe-upload-result");
  const poolName = $("#universe-upload-name").value.trim();
  const description = $("#universe-upload-description").value.trim();
  const file = $("#universe-upload-file").files?.[0];
  if (!poolName || !file) {
    resultBox.innerHTML = `<div class="alert error">请填写逻辑池名称并选择 CSV 文件。</div>`;
    return;
  }
  const body = new FormData();
  body.append("pool_name", poolName);
  body.append("description", description);
  body.append("file", file, file.name);
  resultBox.innerHTML = `<div class="alert info">正在校验并注册…</div>`;
  try {
    const result = await api.upload("/api/universe/upload", body);
    POOL_OPTIONS_DYNAMIC = null;
    await RENDERERS.universe();
    const freshBox = $("#universe-upload-result");
    if (freshBox) freshBox.innerHTML = `<div class="alert ok">${esc(result.message)}（${esc(result.n_stocks)} 只）</div>`;
  } catch (error) {
    resultBox.innerHTML = `<div class="alert error">注册失败：${esc(error.message)}</div>`;
  }
}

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
  { value: "__none__", label: "请选择股票池或指数成分", default: true },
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

function demoScenarioFields(prefix) {
  return `
    <div class="field">
      <label>不可变 DEV 数据快照 <span class="required">*</span></label>
      <select id="${prefix}-snapshot" required>
        <option value="" selected>请选择数据快照</option>
      </select>
      <div class="dim mt-1" id="${prefix}-snapshot-hint">日期必须由本次回测场景选择，不会使用固定日期。</div>
    </div>
    <div class="field-row">
      <div class="field">
        <label>开始日期 <span class="required">*</span></label>
        <input id="${prefix}-start" type="date" required />
      </div>
      <div class="field">
        <label>结束日期 <span class="required">*</span></label>
        <input id="${prefix}-end" type="date" required />
      </div>
    </div>
    <div class="field-row">
      <div class="field">
        <label>初始资金（元） <span class="required">*</span></label>
        <input id="${prefix}-cash" type="number" min="0.01" step="0.01" placeholder="例如 1000000" required />
      </div>
      <div class="field">
        <label>历史 ST 状态缺失</label>
        <select id="${prefix}-st">
          <option value="block" selected>禁止交易（保守默认）</option>
          <option value="raise">直接报错</option>
          <option value="assume_non_st">假设非 ST（仅 DEMO 近似）</option>
        </select>
      </div>
    </div>
    <div class="field-row">
      <div class="field">
        <label>信号价格</label>
        <select id="${prefix}-signal">
          <option value="adjusted" selected>复权信号（推荐）</option>
          <option value="raw">未复权信号</option>
        </select>
      </div>
      <div class="field">
        <label>公司行动</label>
        <select id="${prefix}-corp">
          <option value="strict" selected>严格阻断（默认）</option>
          <option value="factor_receivable">因子应收（仅 DEMO 近似）</option>
          <option value="factor_cash">因子现金（仅 DEMO 近似）</option>
          <option value="none">忽略（仅排错）</option>
        </select>
      </div>
    </div>
    <details class="mb-2">
      <summary class="muted" style="cursor: pointer;">执行成本与成交约束（Core Execution v1）</summary>
      <div class="mt-2">
        <div class="field-row">
          <div class="field"><label>佣金率</label><input id="${prefix}-commission" type="number" step="0.00001" min="0" value="0.00015" /></div>
          <div class="field"><label>单笔最低佣金</label><input id="${prefix}-commission-min" type="number" step="0.01" min="0" value="5" /></div>
        </div>
        <div class="field-row">
          <div class="field">
            <label>印花税</label>
            <select id="${prefix}-stamp-mode"><option value="historical" selected>历史分段</option><option value="fixed">固定费率</option></select>
          </div>
          <div class="field"><label>固定印花税率</label><input id="${prefix}-stamp-rate" type="number" step="0.00001" min="0" value="0.001" /></div>
        </div>
        <div class="field-row">
          <div class="field">
            <label>过户费</label>
            <select id="${prefix}-transfer-mode"><option value="historical" selected>历史分段</option><option value="fixed">固定费率</option></select>
          </div>
          <div class="field"><label>固定过户费率</label><input id="${prefix}-transfer-rate" type="number" step="0.000001" min="0" value="0.00001" /></div>
        </div>
        <div class="field-row">
          <div class="field"><label>滑点率</label><input id="${prefix}-slippage" type="number" step="0.0001" min="0" max="0.9999" value="0.001" /></div>
          <div class="field"><label>冲击成本率</label><input id="${prefix}-impact" type="number" step="0.0001" min="0" value="0" /></div>
        </div>
        <div class="field-row">
          <div class="field"><label>成交量参与率上限</label><input id="${prefix}-volume-part" type="number" step="0.01" min="0" max="1" value="0.10" /></div>
          <div class="field">
            <label>成交量参考</label>
            <select id="${prefix}-volume-ref"><option value="previous_day" selected>前一交易日</option><option value="open_auction">开盘竞价量</option><option value="none">不限量</option></select>
          </div>
        </div>
        <div class="field"><label>最大停牌估值交易日</label><input id="${prefix}-stale" type="number" min="1" step="1" value="20" /></div>
      </div>
    </details>
  `;
}

function numericField(id, label, { positive = false } = {}) {
  const value = Number($(id)?.value);
  if (!Number.isFinite(value) || (positive ? value <= 0 : value < 0)) {
    throw new Error(`${label}必须是${positive ? "正" : "非负"}数`);
  }
  return value;
}

function demoScenarioPayload(prefix) {
  const data_snapshot = $(`#${prefix}-snapshot`)?.value || "";
  const start = $(`#${prefix}-start`)?.value || "";
  const end = $(`#${prefix}-end`)?.value || "";
  if (!data_snapshot) throw new Error("请选择不可变 DEV 数据快照");
  if (!start || !end) throw new Error("请选择本次回测的开始和结束日期");
  if (start > end) throw new Error("开始日期不能晚于结束日期");
  return {
    run_mode: "demo",
    data_snapshot,
    start,
    end,
    cash: numericField(`#${prefix}-cash`, "初始资金", { positive: true }),
    signal_price: $(`#${prefix}-signal`).value,
    corporate_actions: $(`#${prefix}-corp`).value,
    unknown_st_policy: $(`#${prefix}-st`).value,
    max_stale_mark_sessions: Math.trunc(numericField(`#${prefix}-stale`, "最大停牌估值交易日", { positive: true })),
    costs: {
      commission_rate: numericField(`#${prefix}-commission`, "佣金率"),
      commission_min: numericField(`#${prefix}-commission-min`, "最低佣金"),
      stamp_tax_mode: $(`#${prefix}-stamp-mode`).value,
      stamp_tax_rate: numericField(`#${prefix}-stamp-rate`, "印花税率"),
      transfer_fee_mode: $(`#${prefix}-transfer-mode`).value,
      transfer_fee_rate: numericField(`#${prefix}-transfer-rate`, "过户费率"),
      slippage_rate: numericField(`#${prefix}-slippage`, "滑点率"),
      impact_rate: numericField(`#${prefix}-impact`, "冲击成本率"),
      volume_participation: numericField(`#${prefix}-volume-part`, "成交量参与率"),
      volume_reference: $(`#${prefix}-volume-ref`).value,
    },
  };
}

function addCalendarDays(isoDate, days) {
  const date = new Date(`${isoDate}T00:00:00Z`);
  if (Number.isNaN(date.getTime())) return "";
  date.setUTCDate(date.getUTCDate() + days);
  return date.toISOString().slice(0, 10);
}

async function populateSnapshotSelect(prefix) {
  const select = $(`#${prefix}-snapshot`);
  const hint = $(`#${prefix}-snapshot-hint`);
  if (!select || !hint) return;
  const workflow = await ensureWorkflow();
  const items = workflow?.sources?.snapshots?.items || [];
  select.innerHTML = "";
  select.append(el("option", { value: "", textContent: "请选择数据快照" }));
  for (const item of items) {
    const id = item.snapshot_id || item.directory_id;
    if (!id) continue;
    const coverage = item.coverage;
    const range = coverage?.start && coverage?.end ? ` · ${coverage.start} ~ ${coverage.end}` : "";
    const compatible = Boolean(item.runtime_compatible);
    const status = compatible
      ? (item.projection_status === "BLOCKED_OVERSIZED" ? "账本匹配 · 提交时完整验证" : "账本匹配")
      : "与当前账本不匹配（不可运行）";
    select.append(el("option", {
      value: id,
      textContent: `${id}${range} · ${status}`,
      disabled: !compatible,
    }));
  }
  select.onchange = () => {
    const item = items.find(entry => (entry.snapshot_id || entry.directory_id) === select.value);
    const startInput = $(`#${prefix}-start`);
    const endInput = $(`#${prefix}-end`);
    if (!item) {
      hint.textContent = "日期必须由本次回测场景选择，不会使用固定日期。";
      return;
    }
    const coverage = item.coverage;
    if (coverage?.start && coverage?.end) {
      const warmupStart = addCalendarDays(coverage.start, 365);
      startInput.min = warmupStart;
      startInput.max = coverage.end;
      endInput.min = warmupStart;
      endInput.max = coverage.end;
      hint.textContent = `快照覆盖 ${coverage.start} ~ ${coverage.end}；系统保留 365 天预热，回测开始最早 ${warmupStart}。`;
    } else {
      startInput.removeAttribute("min");
      startInput.removeAttribute("max");
      endInput.removeAttribute("min");
      endInput.removeAttribute("max");
      hint.textContent = item.runtime_compatible
        ? "该快照与当前审计账本匹配；manifest 较大，提交后后端仍会逐项完整校验。"
        : "该快照不属于当前后端绑定的审计账本，不能运行。";
    }
  };
}

async function populateBackendSelect() {
  const select = $("#gen-backend");
  const hint = $("#gen-backend-hint");
  if (!select) return;
  const definitions = [
    ["mock", "Mock（本地测试）", null],
    ["minimax", "MiniMax M3", "MINIMAX_API_KEY"],
    ["openai", "OpenAI", "OPENAI_API_KEY"],
    ["anthropic", "Anthropic", "ANTHROPIC_API_KEY"],
    ["deepseek", "DeepSeek", "DEEPSEEK_API_KEY"],
    ["qwen", "Qwen", "QWEN_API_KEY"],
  ];
  let env = {}, preferred = "";
  try {
    const settings = await api.get("/api/settings");
    env = settings?.env || {};
    preferred = settings?.settings?.preferred_llm_backend || "";
  } catch (error) { env = {}; }
  select.innerHTML = "";
  select.append(el("option", { value: "", textContent: "请选择模型" }));
  for (const [value, label, key] of definitions) {
    const configured = key === null || Boolean(env[key]);
    select.append(el("option", {
      value,
      textContent: `${label} · ${configured ? "可用" : "未检测到 Key"}`,
      disabled: !configured,
    }));
  }
  const preferredOption = Array.from(select.options).find(option => option.value === preferred && !option.disabled);
  if (preferredOption) select.value = preferred;
  if (hint) hint.textContent = "Key 只在服务端读取；页面只显示是否已配置，不会返回密钥。";
}

function renderDemoResultLinks(container, result, { generated = false, terminal = null } = {}) {
  if (!container) return;
  container.innerHTML = "";
  if (terminal && terminal.status !== "done") {
    container.append(
      el("div", { className: "alert error mb-2", role: "alert" },
        el("strong", {}, "任务失败，未生成回测报告"),
        el("div", { className: "mt-1", textContent: terminal.error || "请查看下方任务日志" }),
      ),
    );
    return;
  }
  if (generated && result?.validation_ok === false) {
    container.append(
      el("div", { className: "alert error mb-2", role: "alert" },
        el("strong", {}, "策略校验失败，未进入回测"),
        el("div", { className: "mt-1", textContent: result.validation_error || "模型返回格式不合格" }),
      ),
    );
    return;
  }
  const backtest = generated ? result?.backtest : result;
  if (generated && result?.strategy_artifact) {
    container.append(
      el("div", { className: "alert success mb-2" },
        el("strong", {}, `${result.display_name || "策略"} · 已验证并保存`),
        el("div", { className: "mt-1", textContent: `LLM 尝试 ${result.generation_attempts || 1} 次` }),
        el("div", { className: "mono mt-1", textContent: `artifact ${result.strategy_artifact.artifact_hash}` }),
      ),
    );
  }
  if (backtest?.report_url) {
    container.append(
      el("a", {
        className: "btn btn-primary",
        href: `${backtest.report_url}/report.html`,
        target: "_blank",
        rel: "noopener",
      }, el("i", { className: "ph ph-chart-line-up" }), "打开本次回测完整报告"),
    );
  } else if (generated && result?.strategy_artifact && result?.auto_backtest_requested === false) {
    container.append(
      el("div", { className: "alert warn mt-2" }, "已按你的选择跳过自动回测，因此没有报告。"),
    );
  }
}

const GENERATE_FORM_HELP = {
  func: "推荐。LLM 生成 Python 因子函数，为每只股票计算排序分数；适合绝大多数选股策略。",
  expr: "最精简。LLM 只生成 Qlib Alpha 表达式；容易审计，但不适合复杂持仓状态逻辑。",
  class: "最灵活。LLM 生成完整策略类，可读取当前持仓和现金；验证面更大，仅在因子函数无法表达时使用。",
};

function updateGenerateFormHelp() {
  const form = $("#gen-form")?.value || "func";
  const hint = $("#gen-form-hint");
  if (hint) hint.textContent = GENERATE_FORM_HELP[form] || "";
}

function setFactoryStep(activeStep, outcome = "active") {
  $$(".factory-step").forEach((item) => {
    const step = Number(item.dataset.factoryStep);
    item.classList.toggle("complete", step < activeStep || (step === activeStep && outcome === "complete"));
    item.classList.toggle("active", step === activeStep && outcome !== "complete");
    item.classList.toggle("error", step === activeStep && outcome === "error");
  });
}

RENDERERS.generate = function () {
  const root = $("#panel-generate");
  root.innerHTML = `
    <h1 class="page-title">AI 工厂</h1>
    <p class="page-sub">策略决定选股、持有和调仓；页面只定义本次 DEMO 的数据、日期、资金和成交条件。</p>
    <div class="factory-layout">
      <aside class="factory-sidebar" aria-label="AI 工厂步骤">
        <div class="factory-sidebar-kicker">AI FACTORY</div>
        <button type="button" class="factory-step active" data-factory-step="1" data-factory-target="factory-definition">
          <span class="factory-step-index">01</span><span><strong>策略定义</strong><small>名称与自然语言规则</small></span>
        </button>
        <button type="button" class="factory-step" data-factory-step="2" data-factory-target="factory-contract">
          <span class="factory-step-index">02</span><span><strong>生成契约</strong><small>形态、模型与安全上限</small></span>
        </button>
        <button type="button" class="factory-step" data-factory-step="3" data-factory-target="factory-scenario">
          <span class="factory-step-index">03</span><span><strong>回测场景</strong><small>快照、日期、资金与成本</small></span>
        </button>
        <button type="button" class="factory-step" data-factory-step="4" data-factory-target="factory-results">
          <span class="factory-step-index">04</span><span><strong>结果与报告</strong><small>代码、指标、曲线与日志</small></span>
        </button>
        <div class="factory-sidebar-note">
          <i class="ph ph-lock-key"></i>
          <span>同一 DEV 快照不会被覆盖；策略显示名不替代内部哈希。</span>
        </div>
      </aside>

      <div class="factory-stages">
        <section class="card factory-stage" id="factory-definition">
          <div class="factory-stage-heading"><span>STEP 01</span><h2>定义你的策略</h2></div>
          <div class="field">
            <label>策略名称 <span class="required">*</span></label>
            <input id="gen-name" type="text" maxlength="80" placeholder="例：20日动量 · 五日调仓" autocomplete="off" />
            <div class="dim mt-1">名称可以重复，仅用于页面和报告展示；内部仍用不可变 artifact hash 区分。</div>
          </div>
          <div class="field">
            <label>策略需求（中文） <span class="required">*</span></label>
            <textarea id="gen-request" placeholder="例：每 5 个交易日调仓，计算过去 20 个交易日收益率，选择最高的 3 只股票等权持有；收盘后产生信号，下一交易日开盘成交。"></textarea>
          </div>
        </section>

        <section class="card factory-stage" id="factory-contract">
          <div class="factory-stage-heading"><span>STEP 02</span><h2>选择生成契约</h2></div>
          <div class="field-row">
            <div class="field">
              <label>形态</label>
              <select id="gen-form">
                <option value="func" selected>Python 因子函数（推荐）</option>
                <option value="expr">Alpha 表达式</option>
                <option value="class">完整策略类</option>
              </select>
              <div class="dim mt-1" id="gen-form-hint"></div>
            </div>
            <div class="field">
              <label>LLM Backend</label>
              <select id="gen-backend"><option value="" selected>检测配置…</option></select>
              <div class="dim mt-1" id="gen-backend-hint"></div>
            </div>
          </div>
          <div class="field-row">
            <div class="field">
              <label>策略允许的最大选股数</label>
              <input id="gen-topn" type="number" value="5" min="1" max="20" />
              <div class="dim mt-1">这是安全上限；实际持股数由生成策略的 contract 声明。</div>
            </div>
            <div class="field">
              <label>生成后自动回测</label>
              <select id="gen-backtest">
                <option value="true" selected>是，生成报告</option>
                <option value="false">否，只保存策略</option>
              </select>
            </div>
          </div>
        </section>

        <section class="card factory-stage" id="factory-scenario">
          <div class="factory-stage-heading"><span>STEP 03</span><h2>绑定回测场景</h2></div>
          <div class="field">
            <label>股票池 / 历史指数成分 <span class="required">*</span></label>
            <select id="gen-pool"><option value="__none__" selected>请选择</option></select>
            <div class="dim mt-1" id="gen-pool-hint"></div>
          </div>
          ${demoScenarioFields("gen")}
          <button class="btn btn-primary factory-run-button" id="gen-btn"><i class="ph ph-play"></i>生成并运行</button>
        </section>

        <section class="factory-stage factory-results" id="factory-results">
          <div class="factory-stage-heading"><span>STEP 04</span><h2>查看结果与报告</h2></div>
          <div id="gen-result-links" class="mb-3"></div>
          <div class="card mb-3">
            <div class="card-title">LLM 策略代码</div>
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
        </section>
      </div>
    </div>
  `;
  $("#gen-btn").onclick = () => startGenerate();
  $("#gen-form").onchange = updateGenerateFormHelp;
  updateGenerateFormHelp();
  $$(".factory-step").forEach((item) => {
    item.onclick = () => {
      const step = Number(item.dataset.factoryStep);
      setFactoryStep(step);
      $(`#${item.dataset.factoryTarget}`)?.scrollIntoView({ behavior: "smooth", block: "start" });
    };
  });
  populatePoolSelect("#gen-pool", "gen-pool-hint", { allowIndex: true, allowCustom: false });
  populateSnapshotSelect("gen");
  populateBackendSelect();
  restoreActiveJobsForPanel("generate");
};

async function startGenerate() {
  let payload;
  try {
    const display_name = $("#gen-name").value.trim();
    const user_request = $("#gen-request").value.trim();
    const backend = $("#gen-backend").value;
    if (!display_name) throw new Error("请先填写策略名称");
    if (!user_request) throw new Error("请先写明策略规则");
    if (!backend) throw new Error("请选择 LLM Backend");
    payload = {
      ...demoScenarioPayload("gen"),
      ..._poolPayload("#gen-pool", { requireChoice: true, demoContract: true }),
      display_name,
      user_request,
      form: $("#gen-form").value,
      backend,
      top_n: parseInt($("#gen-topn").value, 10) || 5,
      auto_backtest: $("#gen-backtest").value === "true",
    };
  } catch (error) {
    alert(error.message);
    return;
  }
  const logEl = $("#gen-log");
  const metricsEl = $("#gen-metrics");
  // 重置流式输出
  const streamBox = $("#gen-stream");
  streamBox.innerHTML = ""; window._streamBox = streamBox;
  $("#gen-result-links").innerHTML = `<div class="alert info">正在生成、校验并按所选场景回测…</div>`;
  metricsEl.innerHTML = `<p class="muted">等待回测结果…</p>`;
  setFactoryStep(4);
  $("#factory-results")?.scrollIntoView({ behavior: "smooth", block: "start" });

  await runJob({
    title: "开始 AI 策略生成",
    panel: "generate",
    start: () => api.post("/api/generate", payload),
    logEl,
    progressBarEl: null, progressEl: null, metricEl: metricsEl,
    onArtifact: (p) => {
      if (p.kind === "generated_code" && p.inline_code) {
        streamBox.textContent = p.inline_code;
        streamBox.append(el("span", { className: "stream-cursor", ariaHidden: "true" }));
      }
    },
    onDone: (p, terminal) => {
      if (p?.code) {
        streamBox.textContent = p.code;
      }
      if (terminal?.status !== "done") {
        metricsEl.innerHTML = `<p class="muted">任务失败，未生成回测指标。</p>`;
      } else if (p?.auto_backtest_requested === false) {
        metricsEl.innerHTML = `<p class="muted">已按你的选择跳过自动回测。</p>`;
      }
      renderDemoResultLinks($("#gen-result-links"), p, { generated: true, terminal });
      setFactoryStep(4, terminal?.status === "done" ? "complete" : "error");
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
    <p class="page-sub">回测场景设定数据和成交环境；持股数与调仓频率属于策略参数。</p>
    <div class="card mb-3">
      <div class="field-row">
        <div class="field">
          <label>策略</label>
          <select id="bt-strategy">
            <option value="double_ma" selected>双均线 baseline</option>
          </select>
        </div>
        <div class="field">
          <label>股票池 / 历史指数成分 <span class="required">*</span></label>
          <select id="bt-pool">
            <option value="__none__" selected>请选择</option>
          </select>
          <div class="dim mt-1" id="bt-pool-hint"></div>
        </div>
      </div>
      ${demoScenarioFields("bt")}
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
              <input id="bt-tn" type="number" value="5" min="1" />
            </div>
            <div class="field">
              <label>weight_per_stock</label>
              <input id="bt-w" type="number" step="0.01" min="0.01" max="1" placeholder="留空 = 策略等权" />
            </div>
          </div>
        </div>
      </details>
      <button class="btn btn-primary" id="bt-btn">跑回测</button>
    </div>

    <div class="card mb-3">
      <div class="flex-between mb-2">
        <div class="card-title">回测结果</div>
        <a class="btn" href="#reports"><i class="ph ph-chart-line-up"></i>查看历史结果与收益曲线</a>
      </div>
      <div class="grid grid-3" id="bt-metrics"><p class="muted">尚无数据</p></div>
      <div class="mt-2" id="bt-result-links"></div>
    </div>

    <div class="card">
      <div class="card-title">任务日志</div>
      <div class="log" id="bt-log"></div>
    </div>
  `;
  $("#bt-btn").onclick = () => startBacktest();
  populatePoolSelect("#bt-pool", "bt-pool-hint", { allowIndex: true, allowCustom: false });
  populateSnapshotSelect("bt");
  restoreActiveJobsForPanel("backtest");
};

// 把逻辑池填充到指定 <select>；DEMO 页面可显式选历史指数成分。
async function populatePoolSelect(selectId, hintId, { allowIndex = false, allowCustom = true } = {}) {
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
  if (allowIndex) {
    sel.append(el("option", { value: "index:000300.SH", textContent: "沪深 300 历史成分（000300.SH）" }));
  }
  if (allowCustom) {
    sel.append(el("option", { value: "__custom__", textContent: "自定义 CSV（下方填路径）" }));
  }
  sel.onchange = () => updatePoolHint(selectId, hintId);
  updatePoolHint(selectId, hintId);
}

function updatePoolHint(selectId, hintId) {
  const sel = $(selectId);
  const hint = $(hintId);
  if (!sel || !hint) return;
  const v = sel.value;
  if (v === "__none__") {
    hint.textContent = "必选。这是回测场景的可投资范围，不会替策略决定持有天数或调仓频率。";
  } else if (v === "__custom__") {
    hint.textContent = "在下方输入自定义 CSV 路径";
  } else if (v.startsWith("named:")) {
    hint.textContent = `使用命名池: ${v.slice(6)}`;
  } else if (v.startsWith("index:")) {
    hint.textContent = `使用 ${v.slice(6)} 的历史时点成分，不用今日成分回填过去。`;
  } else {
    hint.textContent = "";
  }
}

async function startBacktest() {
  const strategy = $("#bt-strategy").value;
  let payload;
  try {
    const weightText = $("#bt-w").value.trim();
    payload = {
      ...demoScenarioPayload("bt"),
      ..._poolPayload("#bt-pool", { requireChoice: true, demoContract: true }),
      strategy,
      params: {
        short_window: parseInt($("#bt-sw").value, 10),
        long_window: parseInt($("#bt-lw").value, 10),
        top_n: parseInt($("#bt-tn").value, 10),
        weight_per_stock: weightText ? Number(weightText) : null,
      },
    };
  } catch (error) {
    alert(error.message);
    return;
  }
  const { start, end } = payload;
  const logEl = $("#bt-log");
  const metricsEl = $("#bt-metrics");

  await runJob({
    title: `回测 ${strategy} (${start} ~ ${end})`,
    panel: "backtest",
    start: () => api.post("/api/backtest", payload),
    logEl, progressBarEl: null, progressEl: null, metricEl: metricsEl,
    onArtifact: () => { /* 由 runJob 的包装函数统一写日志（带 buffer） */ },
    onDone: (p) => {
      const m = p?.metrics;
      if (m) {
        renderMetricsInto(metricsEl, m);
        const src = esc(p?.pool_source || "");
        const n = esc(p?.n_stocks || "");
        const banner = `<div class="card" style="grid-column: 1 / -1; margin-bottom: 12px;">
          <div class="dim">股票池: ${n} 只 · 来源: ${src}</div>
          <a class="btn btn-primary" href="${esc(p?.report_url || "")}/report.html" target="_blank"><i class="ph ph-chart-line-up"></i>在新页打开完整报告</a>
        </div>`;
        metricsEl.insertAdjacentHTML("afterbegin", banner);
      }
      renderDemoResultLinks($("#bt-result-links"), p);
    },
  });
}

// ============================================================
// Panel: Optimize
// ============================================================

function _poolPayload(selectId, { requireChoice = false, demoContract = false } = {}) {
  const v = $(selectId).value;
  if (v === "__none__") {
    if (requireChoice) throw new Error("请显式选择股票池或历史指数成分");
    return demoContract
      ? { pool_name: null, index_universe: null }
      : { pool_name: null, pool_csv: null };
  }
  if (v.startsWith("named:")) {
    return demoContract
      ? { pool_name: v.slice(6), index_universe: null }
      : { pool_name: v.slice(6), pool_csv: null };
  }
  if (v.startsWith("index:")) return { pool_name: null, index_universe: v.slice(6) };
  return { pool_name: null, pool_csv: "" };
}

let OPTIMIZATION_ARTIFACTS = [];

function parseExplicitArray(selector, label) {
  const raw = $(selector)?.value.trim() || "";
  if (!raw) throw new Error(`${label}不能留空；没有就显式填 []`);
  let value;
  try { value = JSON.parse(raw); } catch (error) {
    throw new Error(`${label}不是合法 JSON：${error.message}`);
  }
  if (!Array.isArray(value)) throw new Error(`${label}顶层必须是 JSON 数组`);
  return value;
}

function requiredInteger(selector, label) {
  const raw = $(selector)?.value.trim() || "";
  const value = Number(raw);
  if (!raw || !Number.isInteger(value) || value <= 0) {
    throw new Error(`${label}必须是正整数`);
  }
  return value;
}

function renderOptimizationArtifactList() {
  const box = $("#opt-artifact-list");
  if (!box) return;
  if (!OPTIMIZATION_ARTIFACTS.length) {
    box.innerHTML = `<div class="alert warn">还没有可用的已验证 artifact。请先去 <a href="#generate">AI 工厂</a> 生成策略。</div>`;
    return;
  }
  box.innerHTML = OPTIMIZATION_ARTIFACTS.map((item) => {
    const contract = item.contract || {};
    const parameterized = Object.keys(item.parameter_constraints || {}).length > 0;
    const params = parameterized
      ? `<div class="field mt-2">
          <label>这个 class artifact 的参数候选 JSON <span class="required">*</span></label>
          <textarea class="opt-artifact-params" data-artifact="${item.artifact_hash}" placeholder='[{"lookback": 10}, {"lookback": 20}]'></textarea>
          <div class="dim mt-1">允许边界：<span class="mono">${esc(JSON.stringify(item.parameter_constraints))}</span></div>
        </div>`
      : `<div class="dim mt-1">固定代码候选；这个 ${esc(item.form)} artifact 不接受额外参数组。</div>`;
    return `<div class="card mb-2">
      <label style="display:flex;gap:12px;align-items:flex-start;cursor:pointer;">
        <input class="opt-artifact-check" type="checkbox" value="${item.artifact_hash}" style="margin-top:4px;" />
        <span style="min-width:0;flex:1;">
          <span class="flex-between">
            <strong>${esc(item.display_name)}</strong>
            <span>${tag(`${item.form} · ${item.model}`, "mut").outerHTML}</span>
          </span>
          <span class="mono dim" style="display:block;overflow-wrap:anywhere;">${item.artifact_hash}</span>
          <span class="dim" style="display:block;margin-top:6px;">
            回看 ${contract.max_signal_lookback_sessions ?? "—"} 交易日 ·
            每 ${contract.rebalance_every_sessions ?? "—"} 交易日调仓 ·
            选 ${contract.selection_count ?? "—"} 只
          </span>
        </span>
      </label>${params}
    </div>`;
  }).join("");
  $$(".opt-artifact-check").forEach((checkbox) => {
    checkbox.addEventListener("change", updateOptimizationCandidateCount);
  });
  $$(".opt-artifact-params").forEach((textarea) => {
    textarea.addEventListener("input", updateOptimizationCandidateCount);
  });
  updateOptimizationCandidateCount();
}

function updateOptimizationCandidateCount() {
  let count = 0;
  for (const checkbox of $$(".opt-artifact-check:checked")) {
    const item = OPTIMIZATION_ARTIFACTS.find((entry) => entry.artifact_hash === checkbox.value);
    if (!item) continue;
    const parameterized = Object.keys(item.parameter_constraints || {}).length > 0;
    if (!parameterized) {
      count += 1;
      continue;
    }
    const textarea = $(`.opt-artifact-params[data-artifact="${checkbox.value}"]`);
    try {
      const values = JSON.parse(textarea?.value || "");
      count += Array.isArray(values) ? values.length : 0;
    } catch (error) { /* Count remains zero until valid JSON is supplied. */ }
  }
  const hint = $("#opt-candidate-count");
  if (hint) {
    hint.textContent = `当前预声明 ${count} 个候选；至少需要 2 个才能比较。`;
    hint.className = `mt-1 ${count >= 2 ? "pos" : "warn"}`;
  }
}

async function loadOptimizationArtifacts() {
  const box = $("#opt-artifact-list");
  if (box) box.innerHTML = `<p class="muted">正在核验本机 StrategyArtifact…</p>`;
  try {
    const data = await api.get("/api/optimize/artifacts");
    OPTIMIZATION_ARTIFACTS = data.artifacts || [];
    renderOptimizationArtifactList();
  } catch (error) {
    if (box) box.innerHTML = `<div class="alert error">候选加载失败：${esc(error.message)}</div>`;
  }
}

function selectedOptimizationArtifacts() {
  const selections = [];
  for (const checkbox of $$(".opt-artifact-check:checked")) {
    const item = OPTIMIZATION_ARTIFACTS.find((entry) => entry.artifact_hash === checkbox.value);
    if (!item) throw new Error(`候选 artifact 已不在当前库中：${checkbox.value}`);
    const selection = { artifact_hash: item.artifact_hash };
    if (Object.keys(item.parameter_constraints || {}).length) {
      selection.parameter_sets = parseExplicitArray(
        `.opt-artifact-params[data-artifact="${item.artifact_hash}"]`,
        `${item.display_name} 的参数候选`,
      );
      if (!selection.parameter_sets.length) throw new Error(`${item.display_name} 至少需要一组参数`);
    }
    selections.push(selection);
  }
  if (!selections.length) throw new Error("请勾选要比较的 artifact");
  return selections;
}

function renderM6Result(result, terminal = { status: "done", error: "" }) {
  const box = $("#opt-results");
  if (!box) return;
  if (terminal.status !== "done") {
    const detail = terminal.error || "任务未完成；请查看下方任务日志。";
    box.innerHTML = `
      <div class="alert error" role="alert">
        <strong>M6 未产生优化结果</strong>
        <p class="mt-1">${esc(detail)}</p>
      </div>`;
    return;
  }
  const catalog = result?.candidate_catalog || {};
  const recommended = result?.recommended_candidate_id;
  const recommendedInfo = recommended ? catalog[recommended] : null;
  const rows = (result?.outcomes || []).map((outcome) => {
    const info = catalog[outcome.candidate_id] || {};
    const params = Object.keys(info.parameters || {}).length ? JSON.stringify(info.parameters) : "固定代码";
    const statusClass = outcome.status === "success" ? "pos" : "neg";
    return `<tr>
      <td><strong>${esc(info.display_name || outcome.candidate_id.slice(0, 12))}</strong><br><span class="mono dim">${esc(outcome.candidate_id.slice(0, 12))}</span></td>
      <td class="mono">${esc(params)}</td>
      <td class="${statusClass}">${esc(outcome.status)}</td>
      <td>${outcome.objective_value == null ? "—" : fmtNum(outcome.objective_value)}</td>
      <td class="dim">${esc((outcome.failed_constraints || []).join(", ") || outcome.reason_code || "—")}</td>
    </tr>`;
  }).join("");
  const recommendation = recommendedInfo
    ? `${recommendedInfo.display_name} · ${recommended.slice(0, 12)}`
    : "没有候选通过你设置的硬约束";
  box.innerHTML = `
    <div class="boundary-banner mb-2" role="status">
      <i class="ph ph-flask"></i><div><strong>EXPERIMENTAL 运行内推荐</strong>
      <p>不会访问 Locked OOS，不会自动冻结或晋级。</p></div>
    </div>
    <div class="card mb-2"><div class="card-title">本次结果</div>
      <div><strong>${esc(recommendation)}</strong></div>
      <div class="dim mt-1">status=${esc(result.status)} · stopped=${esc(result.stopped_reason)} · family=${esc((result.family_id || "").slice(0, 12))}</div>
      <div class="flex flex-gap mt-2">
        ${result.report_url ? `<a class="btn btn-primary" target="_blank" rel="noopener" href="${esc(result.report_url)}"><i class="ph ph-chart-line-up"></i>打开收益曲线与完整对比报告</a>` : ""}
        ${result.report_dir ? `<a class="btn" target="_blank" rel="noopener" href="/reports/${esc(result.report_dir)}/optimization_result.json">打开不可变结果 JSON</a>` : ""}
        ${recommended && result.run_id ? `<button class="btn" id="m6-to-m7-btn"><i class="ph ph-shield-check"></i>送入 M7 反过拟合验证</button>` : ""}
      </div>
    </div>
    <div style="overflow:auto;"><table class="tbl"><thead><tr>
      <th>候选</th><th>参数</th><th>状态</th><th>目标值</th><th>未通过原因</th>
    </tr></thead><tbody>${rows}</tbody></table></div>`;
  const handoffButton = $("#m6-to-m7-btn", box);
  if (handoffButton) handoffButton.onclick = () => handoffM6ToM7(result.run_id);
}

RENDERERS.optimize = function () {
  const root = $("#panel-optimize");
  root.innerHTML = `
    <h1 class="page-title">M6 有界优化</h1>
    <p class="page-sub">先冻结候选，再用同一 DEV snapshot、股票池、成本和资金比较训练/验证集。</p>
    <div class="alert warn mb-3">
      <strong>这里不是“边看分数边让 AI 改代码”。</strong>
      那会污染验证集。func/expr 内的回看期、选股数和调仓频率是策略契约；
      要比较它们，请先在 AI 工厂生成另一个已验证候选。
    </div>
    <div class="card mb-3">
      <div class="flex-between mb-2"><div><div class="card-title">1. 选择预声明候选</div>
        <div class="dim">可选多个固定 artifact，或为带参数的 class artifact 显式填写参数组。</div></div>
        <a class="btn" href="#generate"><i class="ph ph-sparkle"></i>去 AI 工厂增加候选</a>
      </div>
      <div id="opt-artifact-list"><p class="muted">加载中…</p></div>
      <div id="opt-candidate-count" class="warn mt-1">当前预声明 0 个候选。</div>
    </div>
    <div class="grid grid-2 mb-3">
      <div class="card">
        <div class="card-title">2. 统一回测场景</div>
        <div class="field">
          <label>股票池 / 历史指数成分 <span class="required">*</span></label>
          <select id="opt-pool"><option value="__none__" selected>请选择</option></select>
          <div class="dim mt-1" id="opt-pool-hint"></div>
        </div>
        ${demoScenarioFields("opt")}
      </div>
      <div class="card">
        <div class="card-title">3. 训练/验证与选择契约</div>
        <div class="field-row">
          <div class="field"><label>训练集最后日 <span class="required">*</span></label><input id="opt-train-end-v2" type="date" required /></div>
          <div class="field"><label>验证集开始日 <span class="required">*</span></label><input id="opt-validation-start" type="date" required /></div>
        </div>
        <div class="field">
          <label>基准指数 <span class="required">*</span></label>
          <input id="opt-benchmark" placeholder="例如 000300.SH" required />
          <div class="dim mt-1">基准只用于计算 IR / beta / alpha 和比较，不会替策略决定持仓。</div>
        </div>
        <div class="field-row">
          <div class="field"><label>验证集目标 <span class="required">*</span></label>
            <select id="opt-objective-v2"><option value="">请选择</option><option value="sharpe">夏普</option><option value="calmar">卡玛</option><option value="annual_return">年化收益</option><option value="max_drawdown">最大回撤</option><option value="information_ratio">信息比率</option><option value="turnover">换手率</option></select>
          </div>
          <div class="field"><label>方向 <span class="required">*</span></label>
            <select id="opt-direction"><option value="">请选择</option><option value="maximize">越大越好</option><option value="minimize">越小越好</option></select>
          </div>
        </div>
        <div class="field"><label>硬约束 JSON <span class="required">*</span></label>
          <textarea id="opt-constraints" placeholder='例如 [{"metric":"max_drawdown","operator":">=","threshold":-0.20}]；明确不设就填 []'></textarea>
        </div>
        <div class="field"><label>参数关系 JSON <span class="required">*</span></label>
          <textarea id="opt-relations" placeholder='class 参数例如 [{"left":"short_window","operator":"<","right":"long_window"}]；没有就填 []'></textarea>
        </div>
      </div>
    </div>
    <div class="card mb-3">
      <div class="card-title">4. 显式计算预算</div>
      <div class="dim mb-2">平台不会替你猜候选数、失败容忍或停止时间。</div>
      <div class="field-row">
        <div class="field"><label>随机种子 <span class="required">*</span></label><input id="opt-seed" type="number" step="1" placeholder="请显式填写" /></div>
        <div class="field"><label>最多评估候选 <span class="required">*</span></label><input id="opt-max-candidates" type="number" min="1" max="100" step="1" placeholder="不得超过家族上限" /></div>
      </div>
      <div class="field-row">
        <div class="field"><label>最大失败数 <span class="required">*</span></label><input id="opt-max-failures" type="number" min="1" max="100" step="1" /></div>
        <div class="field"><label>最大家族大小 <span class="required">*</span></label><input id="opt-max-family" type="number" min="1" max="100" step="1" /></div>
      </div>
      <div class="field-row">
        <div class="field"><label>最长运行秒数 <span class="required">*</span></label><input id="opt-wallclock" type="number" min="0.01" max="86400" step="0.01" /></div>
        <div class="field"><label>无改善提前停止（可空）</label><input id="opt-patience" type="number" min="1" max="100" step="1" /></div>
      </div>
      <button class="btn btn-primary" id="opt-run-btn" data-mutation><i class="ph ph-play"></i>封存家族并开始 M6</button>
      <div class="progress mt-2"><div class="progress-bar" id="opt-m6-bar"></div></div>
    </div>
    <div class="card mb-3"><div class="card-title">优化结果</div><div id="opt-results"><p class="muted">运行后在此显示所有候选的验证集结果。</p></div></div>
    <div class="card"><div class="card-title">任务日志</div><div class="log" id="opt-m6-log"></div></div>`;
  $("#opt-run-btn").onclick = () => startArtifactOptimization();
  populatePoolSelect("#opt-pool", "opt-pool-hint", { allowIndex: true, allowCustom: false });
  populateSnapshotSelect("opt");
  loadOptimizationArtifacts();
  restoreActiveJobsForPanel("optimize");
};

async function startArtifactOptimization() {
  const logEl = $("#opt-m6-log");
  const barEl = $("#opt-m6-bar");
  let payload;
  try {
    const scenario = demoScenarioPayload("opt");
    const train_end = $("#opt-train-end-v2").value;
    const validation_start = $("#opt-validation-start").value;
    if (!train_end || !validation_start) throw new Error("请显式选择训练集结束和验证集开始日");
    if (!(scenario.start <= train_end && train_end < validation_start && validation_start <= scenario.end)) {
      throw new Error("日期必须满足：场景开始 ≤ 训练结束 < 验证开始 ≤ 场景结束");
    }
    const benchmark_index = $("#opt-benchmark").value.trim().toUpperCase();
    if (!/^\d{6}\.(SH|SZ)$/.test(benchmark_index)) throw new Error("基准指数格式应如 000300.SH");
    const objective_metric = $("#opt-objective-v2").value;
    const objective_direction = $("#opt-direction").value;
    if (!objective_metric || !objective_direction) throw new Error("请选择验证集目标和优化方向");
    const seedRaw = $("#opt-seed").value.trim();
    const seed = Number(seedRaw);
    if (!seedRaw || !Number.isInteger(seed)) throw new Error("随机种子必须是显式整数");
    const wallclock = Number($("#opt-wallclock").value);
    if (!Number.isFinite(wallclock) || wallclock <= 0) throw new Error("最长运行秒数必须是正数");
    const patienceRaw = $("#opt-patience").value.trim();
    payload = {
      ...scenario,
      ..._poolPayload("#opt-pool", { requireChoice: true, demoContract: true }),
      artifacts: selectedOptimizationArtifacts(),
      train_end,
      validation_start,
      benchmark_index,
      objective_metric,
      objective_direction,
      constraints: parseExplicitArray("#opt-constraints", "硬约束"),
      relations: parseExplicitArray("#opt-relations", "参数关系"),
      seed,
      budget: {
        max_candidates: requiredInteger("#opt-max-candidates", "最多评估候选"),
        max_failures: requiredInteger("#opt-max-failures", "最大失败数"),
        max_wallclock_seconds: wallclock,
        max_family_size: requiredInteger("#opt-max-family", "最大家族大小"),
        early_stop_patience: patienceRaw ? requiredInteger("#opt-patience", "提前停止耐心值") : null,
      },
    };
  } catch (error) {
    logEl.innerHTML = "";
    logEl.append(makeLogLine("error", error.message));
    return;
  }
  await runJob({
    title: `M6 有界优化 (${payload.artifacts.length} 个 artifact)` ,
    panel: "optimize",
    start: () => api.post("/api/optimize/artifact-family", payload),
    logEl,
    progressBarEl: barEl,
    progressEl: null,
    metricEl: null,
    onDone: (result, terminal) => renderM6Result(result, terminal),
  });
}

// ============================================================
// Panel: Anti-Overfit (canonical M7)
// ============================================================

let M7_HANDOFF = null;

function handoffM6ToM7(runId) {
  sessionStorage.setItem("qf.m7.handoff", runId);
  navigatePanel("anti-overfit");
}

function requiredM7Number(id, label, { integer = false } = {}) {
  const raw = $(`#${id}`)?.value.trim() || "";
  const value = Number(raw);
  if (!raw || !Number.isFinite(value) || (integer && !Number.isInteger(value))) {
    throw new Error(`${label}必须显式填写${integer ? "整数" : "有限数"}`);
  }
  return value;
}

function requiredM7Array(id, label) {
  const value = parseExplicitArray(`#${id}`, label);
  if (value.length === 0 || value.some(item => typeof item !== "number" || !Number.isFinite(item))) {
    throw new Error(`${label}必须是非空有限数 JSON 数组`);
  }
  return value;
}

RENDERERS["anti-overfit"] = async function () {
  const root = $("#panel-anti-overfit");
  root.innerHTML = `
    <h1 class="page-title">M7 反过拟合验证</h1>
    <p class="page-sub">从不可变 M6 候选家族重放家族统计、PBO、成本扰动与容量面；不会访问 Locked OOS</p>
    <div class="alert warn mb-3"><strong>M7 是开发门禁，不是晋级。</strong> 所有会改变结论的统计阈值必须由你显式填写，平台不会猜默认值。</div>
    <div class="card mb-3">
      <div class="card-title">1. 选择 M6 推荐结果</div>
      <div class="field-row"><div class="field">
        <label>已封存 M6 运行 <span class="required">*</span></label>
        <select id="m7-m6-run"><option value="">加载中…</option></select>
      </div><div class="field" style="justify-content:flex-end;"><button class="btn" id="m7-load-handoff">核验并载入</button></div></div>
      <div id="m7-handoff-summary" class="mt-2"><p class="muted">请选择一条带完整曲线证据的新 M6 运行。</p></div>
    </div>
    <div class="card mb-3">
      <div class="card-title">2. 容量与成本扰动策略（全部必填）</div>
      <div class="field-row">
        <div class="field"><label>容量资金网格 JSON</label><input id="m7-capacity-aums" placeholder="首点必须等于 M6 初始资金，例如 [1000000,5000000]" /></div>
        <div class="field"><label>成交量参与率 JSON</label><input id="m7-participation" placeholder="例如 [0.05,0.10]" /></div>
      </div>
      <div class="field-row">
        <div class="field"><label>最低成交数量填充率</label><input id="m7-min-fill" type="number" step="any" placeholder="0~1" /></div>
        <div class="field"><label>最大容量收益退化</label><input id="m7-capacity-degradation" type="number" step="any" placeholder="非负小数" /></div>
      </div>
      <div class="field-row">
        <div class="field"><label>成本压力倍数</label><input id="m7-cost-multiplier" type="number" step="any" placeholder="必须 > 1；仅放大佣金、最低佣金与滑点" /></div>
        <div class="field"><label>最大成本扰动收益退化</label><input id="m7-perturb-degradation" type="number" step="any" placeholder="非负小数" /></div>
      </div>
      <div class="field-row">
        <div class="field"><label>最大异常改善</label><input id="m7-max-improvement" type="number" step="any" placeholder="非负小数" /></div>
        <div class="field"><label>最大总回放次数（资源门限）</label><input id="m7-max-replays" type="number" step="1" placeholder="必须覆盖候选+扰动+容量回放" /></div>
      </div>
    </div>
    <div class="card mb-3">
      <div class="card-title">3. 家族统计、PBO 与通过阈值（全部必填）</div>
      <div class="field-row">
        <div class="field"><label>Stationary bootstrap 重采样数</label><input id="m7-resamples" type="number" step="1" /></div>
        <div class="field"><label>期望 block 长度（交易日）</label><input id="m7-block-length" type="number" step="any" /></div>
      </div>
      <div class="field-row">
        <div class="field"><label>置信水平</label><input id="m7-confidence" type="number" step="any" placeholder="0~1（不含端点）" /></div>
        <div class="field"><label>年化交易日</label><input id="m7-days-year" type="number" step="1" /></div>
      </div>
      <div class="field-row">
        <div class="field"><label>随机种子</label><input id="m7-seed" type="number" step="1" /></div>
        <div class="field"><label>PBO 分块数</label><input id="m7-pbo-blocks" type="number" step="2" placeholder="偶数且 ≥ 4" /></div>
      </div>
      <div class="field-row">
        <div class="field"><label>PBO 选择指标</label><select id="m7-pbo-metric"><option value="">请选择</option><option value="mean">mean active return</option><option value="sharpe">active Sharpe</option></select></div>
        <div class="field"><label>PBO 最大组合数（资源门限）</label><input id="m7-pbo-combinations" type="number" step="1" /></div>
      </div>
      <div class="field-row">
        <div class="field"><label>家族 Reality Check 最大 p-value</label><input id="m7-max-pvalue" type="number" step="any" placeholder="0~1" /></div>
        <div class="field"><label>最大 PBO 概率</label><input id="m7-max-pbo" type="number" step="any" placeholder="0~1" /></div>
      </div>
      <div class="field"><label>最低 Deflated Sharpe 概率</label><input id="m7-min-dsr" type="number" step="any" placeholder="0~1" /></div>
      <button class="btn btn-primary mt-2" id="m7-run-btn" data-mutation disabled>运行规范 M7</button>
      <div class="progress mt-2"><div class="progress-bar" id="m7-bar"></div></div>
      <div class="log mt-2" id="m7-log"></div>
    </div>
    <div class="card"><div class="card-title">M7 结果</div><div id="m7-result"><p class="muted">运行后显示四类证据与工程门禁状态。</p></div></div>
  `;
  $("#m7-load-handoff").onclick = () => loadM7Handoff($("#m7-m6-run").value);
  $("#m7-run-btn").onclick = () => startM7();
  await populateM7RunSelect();
  restoreActiveJobsForPanel("anti-overfit");
};

async function populateM7RunSelect() {
  const select = $("#m7-m6-run");
  if (!select) return;
  try {
    const reports = await api.get("/api/reports");
    const runs = (reports.runs || []).filter(item => item.kind === "m6");
    select.innerHTML = `<option value="">请选择 M6 运行</option>` + runs.map(item =>
      `<option value="${esc(item.name)}" title="${esc(item.m7_evidence_reason || "")}" ${item.m7_evidence_complete ? "" : "disabled"}>${esc(item.display_name || item.name)} · ${esc(fmtDateTime(item.mtime_iso))}${item.m7_evidence_complete ? "" : " · 家族证据未通过核验"}</option>`
    ).join("");
    const compatibleRuns = runs.filter(item => item.m7_evidence_complete);
    const pending = sessionStorage.getItem("qf.m7.handoff");
    if (pending && compatibleRuns.some(item => item.name === pending)) {
      select.value = pending;
      await loadM7Handoff(pending);
    } else if (!compatibleRuns.length) {
      sessionStorage.removeItem("qf.m7.handoff");
      $("#m7-handoff-summary").innerHTML = `<div class="alert warn">当前没有通过完整家族核验的 M6 运行。请查看运行的阻断原因；补齐证据时须保留已有试验记录与预算，不能清空历史重新计数。</div>`;
    }
  } catch (error) {
    select.innerHTML = `<option value="">M6 列表加载失败</option>`;
    $("#m7-handoff-summary").innerHTML = `<div class="alert error">${esc(error.message)}</div>`;
  }
}

async function loadM7Handoff(runId) {
  const box = $("#m7-handoff-summary");
  const button = $("#m7-run-btn");
  M7_HANDOFF = null;
  button.disabled = true;
  if (!runId) {
    box.innerHTML = `<div class="alert warn">请先选择 M6 运行。</div>`;
    return;
  }
  box.innerHTML = `<div class="alert info">正在校验 M6 evidence manifest、候选身份和曲线证据…</div>`;
  try {
    const handoff = await api.get(`/api/anti-overfit/m7/handoff/${encodeURIComponent(runId)}`);
    M7_HANDOFF = handoff;
    sessionStorage.setItem("qf.m7.handoff", runId);
    const selected = handoff.candidate_catalog?.[handoff.recommended_candidate_id] || {};
    box.innerHTML = `
      <div class="grid grid-3">
        <div class="metric-card"><div class="metric-label">M6 推荐候选</div><div class="metric-value">${esc(selected.display_name || handoff.recommended_candidate_id.slice(0, 12))}</div></div>
        <div class="metric-card"><div class="metric-label">完整候选家族</div><div class="metric-value">${esc(handoff.candidate_count)}</div></div>
        <div class="metric-card"><div class="metric-label">验证期主动收益日</div><div class="metric-value">${esc(handoff.active_return_observations)}</div></div>
      </div>
      <div class="dim mt-2 mono">${esc(handoff.scenario.start)} ~ ${esc(handoff.scenario.end)} · snapshot=${esc(handoff.scenario.data_snapshot)} · baseline AUM=${esc(handoff.baseline_aum)}</div>
      <div class="dim mt-1">仅使用 M6 验证期，不把训练收益混入 M7；Locked OOS=NOT INJECTED，下方阈值不会自动填写。</div>`;
    button.disabled = false;
  } catch (error) {
    box.innerHTML = `<div class="alert error">该 M6 运行不能交接：${esc(error.message)}</div>`;
  }
}

async function startM7() {
  const logEl = $("#m7-log");
  if (!M7_HANDOFF) {
    logEl.innerHTML = ""; logEl.append(makeLogLine("error", "请先核验并载入 M6 运行")); return;
  }
  let payload;
  try {
    const pboMetric = $("#m7-pbo-metric").value;
    if (!pboMetric) throw new Error("请选择 PBO 选择指标");
    payload = {
      m6_run_id: M7_HANDOFF.m6_run_id,
      capacity_aums: requiredM7Array("m7-capacity-aums", "容量资金网格"),
      participation_rates: requiredM7Array("m7-participation", "成交量参与率"),
      minimum_fill_ratio: requiredM7Number("m7-min-fill", "最低成交数量填充率"),
      maximum_capacity_return_degradation: requiredM7Number("m7-capacity-degradation", "最大容量收益退化"),
      cost_stress_multiplier: requiredM7Number("m7-cost-multiplier", "成本压力倍数"),
      maximum_perturbation_return_degradation: requiredM7Number("m7-perturb-degradation", "最大成本扰动收益退化"),
      maximum_allowed_improvement: requiredM7Number("m7-max-improvement", "最大异常改善"),
      n_resamples: requiredM7Number("m7-resamples", "重采样数", { integer: true }),
      expected_block_length: requiredM7Number("m7-block-length", "期望 block 长度"),
      confidence_level: requiredM7Number("m7-confidence", "置信水平"),
      trading_days_per_year: requiredM7Number("m7-days-year", "年化交易日", { integer: true }),
      seed: requiredM7Number("m7-seed", "随机种子", { integer: true }),
      pbo_blocks: requiredM7Number("m7-pbo-blocks", "PBO 分块数", { integer: true }),
      pbo_selection_metric: pboMetric,
      pbo_max_combinations: requiredM7Number("m7-pbo-combinations", "PBO 最大组合数", { integer: true }),
      maximum_family_reality_check_p_value: requiredM7Number("m7-max-pvalue", "Reality Check 最大 p-value"),
      maximum_pbo_probability: requiredM7Number("m7-max-pbo", "最大 PBO 概率"),
      minimum_deflated_sharpe_probability: requiredM7Number("m7-min-dsr", "最低 Deflated Sharpe 概率"),
      max_total_replays: requiredM7Number("m7-max-replays", "最大总回放次数", { integer: true }),
    };
    if (payload.capacity_aums[0] !== Number(M7_HANDOFF.baseline_aum)) {
      throw new Error(`容量资金网格首点必须精确等于 M6 初始资金 ${M7_HANDOFF.baseline_aum}`);
    }
    const requiredReplays = M7_HANDOFF.candidate_count + 2
      + payload.capacity_aums.length * payload.participation_rates.length;
    if (payload.max_total_replays < requiredReplays) {
      throw new Error(`最大总回放次数至少为 ${requiredReplays}`);
    }
    if (payload.pbo_blocks > M7_HANDOFF.active_return_observations) {
      throw new Error(`PBO 分块数不得超过 ${M7_HANDOFF.active_return_observations} 个主动收益观测`);
    }
  } catch (error) {
    logEl.innerHTML = ""; logEl.append(makeLogLine("error", error.message)); return;
  }
  await runJob({
    title: `M7 artifact family (${M7_HANDOFF.candidate_count} 个候选)`,
    panel: "anti-overfit",
    start: () => api.post("/api/anti-overfit/m7", payload),
    logEl,
    progressBarEl: $("#m7-bar"),
    progressEl: null,
    metricEl: $("#m7-result"),
    onDone: (result, terminal) => renderM7Result(result, terminal),
  });
}

function renderM7Result(result, terminal = { status: "done", error: "" }) {
  const box = $("#m7-result");
  if (!box) return;
  if (terminal.status !== "done") {
    box.innerHTML = `<div class="alert error">M7 未完成：${esc(terminal.error || "查看任务日志")}</div>`;
    return;
  }
  const gate = result?.m7_gate || {};
  const observed = gate.observed || {};
  const thresholds = gate.thresholds || {};
  const statusClass = gate.status === "ENGINEERING_VALID" ? "pos" : gate.status === "BLOCKED" ? "neg" : "warn";
  box.innerHTML = `
    <div class="boundary-banner mb-2"><i class="ph ph-shield-warning"></i><div><strong>EXPERIMENTAL · ${esc(gate.status || "INDETERMINATE")}</strong><p>research_ready=false；没有访问 Locked OOS，也不会自动冻结或晋级。</p></div></div>
    <div class="grid grid-3">
      <div class="metric-card"><div class="metric-label">M7 工程门禁</div><div class="metric-value ${statusClass}">${esc(gate.status || "—")}</div></div>
      <div class="metric-card"><div class="metric-label">Reality Check p</div><div class="metric-value">${fmtNum(observed.family_reality_check_p_value, 4)}</div><div class="metric-sub">上限 ${fmtNum(thresholds.maximum_family_reality_check_p_value, 4)}</div></div>
      <div class="metric-card"><div class="metric-label">PBO</div><div class="metric-value">${fmtNum(observed.pbo_probability, 4)}</div><div class="metric-sub">上限 ${fmtNum(thresholds.maximum_pbo_probability, 4)}</div></div>
      <div class="metric-card"><div class="metric-label">Deflated Sharpe 概率</div><div class="metric-value">${fmtNum(observed.deflated_sharpe_probability, 4)}</div><div class="metric-sub">下限 ${fmtNum(thresholds.minimum_deflated_sharpe_probability, 4)}</div></div>
      <div class="metric-card"><div class="metric-label">成本扰动</div><div class="metric-value">${esc(result?.perturbation?.status || "—")}</div></div>
      <div class="metric-card"><div class="metric-label">实际 runner 回放</div><div class="metric-value">${esc(result?.replay_count ?? "—")}</div></div>
    </div>
    <div class="flex flex-gap mt-2"><a class="btn" target="_blank" rel="noopener" href="${esc(result.result_url || "#")}">打开不可变 M7 JSON</a></div>`;
}

// ============================================================
// Panel: Reports
// ============================================================

let currentReportIframe = null;
RENDERERS.reports = async function () {
  const root = $("#panel-reports");
  root.innerHTML = `
    <h1 class="page-title">回测结果与证据</h1>
    <p class="page-sub">选择一次历史运行，查看指标、收益曲线、风险图和完整证据报告</p>
    <div class="report-layout mb-3">
      <div class="card report-list" id="report-list"></div>
      <div id="report-viewer" class="report-viewer">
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
            el("div", { className: "mono", style: "font-size: 12px;", textContent: r.display_name || r.strategy || r.kind }),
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
  if (currentReportIframe) currentReportIframe.remove();
  currentReportIframe = null;

  const encoded = encodeURIComponent(runId);
  const [summaryResult, htmlResult] = await Promise.allSettled([
    api.get(`/api/reports/${encoded}/summary`),
    api.get(`/api/reports/${encoded}/html`),
  ]);
  const summary = summaryResult.status === "fulfilled" ? summaryResult.value : {};
  const htmlInfo = htmlResult.status === "fulfilled" ? htmlResult.value : {};
  const strategy = summary.display_name || summary.strategy || summary.run_config?.strategy?.name || summary.run_config?.strategy || "历史运行";
  const period = summary.start_date || summary.end_date
    ? `${fmtDate(summary.start_date)} ~ ${fmtDate(summary.end_date)}`
    : runId;

  viewer.innerHTML = `
    <section class="card report-summary">
      <div class="flex-between report-heading">
        <div>
          <div class="card-title">SELECTED RUN</div>
          <h2>${esc(strategy)}</h2>
          <p class="dim mono">${esc(period)}</p>
        </div>
        <div class="flex flex-gap">
          ${htmlInfo.url ? `<a class="btn" href="${esc(htmlInfo.url)}" target="_blank"><i class="ph ph-arrow-square-out"></i>新页打开完整报告</a>` : ""}
          <button class="btn" id="report-trash-btn" data-mutation><i class="ph ph-trash"></i>移到回收站</button>
        </div>
      </div>
      <div class="grid grid-3" id="report-metrics"></div>
    </section>
    ${summary.report_kind ? "" : `<section class="report-chart-grid">
      <div class="card report-chart-card"><div class="card-title">累计收益曲线</div><div id="report-equity-chart" class="report-chart"></div></div>
      <div class="card report-chart-card"><div class="card-title">回撤曲线</div><div id="report-drawdown-chart" class="report-chart"></div></div>
      <div class="card report-chart-card"><div class="card-title">每日收益分布</div><div id="report-return-chart" class="report-chart"></div></div>
      <div class="card report-chart-card"><div class="card-title">月度收益</div><div id="report-monthly-chart" class="report-chart"></div></div>
    </section>`}
    <section class="card report-document" id="report-document"></section>
  `;
  $("#report-trash-btn").onclick = () => trashReport(runId);
  if (summary.report_kind === "m7") {
    const gate = summary.m7_gate || {};
    const observed = gate.observed || {};
    const metricsBox = $("#report-metrics");
    metricsBox.innerHTML = `
      <div class="metric-card"><div class="metric-label">M7 工程门禁</div><div class="metric-value">${esc(gate.status || "—")}</div></div>
      <div class="metric-card"><div class="metric-label">Reality Check p</div><div class="metric-value">${fmtNum(observed.family_reality_check_p_value, 4)}</div></div>
      <div class="metric-card"><div class="metric-label">PBO</div><div class="metric-value">${fmtNum(observed.pbo_probability, 4)}</div></div>
      <div class="metric-card"><div class="metric-label">Deflated Sharpe 概率</div><div class="metric-value">${fmtNum(observed.deflated_sharpe_probability, 4)}</div></div>`;
  } else {
    renderMetricsInto($("#report-metrics"), summary);
  }
  if (!summary.report_kind) await renderReportCharts(runId);

  const documentBox = $("#report-document");
  if (htmlInfo.url) {
    documentBox.innerHTML = `<div class="card-title mb-2">完整证据报告</div>`;
    const iframe = el("iframe", { src: htmlInfo.url, className: "report-frame", style: "border: none;" });
    documentBox.append(iframe);
    currentReportIframe = iframe;
  } else {
    documentBox.innerHTML = `<div class="card-title mb-2">原始摘要</div>`;
    documentBox.append(el("pre", {
      className: "mono report-json",
      textContent: JSON.stringify(summary, null, 2),
    }));
  }
}

async function trashReport(runId) {
  if (!window.confirm("把这份报告移到本机可恢复回收站？它会从报告列表消失，但不会永久删除。")) return;
  try {
    const result = await api.del(`/api/reports/${encodeURIComponent(runId)}`);
    currentReportIframe = null;
    await RENDERERS.reports();
    window.alert(`报告已移到回收站。回收标识：${result.trash_id}`);
  } catch (error) {
    window.alert(`报告回收失败：${error.message}`);
  }
}

function reportPlotLayout(yFormat) {
  return {
    paper_bgcolor: "#0b151e",
    plot_bgcolor: "#0b151e",
    font: { family: "IBM Plex Sans", color: "#7e899a", size: 10 },
    margin: { t: 14, r: 16, b: 34, l: 52 },
    xaxis: { gridcolor: "#182632", zeroline: false, showgrid: false },
    yaxis: { gridcolor: "#182632", zeroline: false, tickformat: yFormat },
    showlegend: false,
    bargap: 0.12,
  };
}

async function renderReportCharts(runId) {
  const boxes = ["report-equity-chart", "report-drawdown-chart", "report-return-chart", "report-monthly-chart"]
    .map(id => document.getElementById(id));
  try {
    const data = await api.get(`/api/dashboard/nav-history?run_id=${encodeURIComponent(runId)}`);
    const dates = Array.isArray(data.dates) ? data.dates : [];
    const nav = Array.isArray(data.nav) ? data.nav.map(Number) : [];
    if (!nav.length || nav.some(v => !Number.isFinite(v)) || !Number.isFinite(nav[0]) || nav[0] === 0) {
      for (const box of boxes) box.innerHTML = `<p class="muted chart-empty">该报告没有可用的逐日净值数据</p>`;
      return;
    }
    const equity = nav.map(v => v / nav[0] - 1);
    let peak = nav[0];
    const drawdown = nav.map(v => {
      peak = Math.max(peak, v);
      return peak === 0 ? 0 : v / peak - 1;
    });
    const returns = nav.slice(1).map((v, i) => nav[i] === 0 ? 0 : v / nav[i] - 1);
    const monthlyDates = [];
    const monthlyReturns = [];
    let monthStart = 0;
    for (let i = 1; i <= nav.length; i += 1) {
      const currentMonth = dates[i]?.slice(0, 7);
      const activeMonth = dates[monthStart]?.slice(0, 7);
      if (i === nav.length || currentMonth !== activeMonth) {
        monthlyDates.push(activeMonth || `M${monthlyDates.length + 1}`);
        monthlyReturns.push(nav[i - 1] / nav[monthStart] - 1);
        monthStart = i;
      }
    }
    const config = { displayModeBar: false, responsive: true };
    Plotly.newPlot(boxes[0], [{
      x: dates, y: equity, type: "scatter", mode: "lines",
      line: { color: "#00d9a6", width: 1.8 },
      fill: "tozeroy", fillcolor: "rgba(0,217,166,0.08)",
    }], reportPlotLayout(".1%"), config);
    Plotly.newPlot(boxes[1], [{
      x: dates, y: drawdown, type: "scatter", mode: "lines",
      line: { color: "#ff6b6b", width: 1.5 },
      fill: "tozeroy", fillcolor: "rgba(255,107,107,0.10)",
    }], reportPlotLayout(".1%"), config);
    Plotly.newPlot(boxes[2], [{
      x: returns, type: "histogram", nbinsx: 42,
      marker: { color: "#5b9bff", line: { color: "#071019", width: 1 } },
    }], reportPlotLayout("d"), config);
    const monthlyColors = monthlyReturns.map(v => v >= 0 ? "#00d9a6" : "#ff6b6b");
    Plotly.newPlot(boxes[3], [{
      x: monthlyDates, y: monthlyReturns, type: "bar",
      marker: { color: monthlyColors },
    }], reportPlotLayout(".1%"), config);
  } catch (error) {
    for (const box of boxes) box.innerHTML = `<p class="muted chart-empty">图表加载失败：${esc(error.message)}</p>`;
  }
}

// ============================================================
// Panel: Settings
// ============================================================

RENDERERS.settings = async function () {
  const root = $("#panel-settings");
  root.innerHTML = `
    <h1 class="page-title">运行环境</h1>
    <p class="page-sub">API Key 可在本机只写入或清除，值永不回显；偏好设置不会改变回测口径。</p>
    <div class="card mb-3">
      <div class="card-title">Provider 凭据（只写）</div>
      <div class="alert info mb-2">输入框永远保持空白。保存后只返回“已配置/未配置”，不会读取或显示原值；清除操作必须单独勾选。</div>
      <div id="env-status"></div>
      <div id="settings-secret-fields" class="mt-3"></div>
      <button class="btn btn-primary mt-2" id="settings-secrets-save" type="button" data-mutation><i class="ph ph-key"></i>保存凭据变更</button>
      <div id="settings-secrets-result" class="mt-2"></div>
    </div>
    <div class="card mb-3">
      <div class="card-title">可修改的本机偏好</div>
      <div class="field-row">
        <div class="field"><label>策略生成首选后端</label><select id="settings-backend"><option value="">每次手动选择</option><option value="mock">Mock</option><option value="minimax">MiniMax</option><option value="openai">OpenAI</option><option value="anthropic">Anthropic</option><option value="deepseek">DeepSeek</option><option value="qwen">Qwen</option></select></div>
        <div class="field"><label>作业轮询间隔（秒）</label><input id="settings-poll" type="number" min="1" max="30" placeholder="不设置" /></div>
      </div>
      <button class="btn btn-primary mt-2" id="settings-save" type="button" data-mutation><i class="ph ph-floppy-disk"></i>保存非密钥偏好</button>
      <div id="settings-result" class="mt-2"></div>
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
    const secretFields = $("#settings-secret-fields");
    for (const key of s.editable_secret_keys || []) {
      const row = el("div", { className: "field-row", style: "align-items:end;" },
        el("div", { className: "field" },
          el("label", { textContent: key }),
          el("input", { id: `secret-${key}`, type: "password", autocomplete: "new-password", placeholder: "留空表示不修改" }),
        ),
        el("label", { className: "flex flex-gap", style: "padding:10px 0;" },
          el("input", { id: `secret-clear-${key}`, type: "checkbox" }),
          el("span", { textContent: "清除现有值" }),
        ),
      );
      secretFields.append(row);
    }
    $("#settings-secrets-save").onclick = async () => {
      const box = $("#settings-secrets-result");
      const updates = {};
      try {
        for (const key of s.editable_secret_keys || []) {
          const value = $(`#secret-${key}`).value;
          const clear = $(`#secret-clear-${key}`).checked;
          if (value && clear) throw new Error(`${key} 不能同时填写新值并勾选清除`);
          if (value) updates[key] = value;
          else if (clear) updates[key] = null;
        }
        if (!Object.keys(updates).length) throw new Error("没有凭据变更需要保存");
        const result = await api.put("/api/settings", { secret_updates: updates });
        for (const key of Object.keys(updates)) {
          $(`#secret-${key}`).value = "";
          $(`#secret-clear-${key}`).checked = false;
        }
        box.innerHTML = `<div class="alert success">凭据状态已更新；接口未返回任何密钥值。${Object.entries(result.env || {}).filter(([, configured]) => configured).map(([key]) => esc(key)).join("、") || "当前无已配置项"}</div>`;
        setTimeout(() => RENDERERS.settings(), 700);
      } catch (error) { box.innerHTML = `<div class="alert error">${esc(error.message)}</div>`; }
    };
    $("#settings-backend").value = s.settings?.preferred_llm_backend || "";
    $("#settings-poll").value = s.settings?.job_poll_interval_seconds || "";
    $("#settings-save").onclick = async () => {
      const box = $("#settings-result");
      const backend = $("#settings-backend").value || null;
      const rawPoll = $("#settings-poll").value;
      const poll = rawPoll ? Number(rawPoll) : null;
      try {
        if (poll !== null && (!Number.isInteger(poll) || poll < 1 || poll > 30)) throw new Error("轮询间隔必须是 1 到 30 秒的整数");
        await api.put("/api/settings", { preferred_llm_backend: backend, job_poll_interval_seconds: poll });
        box.innerHTML = `<div class="alert success">偏好已保存。API key、回测参数和研究阈值均未改动。</div>`;
      } catch (error) { box.innerHTML = `<div class="alert error">${esc(error.message)}</div>`; }
    };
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

window.addEventListener("DOMContentLoaded", () => {
  const initial = (location.hash || "#studio").replace(/^#/, "");
  showPanel(initial === "workflow" ? "studio" : initial);
});
