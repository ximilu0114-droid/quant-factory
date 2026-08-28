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

const PANELS = ["workflow", "protocol", "dashboard", "workbench", "data", "universe", "generate", "strategies", "backtest", "optimize", "anti-overfit", "locked-oos", "reports", "settings"];
const PANEL_TITLES = {
  workflow: "研究工作流",
  protocol: "研究协议",
  dashboard: "历史总览",
  workbench: "监督工作台",
  data: "数据",
  universe: "股票池",
  generate: "策略生成",
  strategies: "策略库",
  backtest: "日频回测",
  optimize: "M6 优化",
  "anti-overfit": "反过拟合",
  "locked-oos": "Locked OOS",
  reports: "回测结果与证据",
  settings: "运行环境",
};

const TOOL_PANELS = new Set(["protocol", "data", "universe", "generate", "strategies", "backtest", "optimize", "anti-overfit", "locked-oos"]);
const MUTATION_CONTROLS = ["data-pull-btn", "data-convert-btn", "gen-btn", "bt-btn", "opt-param-btn", "ci-btn", "ao-run-btn"];

let currentPanel = "workflow";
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
  if (!PANELS.includes(name)) name = "workflow";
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

$("#topbar-back")?.addEventListener("click", () => navigatePanel("workflow"));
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
  "anti-overfit": {
    "anti-overfit.run": { logEl: "#ao-log", progressBarEl: "#ao-bar", metricEl: "#ao-summary" },
    "anti_overfit.run": { logEl: "#ao-log", progressBarEl: "#ao-bar", metricEl: "#ao-summary" },
  },
};

function setStatus(kind, text) {
  const dot = $("#ws-status");
  const txt = $("#ws-status-text");
  if (dot) dot.className = `status-dot ${kind === "connected" ? "connected" : kind === "error" ? "error" : ""}`;
  if (txt) txt.textContent = text;
}

async function applyReadOnlyBoundary(root, panelName) {
  if (!root) return;
  if (!workflowState) {
    try { await ensureWorkflow(); } catch (error) { /* Fail closed below. */ }
  }
  const writablePanels = new Set(workflowState?.capabilities?.writable_panels || []);
  if (workflowState?.capabilities?.demo_mutations_enabled && writablePanels.has(panelName)) {
    if ((panelName === "generate" || panelName === "backtest") && !root.querySelector(".demo-boundary-banner")) {
      const banner = el("div", { className: "boundary-banner demo-boundary-banner", role: "status" },
        el("i", { className: "ph ph-flask", ariaHidden: "true" }),
        el("div", {},
          el("strong", {}, "本机 DEMO 可执行"),
          el("p", {}, "结果固定标记为 DEMO / UNVERIFIED；不会访问 Locked OOS，也不能推动策略晋级。"),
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
    data: "数据拉取、转换和 snapshot 发布属于写操作；当前 M0 Web 未注入 DevDataSession。",
    generate: "生成必须绑定封存协议、显式 DEV data session 与后端；当前 Web 不具备这些授权。",
    backtest: "正式回测必须绑定封存协议、数据会话、成本与区间；当前仅开放历史证据查看。",
    optimize: "M6 优化与人工冻结不得绕过预冻结隔离；当前 Web 只读。",
    "anti-overfit": "此页旧 P5 路径仅属 EXPERIMENTAL，不能替代严格 M7 门禁；执行入口保持关闭。",
    settings: "运行设置会改变研究行为；M0 Web 仅展示当前环境，不允许编辑。",
  };
  const reason = panelReasons[panelName] || workflowState?.capabilities?.blocked_reason
    || "M0 阶段 Web 仅允许只读访问；禁止启动任务或修改状态。";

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

RENDERERS.protocol = async function () {
  const root = $("#panel-protocol");
  root.innerHTML = `<div class="workflow-loading"><span></span>正在校验研究协议…</div>`;
  try {
    const data = await ensureWorkflow();
    const protocol = data.sources.protocol;
    root.innerHTML = `
      <div class="detail-page-heading">
        <div><p class="section-kicker">RESEARCH PROTOCOL</p><h1 class="page-title">研究协议</h1><p class="page-sub">当前 Web 仅核验与展示；协议封存必须走受控 owner 流程。</p></div>
        <button class="btn btn-quiet" id="protocol-back" type="button"><i class="ph ph-arrow-left"></i>返回工作流</button>
      </div>
      <div class="detail-layout">
        <section class="detail-section"><div class="section-title-row"><h2>协议身份</h2><span id="protocol-state"></span></div><div id="protocol-facts"></div></section>
        <section class="detail-section"><div class="section-title-row"><h2>待 owner 确认</h2><span class="mono">${protocol.tbd_count} ITEMS</span></div><div id="protocol-tbd" class="decision-list"></div></section>
      </div>
    `;
    $("#protocol-state").append(tag(protocol.research_ready ? "RESEARCH" : "BLOCKED", protocol.research_ready ? "ok" : "err"));
    $("#protocol-facts").append(detailGrid([
      ["名称", protocol.name], ["版本", protocol.version, true], ["可信度", protocol.credibility],
      ["封存", protocol.sealed ? "是" : "否"], ["结构校验", protocol.structurally_valid ? "通过" : "失败"],
      ["作者", protocol.author], ["provenance hash", protocol.provenance_hash, true], ["修改时间", fmtDateTime(protocol.modified_at)],
    ]));
    const list = $("#protocol-tbd");
    if (!protocol.tbd_fields.length) list.append(el("p", { className: "empty-state" }, "没有待确认字段"));
    protocol.tbd_fields.forEach((field, index) => list.append(
      el("div", { className: "decision-row" },
        el("span", { className: "decision-index mono", textContent: String(index + 1).padStart(2, "0") }),
        el("code", { textContent: field }),
        tag("TBD-USER", "warn"),
      ),
    ));
    $("#protocol-back").onclick = () => navigatePanel("workflow");
  } catch (error) {
    root.innerHTML = `<div class="alert error">协议加载失败：${esc(error.message)}</div>`;
  }
};

RENDERERS["locked-oos"] = async function () {
  const root = $("#panel-locked-oos");
  root.innerHTML = `<div class="workflow-loading"><span></span>正在核验 Locked OOS 准入条件…</div>`;
  try {
    const data = await ensureWorkflow();
    const m7 = data.sources.m7;
    const blockers = [
      ...data.sources.protocol.blockers,
      ...data.sources.snapshots.blockers,
      ...m7.blockers,
      "尚无绑定候选、协议与 snapshot 的签名冻结凭据",
      "尚无外部 evaluator 部署与一次性凭据链",
    ];
    root.innerHTML = `
      <div class="detail-page-heading">
        <div><p class="section-kicker">ISOLATED EVALUATION</p><h1 class="page-title">Locked OOS</h1><p class="page-sub">此界面不会暴露 vault 路径、凭据、原始数据或未签名指标。</p></div>
        <span class="large-status status-mut">NOT EVALUATED</span>
      </div>
      <div class="locked-layout">
        <section class="detail-section locked-summary"><i class="ph ph-lock-key"></i><div><h2>评估入口未开放</h2><p>只有严格 M7 通过、候选人工冻结、独立 evaluator 凭据就绪后，才允许一次性评估。</p></div></section>
        <section class="detail-section"><div class="section-title-row"><h2>准入核验</h2><span class="mono">${blockers.length} BLOCKERS</span></div><div id="locked-blockers" class="decision-list"></div></section>
        <section class="detail-section"><div class="section-title-row"><h2>最新 M7 证据</h2><span id="locked-m7-state"></span></div><div id="locked-m7"></div></section>
      </div>
    `;
    $("#locked-m7-state").append(tag(m7.status, statusKind(m7.status)));
    const list = $("#locked-blockers");
    blockers.forEach((blocker, index) => list.append(el("div", { className: "decision-row blocker" },
      el("span", { className: "decision-index mono", textContent: String(index + 1).padStart(2, "0") }),
      el("span", { textContent: blocker }), tag("BLOCKED", "err"),
    )));
    $("#locked-m7").append(detailGrid([
      ["可信度", m7.credibility], ["研究就绪", m7.research_ready ? "是" : "否"],
      ["candidate", m7.candidate_id, true], ["snapshot", m7.snapshot_id, true],
      ["report hash", m7.report_hash, true], ["更新时间", fmtDateTime(m7.modified_at)],
    ]));
  } catch (error) {
    root.innerHTML = `<div class="alert error">Locked OOS 状态加载失败：${esc(error.message)}</div>`;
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

RENDERERS.data = function () {
  const root = $("#panel-data");
  root.innerHTML = `
    <h1 class="page-title">数据</h1>
    <p class="page-sub">DEV snapshot、研究认证与本机数据访问边界</p>

    <div class="card mb-3 data-projection-card">
      <div class="card-title">只读数据投影</div>
      <div id="data-access-projection"><p class="muted">正在核验 snapshot manifests 与 DevDataSession…</p></div>
    </div>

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
  $("#data-check-btn").onclick = () => navigatePanel("dashboard");
  $("#data-convert-btn").onclick = () => startDataConvert();

  // panel 重渲时，恢复当前 panel 还在跑的任务
  restoreActiveJobsForPanel("data");
  renderDataAccessProjection();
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
    const status = item.projection_status === "BLOCKED_OVERSIZED"
      ? "manifest 较大，运行时完整验证"
      : "DEMO / UNVERIFIED";
    select.append(el("option", {
      value: id,
      textContent: `${id}${range} · ${status}`,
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
      hint.textContent = "该快照 manifest 过大，页面未解析覆盖范围；提交后后端仍会完整校验。";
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
  let env = {};
  try { env = (await api.get("/api/settings"))?.env || {}; } catch (error) { env = {}; }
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
      onDone: (result) => {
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
        ${htmlInfo.url ? `<a class="btn" href="${esc(htmlInfo.url)}" target="_blank"><i class="ph ph-arrow-square-out"></i>新页打开完整报告</a>` : ""}
      </div>
      <div class="grid grid-3" id="report-metrics"></div>
    </section>
    <section class="report-chart-grid">
      <div class="card report-chart-card"><div class="card-title">累计收益曲线</div><div id="report-equity-chart" class="report-chart"></div></div>
      <div class="card report-chart-card"><div class="card-title">回撤曲线</div><div id="report-drawdown-chart" class="report-chart"></div></div>
      <div class="card report-chart-card"><div class="card-title">每日收益分布</div><div id="report-return-chart" class="report-chart"></div></div>
      <div class="card report-chart-card"><div class="card-title">月度收益</div><div id="report-monthly-chart" class="report-chart"></div></div>
    </section>
    <section class="card report-document" id="report-document"></section>
  `;
  renderMetricsInto($("#report-metrics"), summary);
  await renderReportCharts(runId);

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
    setBox.append(el("button", {
      className: "btn mt-2 blocked-action",
      id: "settings-edit-btn",
      disabled: true,
      ariaDisabled: "true",
      title: "运行设置会改变研究行为；M0 Web 仅展示当前环境，不允许编辑。",
    }, "当前为只读"));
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

const initial = (location.hash || "#workflow").replace(/^#/, "");
showPanel(initial);
