// Simple generation and a dedicated optimization workspace share one durable task viewer.
let studioTimer = null;
let studioJobId = localStorage.getItem("qf-studio-job") || "";
let studioResult = null;
let studioSocket = null;
let studioProgress = "";
let studioRenderedJob = "";
const studioActive = () => ["studio", "optimize"].includes(currentPanel);

function studioMetrics(result, label) {
  const metrics = result?.metrics;
  if (!metrics) return "";
  return `<section class="studio-result"><h3>${esc(label)}</h3><div class="studio-metrics">
    <div><span>收益率</span><strong class="${sign(metrics.total_return)}">${fmtPct(metrics.total_return)}</strong></div>
    <div><span>最大回撤</span><strong>${fmtPct(metrics.max_drawdown)}</strong></div>
    <div><span>上涨日占比</span><strong>${fmtPct(metrics.win_rate)}</strong></div>
    </div><p class="muted">${esc(metrics.start_date)} — ${esc(metrics.end_date)}</p></section>`;
}

function studioBusy(busy) {
  for (const id of ["studio-start", "studio-auto", "studio-optimize", "studio-source", "studio-mode", "studio-rounds", "studio-date-start", "studio-date-end", "studio-backtest"]) {
    const element = document.getElementById(id);
    if (element) element.disabled = busy;
  }
  $("#studio-cancel").hidden = !busy;
}

function studioStage(stage) {
  if (!stage || !studioActive()) return;
  studioProgress = stage.label;
  const percent = stage.total > 0 ? Math.max(0, Math.min(100, Math.floor(100 * stage.current / stage.total))) : 0;
  $("#studio-bar").value = percent;
  $("#studio-stage").textContent = `${percent}% · ${stage.label}`;
}

function studioConnect(jobId) {
  if (studioSocket?.jobId === jobId && studioSocket.readyState < 2) return;
  studioSocket?.close();
  const socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/${jobId}`);
  studioSocket = socket;
  socket.jobId = jobId;
  socket.onmessage = event => {
    if (jobId !== studioJobId) return;
    const message = JSON.parse(event.data);
    if (message.type === "progress") studioStage(message.payload);
  };
}

function studioRounds(result) {
  return (result.rounds || []).filter(row => row.round > 0).map(row => {
    const analysis = row.analysis;
    return `<details class="studio-round"><summary>第 ${row.round} 轮 · ${row.status === "failed" ? "未通过" : row.selected === false ? "保留此前较优策略" : "回测完成"}</summary>
      ${analysis ? `<p class="muted">AI 解读与改动假设，须用回测核验；文字中的因果判断和推算不属于已核实指标。</p><h4>交叉归因分析</h4><p>${esc(analysis.diagnosis)}</p><h4>反方检验</h4><p>${esc(analysis.counterargument)}</p><h4>本轮改动</h4><p>${esc(analysis.proposed_change)}</p>` : '<p class="muted">旧任务未记录归因报告；新优化会逐轮保存。</p>'}
      ${row.reason ? `<p class="studio-notice">${esc(row.reason)}</p>` : studioMetrics(row.backtest, "本轮训练回测")}</details>`;
  }).join("");
}

async function studioPoll() {
  clearTimeout(studioTimer);
  if (!studioJobId || !studioActive()) return;
  const requestedId = studioJobId;
  try {
    const [history, activity] = await Promise.all([
      api.get(`/api/jobs/${requestedId}`), api.get(`/api/studio/activity/${requestedId}`),
    ]);
    if (requestedId !== studioJobId || !studioActive()) return;
    const job = history.job;
    const busy = ["pending", "running", "cancel_requested"].includes(job.status);
    const option = Array.from($("#studio-source").options).find(item => item.value === requestedId);
    if (option) option.textContent = `${option.dataset.strategyName || "运行记录"} · ${fmtDateTime(job.submitted_at)} · ${{done:"已完成",running:"运行中",pending:"排队中",error:"失败",cancelled:"已停止",interrupted:"已中断"}[job.status] || job.status}`;
    studioBusy(busy);
    $("#studio-monitor").hidden = false;
    const records = activity.activity || [];
    if (records.length) studioStage(records[records.length - 1]);
    else studioStage({ current: job.status === "done" ? 1 : 0, total: 1, label: busy ? "等待阶段进度…" : "旧任务没有阶段记录" });
    const seconds = Math.max(0, Math.floor((Date.parse(job.finished_at || new Date().toISOString()) - Date.parse(job.started_at || job.submitted_at)) / 1000));
    $("#studio-elapsed").textContent = Number.isFinite(seconds) ? `已用时 ${Math.floor(seconds / 60)}分${seconds % 60}秒 · 按完成阶段计进度，AI 生成期间可能暂时不变` : "";
    const log = $("#studio-log");
    const wasAtBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 30;
    log.textContent = records.map(row => `[${new Date(row.time).toLocaleTimeString()}] ${row.label}`).join("\n") || "旧任务未保存详细日志。新任务会在这里持续显示并保存。";
    if (job.error) log.textContent += `\n[失败] ${job.error}`;
    if (!busy) log.textContent += `\n[状态] ${{done:"已完成",error:"失败",cancelled:"已停止",interrupted:"已中断"}[job.status] || job.status}`;
    if (wasAtBottom) log.scrollTop = log.scrollHeight;
    if (busy) studioConnect(requestedId); else studioSocket?.close();
    $("#studio-status").textContent = busy
      ? (job.status === "cancel_requested" ? "正在停止，当前计算结束后不会开始下一步…" : studioProgress)
      : ({ done: "已完成", error: "这次运行没有完成，请展开日志查看原因。", interrupted: "运行已中断，可以重新开始。", cancelled: "已停止" }[job.status] || job.status);
    $("#studio-optimize-box").hidden = currentPanel !== "optimize" || job.status !== "done";
    $("#studio-go-optimize").hidden = currentPanel !== "studio" || job.status !== "done";
    $("#studio-report-link").hidden = job.status !== "done";
    $("#studio-code").hidden = $("#studio-backtest").hidden = job.status !== "done";
    if (job.status === "done" && studioRenderedJob !== requestedId) {
      studioRenderedJob = requestedId;
      studioResult = job.result;
      const result = studioResult;
      $("#studio-selected-idea").textContent = result.idea;
      $("#studio-results").innerHTML =
        `<p class="muted">以下是已保存结果：${result.scenario?.universe_mode === "all_a_share" ? "全市场 A 股" : "旧版沪深300历史成分"}。新任务采用上方选择的日期和全市场范围。</p>` +
        studioMetrics(result.backtest, result.optimization_completed ? "优化后的训练回测" : "策略回测") +
        studioMetrics(result.validation, "保留时段表现") +
        (result.optimization_completed ? `<p class="muted">已尝试 ${result.rounds.length - 1} 轮优化；${result.rounds.filter(row => row.status === "failed").length} 轮未通过检查。</p>` : "") +
        (result.validation_disabled ? '<p class="muted">继续优化仅使用训练区间，已查看的保留时段不再重复评分。</p>' : "") +
        (result.validation_error ? '<p class="studio-notice">保留时段暂未完成回测。</p><button type="button" class="btn" id="studio-retry-validation">重试检查</button>' : "") +
        studioRounds(result) + '<p class="muted">历史回测不代表未来收益；上涨日占比不是逐笔交易胜率，收益未计个人递延红利税。</p>';
      if (result.validation_error) $("#studio-retry-validation").onclick = async () => {
        $("#studio-retry-validation").disabled = true;
        try {
          const response = await api.post("/api/studio/retry-validation", { source_job_id: studioJobId });
          studioSelectJob(response.job_id);
          await studioPoll();
        } catch (error) {
          $("#studio-status").textContent = error.message.replace(/^\d+ · /, "");
          $("#studio-retry-validation").disabled = false;
        }
      };
    }
    if (busy) studioTimer = setTimeout(studioPoll, 2000);
  } catch (error) {
    if (!studioActive()) return;
    $("#studio-status").textContent = "连接暂时中断，正在重新连接…";
    studioTimer = setTimeout(studioPoll, 4000);
  }
}

function studioSelectJob(id) {
  studioJobId = id;
  localStorage.setItem("qf-studio-job", id);
  studioRenderedJob = "";
  studioProgress = "";
  studioResult = null;
  const selector = $("#studio-source");
  if (id && !Array.from(selector.options).some(option => option.value === id)) selector.append(el("option", {value:id, textContent:"当前运行"}));
  selector.value = id;
  $("#studio-selected-idea").textContent = "";
  $("#studio-monitor").hidden = true;
  $("#studio-report-link").hidden = true;
  $("#studio-code").hidden = $("#studio-backtest").hidden = true;
  studioBusy(false);
  studioSocket?.close();
  $("#studio-results").innerHTML = "";
  $("#studio-optimize-box").hidden = true;
  $("#studio-go-optimize").hidden = true;
}

async function studioStart({ automatic = false, optimize = false, backtest = false } = {}) {
  const idea = $("#studio-idea").value.trim();
  if (!automatic && !optimize && !backtest && !idea) {
    $("#studio-status").textContent = "写下你的思路，或点击“让 AI 自己生成”。";
    $("#studio-idea").focus();
    return;
  }
  const start = $("#studio-date-start").value, end = $("#studio-date-end").value;
  if (!start || !end || start > end) {
    $("#studio-status").textContent = "请选择有效的开始和结束日期。";
    return;
  }
  const rounds = optimize ? Number($("#studio-rounds").value) : 0;
  if (optimize && (!Number.isInteger(rounds) || rounds < 1 || rounds > 50)) {
    $("#studio-status").textContent = "优化轮数请选择 1 到 50 之间的整数。";
    return;
  }
  if (optimize) {
    localStorage.setItem("qf-studio-rounds", String(rounds));
    localStorage.setItem("qf-studio-mode", $("#studio-mode").value);
  }
  studioBusy(true);
  $("#studio-cancel").hidden = true;
  $("#studio-status").textContent = "正在准备…";
  try {
    const response = await api.post("/api/studio/run", {
      idea: automatic ? "" : idea, strategy_name: $("#studio-name").value.trim(), rounds, source_job_id: (optimize || backtest) ? studioJobId : null, start, end,
      optimization_mode: optimize ? $("#studio-mode").value : "auto",
    });
    studioSelectJob(response.job_id);
    await studioPoll();
  } catch (error) {
    studioBusy(false);
    $("#studio-status").textContent = error.message.replace(/^\d+ · /, "");
  }
}

function studioDateHint() {
  const start = $("#studio-date-start").value, end = $("#studio-date-end").value;
  let text = "单独回测使用所选完整区间，预热行情不计入收益。";
  if (currentPanel === "optimize" && start && end && start <= end) {
    const first = Date.parse(start), last = Date.parse(end);
    const split = first + Math.floor((last-first)/86400000 * .75)*86400000;
    text = `优化训练：${start} — ${new Date(split).toISOString().slice(0,10)}（区间前75%）；其余日期仅用于尚未展示过的开发检查，不称为独立样本。下方“重新回测”可查看完整区间。`;
  }
  $("#studio-date-hint").textContent = text;
}

async function studioRender() {
  clearTimeout(studioTimer);
  const root = $(`#panel-${currentPanel}`);
  let shell = $("#studio-shell");
  if (!shell) {
    root.innerHTML = `<div id="studio-shell" class="studio-shell">
      <p class="studio-eyebrow">策略研究</p><h1 id="studio-title"></h1><p id="studio-intro" class="studio-intro"></p>
      <div id="studio-library" class="studio-composer" hidden><label for="studio-source">选择已生成的策略或优化记录</label><select id="studio-source"><option>正在读取…</option></select><p id="studio-selected-idea" class="muted"></p></div>
      <div class="studio-composer"><div class="studio-actions"><label for="studio-date-start">回测开始 <input type="date" id="studio-date-start" /></label><label for="studio-date-end">回测结束 <input type="date" id="studio-date-end" /></label></div><p class="muted">股票池：全市场 A 股（沪、深、北）。策略可以在内部进一步选股；不会用今天的股票名单替代历史股票池。</p><p id="studio-date-hint" class="muted"></p></div>
      <div id="studio-composer" class="studio-composer"><label for="studio-name">策略名称</label><input id="studio-name" type="text" maxlength="80" placeholder="例如：低波动趋势 · 第一版（可选）" /><label for="studio-idea">你的策略思路</label>
        <textarea id="studio-idea" maxlength="4000" rows="5" placeholder="例如：寻找趋势向上、波动较低的股票，减少频繁交易…"></textarea>
        <div class="studio-actions"><button type="button" class="btn btn-primary" id="studio-start">生成并回测 ↗</button><button type="button" class="btn" id="studio-auto">让 AI 自己生成</button></div>
      </div>
      <p id="studio-environment" class="muted">正在准备历史行情…</p>
      <button type="button" class="btn btn-primary" id="studio-go-optimize" hidden>优化这个策略 →</button>
      <div id="studio-optimize-box" class="studio-optimize" hidden><div><h2>AI 归因并优化</h2><p class="muted">分析 → 反方检验 → 修改 → 回测比较，每轮都保留记录。</p></div>
        <label for="studio-mode">优化方式 <select id="studio-mode"><option value="auto">AI 自动选择</option><option value="parameters">仅调整参数</option><option value="logic">改进策略逻辑</option></select></label>
        <label for="studio-rounds">优化轮数 <input id="studio-rounds" type="number" value="3" min="1" max="50" step="1" /></label><button type="button" class="btn btn-primary" id="studio-optimize">开始归因并优化</button></div>
      <div class="studio-status-row"><p id="studio-status" role="status" aria-live="polite"></p><button type="button" class="btn" id="studio-cancel" hidden>停止</button></div>
      <section id="studio-monitor" hidden><label id="studio-stage" for="studio-bar">等待开始</label><progress id="studio-bar" max="100" value="0"></progress><p id="studio-elapsed" class="muted"></p><details class="studio-terminal"><summary>运行日志</summary><pre id="studio-log" aria-label="运行日志"></pre></details></section>
      <div class="studio-actions"><button type="button" class="btn" id="studio-code" hidden>查看策略代码</button><button type="button" class="btn" id="studio-backtest" hidden>按所选日期重新回测</button></div>
      <button type="button" class="btn" id="studio-report-link" hidden>查看详细回测报告 →</button><div id="studio-results"></div>
      <dialog id="studio-stop-dialog"><h2>如何停止当前任务？</h2><p>立即终止会结束本任务进程，当前步骤未完成的结果不会采用。</p><div class="studio-actions"><button type="button" class="btn" id="studio-stop-dismiss">继续运行</button><button type="button" class="btn" id="studio-stop-step">完成当前步骤后停止</button><button type="button" class="btn btn-danger" id="studio-stop-kill">立即终止任务</button></div></dialog>
    </div>`;
    shell = $("#studio-shell");
    const savedRounds = Number(localStorage.getItem("qf-studio-rounds"));
    if (Number.isInteger(savedRounds) && savedRounds >= 1 && savedRounds <= 50) $("#studio-rounds").value = savedRounds;
    const savedMode = localStorage.getItem("qf-studio-mode");
    if (["auto", "parameters", "logic"].includes(savedMode)) $("#studio-mode").value = savedMode;
    for (const [id,key,fallback] of [["studio-date-start","qf-studio-start","2024-01-01"],["studio-date-end","qf-studio-end","2026-01-31"]]) {
      const input = document.getElementById(id);
      input.value = localStorage.getItem(key) || fallback;
      input.onchange = () => {localStorage.setItem(key,input.value); studioDateHint();};
    }
    $("#studio-code").onclick = () => studioShowCode(studioJobId);
    $("#studio-backtest").onclick = () => studioStart({backtest:true});
    $("#studio-start").onclick = () => studioStart();
    $("#studio-auto").onclick = () => studioStart({ automatic: true });
    $("#studio-optimize").onclick = () => studioStart({ optimize: true });
    $("#studio-go-optimize").onclick = () => navigatePanel("optimize");
    $("#studio-cancel").onclick = () => $("#studio-stop-dialog").showModal();
    $("#studio-stop-dismiss").onclick = () => $("#studio-stop-dialog").close();
    async function stop(mode) {
      $("#studio-stop-dialog").close();
      try { await api.post(`/api/studio/jobs/${studioJobId}/stop`, {mode}); await studioPoll(); }
      catch (error) { $("#studio-status").textContent = error.message.replace(/^\d+ · /, ""); }
    }
    $("#studio-stop-step").onclick = () => stop("finish_step");
    $("#studio-stop-kill").onclick = () => stop("kill");
    $("#studio-report-link").onclick = async () => {
      const response = await api.get("/api/studio/strategies");
      const group = response.strategies.find(item => item.job_ids.includes(studioJobId));
      window.studioReportStrategy = group?.strategy_id || "";
      navigatePanel("reports");
    };
    $("#studio-source").onchange = async event => {
      studioSelectJob(event.target.value);
      if (!event.target.value) $("#studio-status").textContent = "请选择一个已完成回测的策略。";
      await studioPoll();
    };
  } else root.append(shell);
  const optimize = currentPanel === "optimize";
  $("#studio-title").textContent = optimize ? "让已有策略继续进化。" : "让 AI 帮你研究策略。";
  $("#studio-intro").textContent = optimize ? "选择策略和轮数，AI 交叉分析训练证据，再优化参数或交易逻辑。" : "写下交易思路，生成策略并回测；完成后点击“优化这个策略”。";
  $("#studio-composer").hidden = optimize;
  $("#studio-library").hidden = !optimize;
  $("#studio-optimize-box").hidden = true;
  $("#studio-go-optimize").hidden = true;
  if (optimize) {
    try {
      const [{ jobs: history }, {strategies}] = await Promise.all([api.get("/api/jobs"), api.get("/api/studio/strategies")]);
      const names = new Map(strategies.flatMap(group => group.job_ids.map(id => [id, group.name])));
      if (!studioActive()) return;
      const list = history.filter(job => job.name === "studio").sort((a,b) => String(b.submitted_at).localeCompare(String(a.submitted_at))).slice(0,50);
      const selector = $("#studio-source");
      selector.innerHTML = '<option value="">请选择策略或运行记录</option>';
      for (const job of list) {
        const option = el("option", {value:job.job_id,textContent:`${names.get(job.job_id) || "运行记录"} · ${fmtDateTime(job.submitted_at)} · ${{done:"已完成",running:"运行中",pending:"排队中",error:"失败",cancelled:"已停止",interrupted:"已中断"}[job.status] || job.status}`});
        option.dataset.strategyName = names.get(job.job_id) || "运行记录";
        selector.append(option);
      }
      selector.value = studioJobId;
      if (!studioJobId) $("#studio-status").textContent = "先在策略页生成并回测，已有记录也可以在上方选择。";
    } catch (error) { $("#studio-status").textContent = "策略列表读取失败，请重新打开此页。"; }
  }
  studioDateHint();
  await studioPoll();
  try {
    const options = await api.get("/api/studio/options");
    $("#studio-environment").textContent = options.ready ? `${options.universe} · ${options.backend} · 实际回测按上方日期执行` : options.message;
  } catch (error) { $("#studio-environment").textContent = "运行前自动检查行情与 AI 连接。"; }
}
RENDERERS.studio = studioRender;
RENDERERS.optimize = studioRender;

let studioDataJob = localStorage.getItem("qf-studio-data-job") || "";
let studioDataTimer = null;
async function studioDataPoll() {
  clearTimeout(studioDataTimer);
  if (currentPanel !== "data") return;
  try {
    const status = await api.get("/api/studio/data/status");
    if (currentPanel !== "data") return;
    if (status.job) {studioDataJob = status.job.job_id; localStorage.setItem("qf-studio-data-job", studioDataJob);}
    const info = status.data;
    if (["cancelled","interrupted"].includes(status.job?.status)) info.message = "整理已停止，旧数据仍保留";
    if (status.job?.status === "error") info.message = "本次整理失败，未切换数据";
    $("#simple-data-progress").value = info.total ? Math.min(99,100*info.current/info.total) : 0;
    if (info.state === "done") $("#simple-data-progress").value = 100;
    $("#simple-data-progress-label").textContent = `${info.message}${info.total ? ` · ${info.current}/${info.total} 个数据请求 · ${info.pool_size} 只股票` : ""}`;
  } catch (_) { $("#simple-data-progress-label").textContent = "数据进度暂不可用，正在重连…"; }
  if (!studioDataJob) return;
  try {
    const { job } = await api.get(`/api/jobs/${studioDataJob}`);
    if (currentPanel !== "data") return;
    const busy = ["pending", "running", "cancel_requested"].includes(job.status);
    $("#simple-data-check").disabled = busy;
    $("#simple-data-refresh").disabled = busy;
    $("#simple-data-start").disabled = $("#simple-data-end").disabled = busy;
    $("#simple-data-stop").hidden = !busy;
    $("#simple-data-result").textContent = busy
      ? (job.status === "cancel_requested" ? "正在停止更新…" : "正在处理历史行情；首次更新可能较久，可以离开此页。")
      : job.status === "done" ? "数据已保存，回测前将检查完整性与公司行动。"
      : job.status === "cancelled" ? "已停止，原有数据仍可使用。"
      : `这次处理未完成：${job.error || "请查看日志"}。原有数据仍保留。`;
    if (busy) studioDataTimer = setTimeout(studioDataPoll, 2000);
  } catch (error) {
    if (currentPanel === "data") studioDataTimer = setTimeout(studioDataPoll, 4000);
  }
}

RENDERERS.data = async () => {
  const root = $("#panel-data");
  root.innerHTML = `<div class="studio-shell"><p class="studio-eyebrow">历史行情</p><h1>数据</h1>
    <p class="studio-intro">整理全市场 A 股日频数据，包含沪深北交易所历史上市和退市股票。</p>
    <div class="studio-composer"><div class="studio-actions"><label>回测开始 <input type="date" id="simple-data-start" value="2024-01-01" /></label><label>回测结束 <input type="date" id="simple-data-end" value="2026-01-31" /></label></div><p class="muted">预计 3–4 GB；含额外一年预热约 4–6 GB，建议预留 15 GB。完整下载需较长时间，可离开此页，支持停止。</p><p id="simple-data-status">正在读取数据状态…</p>
      <div class="studio-actions"><button type="button" class="btn" id="simple-data-check">检查数据</button>
        <button type="button" class="btn btn-primary" id="simple-data-refresh">更新行情</button>
        <button type="button" class="btn" id="simple-data-stop" hidden>停止更新</button></div>
      <label id="simple-data-progress-label" for="simple-data-progress">正在读取整理进度…</label><progress id="simple-data-progress" max="100" value="0"></progress><p id="simple-data-result" role="status" aria-live="polite"></p></div>
      <p class="muted">更新完成后自动使用新数据；正在运行的策略保持原来的数据版本。</p></div>`;
  async function submit(operation) {
    $("#simple-data-check").disabled = true;
    $("#simple-data-refresh").disabled = true;
    try {
      const result = await api.post(`/api/studio/data/${operation}`, operation === "refresh" ? {start:$("#simple-data-start").value,end:$("#simple-data-end").value} : undefined);
      studioDataJob = result.job_id;
      localStorage.setItem("qf-studio-data-job", studioDataJob);
      await studioDataPoll();
    } catch (error) {
      $("#simple-data-result").textContent = error.message.replace(/^\d+ · /, "");
      $("#simple-data-check").disabled = false;
      $("#simple-data-refresh").disabled = false;
    }
  }
  $("#simple-data-check").onclick = () => submit("check");
  $("#simple-data-refresh").onclick = () => submit("refresh");
  $("#simple-data-stop").onclick = async () => {
    try { await api.post(`/api/jobs/${studioDataJob}/cancel`); await studioDataPoll(); }
    catch (error) { $("#simple-data-result").textContent = "停止请求未送达，请重试。"; }
  };
  await studioDataPoll();
  try {
    const options = await api.get("/api/studio/options");
    $("#simple-data-status").textContent = options.ready ? `${options.universe} · ${options.period}` : "点击检查数据或更新行情，系统会自动处理。";
  } catch (error) { $("#simple-data-status").textContent = "暂时无法读取数据状态，可以重新检查。"; }
};

RENDERERS.reports = async () => {
  const root = $("#panel-reports");
  root.innerHTML = '<div class="studio-shell"><h1>回测结果</h1><div id="studio-history">正在加载…</div></div>';
  try {
    const { jobs: history } = await api.get("/api/jobs");
    const runs = history.filter(job => job.name === "studio" && job.status === "done")
      .sort((a, b) => String(b.finished_at).localeCompare(String(a.finished_at)));
    const box = $("#studio-history");
    box.innerHTML = runs.length ? "" : '<p class="muted">完成第一次回测后，结果会保存在这里。</p>';
    for (const job of runs.slice(0, 50)) {
      const button = el("button", { type: "button", className: "btn", textContent: `查看回测 · ${fmtDateTime(job.finished_at)}` });
      button.onclick = () => {
        studioJobId = job.job_id;
        localStorage.setItem("qf-studio-job", studioJobId);
        navigatePanel("studio");
      };
      box.append(el("p", {}, button));
    }
  } catch (error) { $("#studio-history").textContent = "结果暂时加载失败，请重新打开此页。"; }
};
