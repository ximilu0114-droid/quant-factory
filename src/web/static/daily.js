// Daily paper tracking stays inside the existing workbench and its local API.
const DAILY_STATUS = {
  NOT_CONFIGURED: "尚未启用", PAUSED: "已暂停", WAITING: "等待 09:00 更新",
  RUNNING: "正在更新", READY: "今日操作已就绪", BLOCKED: "今日操作未生成",
  MARKET_CLOSED: "今日休市", MISSED: "已错过今日盘前时段",
  INTERRUPTED: "上次更新已中断",
};
const DAILY_ACTION = { BUY: "买入", SELL: "卖出", HOLD: "持有", NO_REBALANCE: "不调仓" };
let dailyState = null;

function dailyActions(plan) {
  if (!plan.rows.length) return `<div class="daily-empty"><i class="ph ph-coffee"></i><h3>${plan.strategy_action === "NO_REBALANCE" ? "今日不调仓" : "今日保持空仓"}</h3><p>策略没有生成买卖订单。</p></div>`;
  return `<div class="table-wrap"><table class="daily-table"><thead><tr><th>证券</th><th>今日操作</th><th>当前模拟持仓</th><th>理论买卖股数</th><th>目标仓位</th><th>成交价格</th></tr></thead><tbody>${plan.rows.map(row => `<tr>
    <td class="mono">${esc(row.code)}</td><td><span class="daily-action daily-${esc(row.action.toLowerCase())}">${esc(DAILY_ACTION[row.action] || row.action)}</span></td>
    <td>${fmtMoney(row.current_shares)} 股</td><td>${row.desired_shares ? fmtMoney(row.desired_shares) + " 股" : "—"}</td>
    <td>${fmtPct(row.target_weight)}</td><td class="muted">${row.desired_shares ? "开盘后确定" : "—"}</td></tr>`).join("")}</tbody></table></div>`;
}

function dailyHistory(history) {
  if (!history.length) return `<p class="muted">首份操作清单生成后，这里会保存每日计划和后续回放。</p>`;
  return history.map(item => `<details class="daily-history"><summary><span>${esc(item.session)}</span><span>${item.replay ? "已回放" : "等待成交日数据"}</span></summary>
    <p class="muted">信号日期 ${esc(item.plan.signal_session)} · 生成于 ${esc(fmtDateTime(item.plan.generated_at))}</p>${dailyActions(item.plan)}
    ${item.replay ? `<h4>模拟成交与拒单</h4><div class="table-wrap"><table class="daily-table"><thead><tr><th>证券</th><th>方向</th><th>申请 / 成交股数</th><th>成交价</th><th>结果</th><th>说明</th></tr></thead><tbody>${item.replay.orders.map(order => `<tr><td>${esc(order.code)}</td><td>${order.side === "buy" ? "买入" : "卖出"}</td><td>${fmtMoney(order.desired_shares)} / ${fmtMoney(order.dealt_shares)}</td><td>${order.dealt_shares ? fmtNum(order.price) : "—"}</td><td>${esc(({filled:"已成交",partial:"部分成交",rejected:"拒单"})[order.status] || order.status)}</td><td>${esc(order.reason || "—")}</td></tr>`).join("") || '<tr><td colspan="6">当日无订单</td></tr>'}</tbody></table></div>
    <p class="muted">当日交易费用合计 ¥${fmtNum(item.replay.trades.reduce((sum, trade) => sum + (trade.total_cost || 0), 0))} · 回放后账户净值 ¥${fmtMoney(item.replay.nav)}</p>` : ""}
    </details>`).join("");
}

function renderDailyState(state) {
  dailyState = state;
  const config = state.configuration;
  $("#daily-date").textContent = state.today;
  $("#daily-status").textContent = DAILY_STATUS[state.status] || state.status;
  $("#daily-status").className = `daily-status ${state.status === "READY" ? "ready" : state.status === "BLOCKED" ? "blocked" : ""}`;
  $("#daily-message").textContent = state.message || (state.status === "NOT_CONFIGURED"
    ? "选择一个已回测的策略，开始每天跟踪。" : state.status === "WAITING"
    ? "将在北京时间 09:00 检查交易日历并更新。" : state.status === "RUNNING"
    ? "正在更新数据或计算，请稍候。完成后本页自动刷新。" : "");
  $("#daily-run").disabled = !config?.enabled || state.status === "RUNNING";
  $("#daily-pause").disabled = !config || state.status === "RUNNING";
  $("#daily-pause").textContent = config?.enabled ? "暂停跟踪" : "恢复跟踪";
  $("#daily-configured").innerHTML = config ? `<strong>${esc(config.display_name)}</strong><p class="muted">从 ${esc(config.run_config.start)} 起连续模拟 · 初始资金 ¥${fmtMoney(config.run_config.cash)} · ${config.run_config.codes.length} 只证券</p><p class="muted">每日跟踪沿用这次回测的参数、股票池和费用；持仓为该策略从起点连续模拟的持仓。</p>` : '<p class="muted">未选择跟踪策略</p>';
  const plan = state.today_plan;
  $("#daily-today").innerHTML = plan && plan.execution_session === state.today ? `
    <div class="daily-plan-head"><div><h2>今日操作清单</h2><p class="muted">根据 ${esc(plan.signal_session)} 收盘数据 · ${esc(fmtDateTime(plan.generated_at))} 生成</p></div><span class="tag">模拟观察 · DEMO</span></div>
    <div class="daily-stats"><div><span>模拟账户净值</span><strong>¥${fmtMoney(plan.nav)}</strong></div><div><span>模拟可用现金</span><strong>¥${fmtMoney(plan.cash)}</strong></div><div><span>今日理论订单</span><strong>${plan.rows.filter(row => row.desired_shares > 0).length} 笔</strong></div></div>
    ${dailyActions(plan)}<p class="daily-footnote">股数为理论订单。实际模拟成交需在下一次数据更新后核对涨跌停、停牌、T+1、成交量和交易成本。</p>`
    : `<div class="daily-empty"><i class="ph ${state.status === "BLOCKED" ? "ph-warning-circle" : "ph-sun-horizon"}"></i><h2>${esc(DAILY_STATUS[state.status] || state.status)}</h2><p>${esc(state.message || "今日操作清单将在完成数据更新和策略计算后显示。")}</p></div>`;
  const expanded = new Set($$("#daily-history details[open]").map(item => item.querySelector("summary span").textContent));
  $("#daily-history").innerHTML = dailyHistory(state.history);
  $$("#daily-history details").forEach(item => { item.open = expanded.has(item.querySelector("summary span").textContent); });
}

async function refreshDailyState() {
  if (currentPanel !== "daily" || !$("#daily-status")) return;
  try { renderDailyState(await api.get("/api/daily")); }
  catch (error) { $("#daily-message").textContent = `更新失败：${error.message}`; }
}

RENDERERS.daily = async function () {
  const root = $("#panel-daily");
  root.innerHTML = `
    <div class="daily-heading"><div><p class="daily-eyebrow">每日模拟盘 · <span id="daily-date">—</span></p><h1 class="page-title">每日操作</h1><p class="page-sub">交易日 09:00，从昨日收盘到今日行动。</p></div><button class="btn" id="daily-refresh"><i class="ph ph-arrow-clockwise"></i> 刷新</button></div>
    <div class="daily-statusbar"><span id="daily-status" class="daily-status">正在读取</span><span id="daily-message" role="status"></span></div>
    <div class="card daily-today" id="daily-today"><p class="muted">加载今日操作…</p></div>
    <div class="daily-bottom-grid">
      <section class="card"><div class="card-title">跟踪设置</div><div id="daily-configured"></div>
        <div class="daily-controls"><button class="btn btn-primary" id="daily-run" data-mutation disabled>立即检查与回放</button><button class="btn" id="daily-pause" data-mutation disabled>暂停跟踪</button></div>
        <hr class="daily-divider"><label class="daily-label" for="daily-source">从已有回测启用跟踪</label><select id="daily-source"><option value="">正在读取回测结果…</option></select>
        <div id="daily-source-detail" class="daily-source-detail muted"></div><button class="btn btn-primary" id="daily-enable" data-mutation disabled>启用所选策略</button>
        <p class="daily-footnote">自动更新需要本机 Web 服务保持运行、电脑保持唤醒。09:00 开始更新，完成后在工作台显示；不会发送桌面通知。开盘后不补造盘前计划。</p>
        <div id="daily-error" role="alert"></div>
      </section>
      <section class="card"><div class="card-title">历史计划与回放</div><p class="muted">下一交易日更新时核对前一日成交。清单留档后保持不变。</p><div id="daily-history"></div></section>
    </div><details class="card daily-log-card"><summary>运行记录</summary><div id="daily-log" class="log-box"></div></details>`;
  $("#daily-refresh").onclick = refreshDailyState;
  const errorBox = $("#daily-error");
  try {
    const [state, choices] = await Promise.all([api.get("/api/daily"), api.get("/api/daily/options")]);
    if (currentPanel !== "daily") return;
    renderDailyState(state);
    const select = $("#daily-source");
    select.innerHTML = `<option value="">${choices.reports.length ? "请选择已回测的策略" : "暂无绑定不可变策略的回测结果"}</option>`;
    for (const report of choices.reports) select.append(el("option", {value:report.report_id, textContent:`${report.display_name || "策略"} · ${report.start} 至 ${report.end} · ¥${fmtMoney(report.cash)}`}));
    select.onchange = () => {
      const source = choices.reports.find(report => report.report_id === select.value);
      $("#daily-enable").disabled = !source;
      $("#daily-source-detail").innerHTML = source ? `<p>${source.n_stocks} 只证券 · 初始资金 ¥${fmtMoney(source.cash)}</p><p>佣金万${fmtNum(source.cost_config.commission_rate * 10000)}，最低 ¥${fmtNum(source.cost_config.commission_min)}；滑点 ${fmtPct(source.cost_config.slippage_rate)}。</p><p>印花税：${source.cost_config.stamp_tax_mode === "historical" ? "按历史税率" : fmtPct(source.cost_config.stamp_tax_rate)} · 成交量参与率 ${fmtPct(source.cost_config.volume_participation)}</p>` : "";
    };
    $("#daily-enable").onclick = async () => {
      const button = $("#daily-enable"); button.disabled = true; errorBox.textContent = "正在核验策略与原回测数据…";
      try { renderDailyState(await api.put("/api/daily/configuration", {report_id:select.value, enabled:true})); errorBox.textContent = "已启用。交易日 09:00 自动更新，也可点击立即检查与回放。"; }
      catch (error) { errorBox.textContent = error.message; }
      finally { button.disabled = !select.value; }
    };
    $("#daily-pause").onclick = async () => {
      try { renderDailyState(await api.put("/api/daily/configuration", {enabled:!dailyState.configuration.enabled})); errorBox.textContent = ""; }
      catch (error) { errorBox.textContent = error.message; }
    };
    $("#daily-run").onclick = async () => {
      $("#daily-run").disabled = true;
      $(".daily-log-card").open = true;
      await runJob({title:"每日操作检查与回放", start:() => api.post("/api/daily/run", {}), panel:"daily", logEl:$("#daily-log"), onDone:refreshDailyState});
      await refreshDailyState();
    };
  } catch (error) { errorBox.textContent = `加载失败：${error.message}`; }
};

setInterval(refreshDailyState, 15000);
if (currentPanel === "daily") RENDERERS.daily().finally(() => applyReadOnlyBoundary($("#panel-daily"), "daily"));
