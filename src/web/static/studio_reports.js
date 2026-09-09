// Recent reports by named strategy. Numeric evidence comes from the server replay records.
let reportRequest = 0;
function reportTable(rows, columns) {
  if (!rows.length) return '<p class="muted">没有记录。</p>';
  return `<div class="report-table-wrap"><table class="report-table"><thead><tr>${columns.map(([key,label])=>`<th>${esc(label)}</th>`).join("")}</tr></thead><tbody>${rows.map(row=>`<tr>${columns.map(([key])=>`<td>${esc(typeof row[key] === "number" ? row[key].toLocaleString(undefined,{maximumFractionDigits:4}) : row[key] ?? "—")}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}
function reportStats(metrics, extra = false) {
  const definitions = [["total_return","策略收益",true],["benchmark_return","基准收益",true],["excess_return","累计超额",true],["annual_return","年化收益",true],["max_drawdown","最大回撤",true],["sharpe","夏普比率"],["calmar","卡玛比率"],["volatility","年化波动",true],["information_ratio","信息比率"],["alpha","Alpha（年化）",true],["beta","Beta"],["win_rate","上涨日占比",true],["turnover","年化换手率",true],["n_trades","成交笔数"],["max_consecutive_loss","最长连续亏损日"]];
  return `<div class="report-stat-grid">${(extra ? definitions.slice(6) : definitions.slice(0,6)).map(([key,label,percent])=>`<div><span>${label}</span><strong>${metrics[key] == null ? "—" : percent ? fmtPct(metrics[key]) : Number(metrics[key]).toLocaleString(undefined,{maximumFractionDigits:2})}</strong></div>`).join("")}</div>`;
}
async function renderDetailedReport(strategyId, reportId) {
  const request = ++reportRequest;
  const box = $("#strategy-report-detail");
  box.innerHTML = '<p class="muted">正在核对净值和同日基准，首次打开可能需要一些时间…</p>';
  try {
    const report = await api.get(`/api/studio/reports/${strategyId}/${reportId}`);
    if (request !== reportRequest || currentPanel !== "reports") return;
    const c = report.curves;
    box.innerHTML = `<h2>${esc(report.label)} · ${esc(c.dates[0])} — ${esc(c.dates.at(-1))}</h2>${reportStats(report.metrics)}
      ${report.benchmark_error ? `<p class="studio-notice">${esc(report.benchmark_error)}</p>` : ""}
      <div id="report-return-chart" class="report-chart" aria-label="策略、基准和超额收益曲线"></div>
      <div id="report-drawdown-chart" class="report-chart report-drawdown" aria-label="回撤曲线"></div>
      <h3>风险与交易指标</h3>${reportStats(report.metrics, true)}<p class="muted">${esc(report.conventions)}</p>
      <details class="studio-round"><summary>成交记录（最近100笔）</summary>${reportTable(report.trades,[["date","日期"],["code","股票"],["side","方向"],["shares","股数"],["price","成交价"],["commission","佣金"],["stamp_tax","印花税"]])}</details>
      <details class="studio-round"><summary>每日净值与仓位</summary>${reportTable(report.daily,[["date","日期"],["nav","总资产"],["cash","现金"],["position_value","持仓市值"],["n_holdings","持仓数"]])}</details>`;
    if (!window.Plotly) throw new Error("图表组件加载失败，请刷新页面");
    const traces = [["策略收益",c.strategy,"#f6ad55"],[report.benchmark_name,c.benchmark,"#66d6bb"],["累计超额（百分点）",c.excess,"#77aaff"]].filter(([,values])=>values).map(([name,values,color])=>({name,x:c.dates,y:values.map(x=>x*100),type:"scatter",mode:"lines",line:{color,width:2},hovertemplate:"%{y:.2f}%<extra>%{fullData.name}</extra>"}));
    const layout = {paper_bgcolor:"#09141f",plot_bgcolor:"#09141f",font:{color:"#b9c8d5"},margin:{t:48,r:24,b:32,l:62},hovermode:"x unified",legend:{orientation:"h",y:1.15},xaxis:{type:"date",gridcolor:"#253443",rangeslider:{visible:true,thickness:.12},rangeselector:{buttons:[{count:1,label:"1个月",step:"month",stepmode:"backward"},{count:3,label:"3个月",step:"month",stepmode:"backward"},{step:"all",label:"全部"}],bgcolor:"#253443",activecolor:"#466675"}},yaxis:{ticksuffix:"%",gridcolor:"#253443",zerolinecolor:"#466675"}};
    await Plotly.newPlot("report-return-chart",traces,layout,{responsive:true,displaylogo:false,modeBarButtonsToRemove:["toImage"]});
    await Plotly.newPlot("report-drawdown-chart",[{x:c.dates,y:c.drawdown.map(x=>x*100),name:"回撤",fill:"tozeroy",line:{color:"#f1848c",width:1.5},hovertemplate:"%{x}<br>回撤 %{y:.2f}%<extra></extra>"}],{...layout,height:245,title:{text:"回撤",x:.05},showlegend:false,xaxis:{type:"date",gridcolor:"#253443"},yaxis:{...layout.yaxis,rangemode:"tozero"}},{responsive:true,displaylogo:false});
  } catch (error) {
    if (request === reportRequest && currentPanel === "reports") box.innerHTML = `<p class="studio-notice">${esc(error.message)}</p><button type="button" class="btn" id="report-retry">重新加载</button>`;
    $("#report-retry")?.addEventListener("click",()=>renderDetailedReport(strategyId,reportId));
  }
}
RENDERERS.reports = async () => {
  ++reportRequest;
  const root = $("#panel-reports");
  root.innerHTML = '<div class="studio-shell report-shell"><h1>策略回测报告</h1><p class="muted">按策略归类，每个策略展示最近三次回测。试验审计记录独立保留。</p><div id="strategy-report-list">正在读取策略…</div><div id="strategy-report-detail"></div></div>';
  try {
    const {strategies} = await api.get("/api/studio/strategies");
    if (currentPanel !== "reports") return;
    const list = $("#strategy-report-list");
    if (!strategies.length) {list.innerHTML = '<p>完成一次策略回测后，报告会出现在这里。</p>'; return;}
    list.innerHTML = '<div id="report-strategy-buttons" class="studio-actions"></div><div id="report-version-picker"></div>';
    function select(group) {
      window.studioReportStrategy = group.strategy_id;
      $$("#report-strategy-buttons button").forEach(button=>button.classList.toggle("btn-primary",button.dataset.strategyId===group.strategy_id));
      const versions = $("#report-version-picker");
      versions.innerHTML = `<div class="report-name-row"><label>策略名称 <input id="report-strategy-name" maxlength="80" value="${esc(group.name)}" /></label><button type="button" class="btn" id="report-rename">保存名称</button><span id="report-rename-status" role="status"></span></div><div class="studio-actions"><button type="button" class="btn" id="report-code">查看策略代码</button><button type="button" class="btn" id="report-open-optimize">重新回测 / AI 优化</button></div><div id="report-version-buttons" class="studio-actions"></div>`;
      $("#report-code").onclick = () => studioShowCode(group.job_id);
      $("#report-open-optimize").onclick = () => {studioJobId = group.job_id; localStorage.setItem("qf-studio-job",group.job_id); navigatePanel("optimize");};
      $("#report-rename").onclick = async () => {
        try {
          await api.post("/api/studio/strategies/rename",{strategy_id:group.strategy_id,name:$("#report-strategy-name").value});
          $("#report-rename-status").textContent="已保存";
          group.name=$("#report-strategy-name").value;
          $$("#report-strategy-buttons button").find(b=>b.dataset.strategyId===group.strategy_id).textContent=group.name;
        } catch (error) {$("#report-rename-status").textContent=error.message;}
      };
      for (const [index,report] of group.reports.entries()) {
        const button=el("button",{type:"button",className:"btn",textContent:`${index===0?"最近一次":"第"+(index+1)+"次"} · ${report.label} · ${String(report.metrics.start_date).slice(0,10)}—${String(report.metrics.end_date).slice(0,10)}`});
        button.onclick=()=>{
          $$("#report-version-buttons button").forEach(b=>b.classList.remove("btn-primary"));
          button.classList.add("btn-primary");
          $("#report-code").onclick = () => studioShowCode(report.job_id,report.artifact_hash || "");
          renderDetailedReport(group.strategy_id,report.report_id);
        };
        $("#report-version-buttons").append(button);
        if(index===0) button.click();
      }
      if(!group.reports.length) $("#strategy-report-detail").innerHTML='<p>此策略暂无可读取的详细报告。</p>';
    }
    for(const group of strategies) {
      const button=el("button",{type:"button",className:"btn",textContent:group.name});
      button.dataset.strategyId=group.strategy_id;
      button.onclick=()=>select(group);
      $("#report-strategy-buttons").append(button);
    }
    select(strategies.find(group=>group.strategy_id===window.studioReportStrategy)||strategies[0]);
  } catch(error) {$("#strategy-report-list").textContent=error.message;}
};
