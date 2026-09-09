// Read-only, verified strategy source. Render code as text, never as HTML.
async function studioShowCode(jobId, artifactHash = "") {
  let dialog = document.getElementById("strategy-code-dialog");
  if (!dialog) {
    dialog = document.createElement("dialog");
    dialog.id = "strategy-code-dialog";
    dialog.innerHTML = '<div class="studio-actions"><h2 id="strategy-code-title">策略代码</h2><button class="btn" id="strategy-code-close">关闭</button></div><label>代码版本 <select id="strategy-code-version"></select></label><p id="strategy-code-context" class="muted"></p><p id="strategy-code-compatibility" class="muted"></p><div class="studio-actions"><button class="btn" id="strategy-code-copy">复制代码</button><button class="btn" id="strategy-code-download">下载代码</button></div><pre id="strategy-code-content" tabindex="0"></pre><p id="strategy-code-status" role="status"></p>';
    document.body.append(dialog);
    document.getElementById("strategy-code-close").onclick = () => dialog.close();
  }
  dialog.dataset.request = `${jobId}:${artifactHash}`;
  const request = dialog.dataset.request;
  if (!dialog.open) dialog.showModal();
  $("#strategy-code-content").textContent = "正在读取并校验代码…";
  $("#strategy-code-status").textContent = "";
  $("#strategy-code-copy").disabled = $("#strategy-code-download").disabled = true;
  try {
    const data = await api.get(`/api/studio/code/${jobId}${artifactHash ? "?artifact_hash=" + encodeURIComponent(artifactHash) : ""}`);
    if (dialog.dataset.request !== request) return;
    $("#strategy-code-title").textContent = data.name;
    $("#strategy-code-content").textContent = data.code;
    $("#strategy-code-compatibility").textContent = data.compatibility;
    $("#strategy-code-context").textContent = `形式：${data.form} · 选股数量：${data.contract.selection_count} · 每 ${data.contract.rebalance_every_sessions} 个交易日调仓 · 版本 ${data.artifact_hash.slice(0,12)}`;
    const select = $("#strategy-code-version");
    select.replaceChildren();
    const versions = data.versions.length ? data.versions : [{round:0, artifact_hash:data.artifact_hash}];
    versions.forEach(version => select.append(el("option", {value:version.artifact_hash, textContent:`第 ${version.round} 轮 · ${version.artifact_hash.slice(0,12)}`})));
    select.value = data.artifact_hash;
    select.onchange = () => studioShowCode(jobId, select.value);
    $("#strategy-code-copy").disabled = $("#strategy-code-download").disabled = false;
    $("#strategy-code-copy").onclick = async () => {
      try { await navigator.clipboard.writeText(data.code); $("#strategy-code-status").textContent = "已复制"; }
      catch (_) { $("#strategy-code-status").textContent = "无法自动复制，请选中代码手动复制。"; }
    };
    $("#strategy-code-download").onclick = () => {
      const text = `# QuantFactory strategy; not a JoinQuant script\n# Execution contract: ${JSON.stringify(data.contract)}\n\n${data.code}`;
      const url = URL.createObjectURL(new Blob([text], {type:"text/plain;charset=utf-8"}));
      const a = document.createElement("a");
      a.href = url; a.download = `strategy-${data.artifact_hash.slice(0,12)}.${data.form === "expr" ? "txt" : "py"}`;
      a.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
    };
  } catch (error) {
    if (dialog.dataset.request === request) $("#strategy-code-content").textContent = error.message;
  }
}
