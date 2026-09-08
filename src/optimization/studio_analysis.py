"""Training-only descriptive diagnostics and a bounded AI revision proposal."""

from __future__ import annotations

import ast
import json

from pydantic import BaseModel, ConfigDict, Field

from src.strategy_factory.llm_client import create_client
from src.utils.redaction import redact_secrets


class RevisionAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    diagnosis: str = Field(min_length=1, max_length=4000)
    counterargument: str = Field(min_length=1, max_length=2000)
    proposed_change: str = Field(min_length=1, max_length=2000)


def training_diagnostics(daily, metrics: dict) -> dict:
    """Describe the supplied replay only; no external data or inferred causal effects."""
    nav = daily["nav"].astype(float)
    returns = nav.pct_change().dropna()
    monthly = (1 + returns).groupby(returns.index.to_period("M")).prod() - 1
    drawdown = nav / nav.cummax() - 1
    trough = drawdown.idxmin()
    peak = nav.loc[:trough].idxmax()
    costs = sum(
        float(metrics.get(key, 0) or 0)
        for key in ("total_commission", "total_stamp_tax", "total_transfer_fee")
    )
    return {
        "scope": "TRAINING_REPLAY_ONLY",
        "monthly_returns": {str(month): float(value) for month, value in monthly.items()},
        "drawdown_window": {
            "peak": str(peak),
            "trough": str(trough),
            "drawdown": float(drawdown.min()),
        },
        "cash_fraction_mean": float((daily["cash"] / nav).mean()),
        "holdings_mean": float(daily["n_holdings"].mean()),
        "explicit_fees": costs,
        "fees_over_start_nav": costs / float(nav.iloc[0]),
        "fills_per_session": float(metrics.get("n_trades", 0)) / len(nav),
        "note": "月收益按相邻收盘净值复利；费用为佣金、印花税、过户费，滑点已反映在成交价。描述性对照不能证明因果归因；没有行业基准数据，不计算行业超额贡献。",
    }


def analyze_training(artifact, training: dict, *, backend: str, mode: str) -> dict:
    """One analyst call per revision, restricted to explicitly selected training fields."""
    metrics = {key: value for key, value in training["metrics"].items() if key != "win_rate"}
    if "win_rate" in training["metrics"]:
        metrics["positive_session_ratio_not_trade_win_rate"] = training["metrics"]["win_rate"]
    evidence = {"metrics": metrics, "diagnostics": training.get("diagnostics", {})}
    prompt = (
        "对以下策略做训练期交叉归因分析：对照月度收益、回撤时段、费用、交易频率和仓位，"
        "区分数据支持的观察与猜测。再从反方角度检验是否偶然或过拟合。"
        "只提出一项可回测的简洁改动，不承诺收益，不捏造行业贡献或逐笔胜率。"
        "上涨日占比不能推导逐笔胜率、盈亏比或单笔优势。没有基准不能声称 alpha 或 beta。"
        "费用除以期初净值是费用占初始资金比例，不能换算为净收益被侵蚀的百分点，"
        "也不能推算扣除某个月后的年化指标。所有原因解释必须写为待回测验证的假设。"
        f"优化方式：{mode}。参数模式只调整数值常量或调仓/选股数量，保持代码结构不变；"
        "逻辑模式可修改信号逻辑。不要改变交易成本、股票池、样本区间或成交规则。\n"
        f"策略代码：\n{artifact.code}\n训练证据：{json.dumps(evidence, ensure_ascii=False, allow_nan=False)}\n"
        "仅返回 JSON 对象，三个字符串字段：diagnosis、counterargument、proposed_change。"
    )
    response = create_client(backend).chat(
        prompt,
        system="你是审慎的量化研究员。只分析所给训练数据，输出可核查的简短中文报告。",
        max_tokens=8192,
        json_mode=True,
    )
    text = response.content.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    analysis = RevisionAnalysis.model_validate_json(text).model_dump()
    return {key: redact_secrets(value) for key, value in analysis.items()}


def require_parameter_only(previous, candidate) -> None:
    """Reject structural code changes when the owner selected numeric parameter revision."""

    class NormalizeNumbers(ast.NodeTransformer):
        def visit_Constant(self, node):
            if type(node.value) in (int, float):
                return ast.Constant(value=0)
            return node

    def shape(code):
        return ast.dump(NormalizeNumbers().visit(ast.parse(code)), include_attributes=False)

    if previous.form != candidate.form or shape(previous.code) != shape(candidate.code):
        raise ValueError("本轮选择了参数优化，但 AI 改动了代码逻辑；该轮已拒绝。")
    before, after = previous.contract.to_dict(), candidate.contract.to_dict()
    for field in (
        "selection_count",
        "rebalance_every_sessions",
        "max_signal_lookback_sessions",
        "max_holding_sessions",
    ):
        before.pop(field, None)
        after.pop(field, None)
    if before != after:
        raise ValueError("参数优化不得更换数据字段或执行约定。")
