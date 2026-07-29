# QuantFactory

> AI-first 量化策略工厂：给定股票池 → AI 自动生成策略 → 严格过拟合防控 → 聚宽风格报告 → 本地模拟盘。

## 状态

**P0.1 基建阶段进行中**。详见 [`docs/PLAN.md`](docs/PLAN.md)。

## 架构

- **回测引擎**：Qlib (pyqlib 0.9.7) — 微软开源，AI-first
- **AI 生成**：多模型切换（OpenAI / Anthropic / DeepSeek / Qwen）
- **过拟合防控**：6 道防线（三段切分 + Walk-forward + CPCV + Holm + 容量 + 参数平原）
- **数据**：Tushare Pro（2100 积分档）→ Parquet → Qlib bin
- **报告**：Plotly + HTML（聚宽风格）

详见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) 和 [`docs/PLAN.md`](docs/PLAN.md)。

## 快速开始

### 1. 创建环境

```bash
conda create -n quant_factory python=3.11 -y
conda activate quant_factory
pip install -r requirements.txt
```

### 2. 配置密钥

```bash
cp .env.example .env
# 编辑 .env，至少填入 TUSHARE_TOKEN
```

### 3. 验证

```bash
python -c "import qlib, tushare, pandas, numpy, optuna, plotly; print('all deps OK')"
```

## 项目结构

```
src/
├── data_layer/        # Tushare 拉数 + 转 Qlib bin
├── strategy_factory/  # AI 策略生成（核心）
├── backtest/          # Qlib 回测 + 交易成本
├── optimization/      # 参数寻优 + AI 代码迭代
├── anti_overfit/      # 6 道过拟合防线
├── evaluation/        # 指标 + 报告
├── simulation/        # 模拟盘
├── orchestration/     # 流程编排
└── utils/             # 工具

cli/                   # 命令行入口
configs/               # YAML 配置
data/                  # 数据（不提交）
reports/               # 报告输出（不提交）
tests/                 # 测试
docs/                  # 文档
```

## 路线图

详见 [`docs/PLAN.md`](docs/PLAN.md) 的 30 个子阶段。当前在 P0.1。

## 许可证

MIT
