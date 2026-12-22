# QuantFactory

QuantFactory 是一个在本机运行的 A 股策略研究工具。可以用 Python 写策略，也可以让模型按选股条件生成代码，再用日线行情回测、调参。程序不接券商。

策略在收盘后选股，下一个交易日开盘时才撮合。假如周五收盘出了买入信号，周一开盘又恰好涨停，这笔买单就会被拒绝。打开 `orders.csv`，能在 `reason` 一栏查到 `open_limit_up`。

## 工作台预览

下图是新版界面的离线样板，和[当前的 Python 工作台](docs/assets/quantfactory-workbench.png)分开运行。在 [QuantFactory-Workbench.html](docs/prototypes/QuantFactory-Workbench.html) 文件页点 **Download raw file**，下载后用浏览器打开。样板使用合成行情，刷新后会重置。

在「策略管理」里把左下角的短均线从 5 日改成 10 日，其他参数不动，点「运行回测」。两次回测会列在一起。选中一行看逐笔成交，点「查看报告」看净值和回撤。

![策略管理中的回测记录和成交明细](docs/prototypes/strategy-management.png)

## 安装

需要 Git 和 Conda。`environment.yml` 会创建一个 Python 3.11 环境。

```bash
git clone https://github.com/ximilu0114-droid/quant-factory.git
cd quant-factory
conda env create -f environment.yml
conda activate quant_factory
python -m pip install -e .
```

内置策略不需要模型密钥。如果要用 AI 生成策略，启动前再执行 `python -m pip install -e ".[llm]"`。

```bash
python -m cli.web serve --open
```

浏览器会打开[本机工作台](http://127.0.0.1:8000)。在左侧「研究工具」里可以下载数据、管理股票池、回测策略和检查过拟合。要用「策略生成」，先去「设置」里填好 API Key。按 `Ctrl+C` 停止服务。

## 跑一次双均线回测

[双均线策略](src/strategy_factory/registry/baselines/double_ma.py)每天收盘后，选出 5 日均线高于 20 日均线的股票，按 `(MA5 - MA20) / MA20` 从大到小排，最多持有 5 只。每只的目标仓位是 20%，只选出 3 只就留 40% 现金。

直接用命令行就能跑，不用启动工作台。下面的命令都在项目根目录执行。如果另开了终端，记得先 `conda activate quant_factory`。

### 准备行情

仓库附带的[股票池](src/data_layer/resources/stock_pool.csv)只有 10 只股票，历史行情要从 Tushare 下载。名单是事后选的，用它回测有选股偏差。

这次只回测 2024 年，行情从 2023 年开始取。程序默认往前多读 365 个自然日，这样在回测第一天就能算出均线。

```bash
python -m cli.data publish-snapshot --plan-only \
  --snapshot-id dev-2023-2024 \
  --start 2023-01-02 --end 2024-12-31 \
  --pool src/data_layer/resources/stock_pool.csv \
  --tables all \
  --fields open,high,low,close,pre_close,volume,amount,adj_factor,up_limit,down_limit
```

`--plan-only` 只打印下载计划，不联网。按上面的名单和日期，应该能看到 `pool_size` 为 10，`request_count` 为 65。

在当前终端设置环境变量 `TUSHARE_TOKEN`，去掉第一行的 `--plan-only` 再执行一次。看到 `PUBLISHED` 就说明行情已保存为本地快照。以后改参数可以一直用这份快照，不用重复下载。

### 比较两组参数

默认情况下，遇到无法核实的分红送转，回测会停下来。这里用 `DEMO` 模式下的 `factor_receivable` 做近似处理，把估算出的权益记作应收款，不计入可用现金。

```bash
python -m cli.backtest run \
  --strategy double_ma --params short_window=5,long_window=20,top_n=5 \
  --pool src/data_layer/resources/stock_pool.csv \
  --data-snapshot dev-2023-2024 --corporate-actions factor_receivable \
  --start 2024-01-02 --end 2024-12-31 --html
```

回测完成后，程序会在 `reports/backtest/double_ma/` 下新建一个目录。终端会打印 `report.html` 的路径。报告里只列最近 50 笔成交，完整流水在同目录的 `trades.csv`。

把 `short_window=5` 改成 `short_window=10` 再跑一遍。先比较终端里打印的交易笔数和佣金，再打开两份报告看回撤。

如果看完这两份报告才决定用 10 日线，2024 年就已经参与了选参，不能再算样本外数据。QuantFactory 把[最终的样本外验证](docs/LOCKED_EVALUATOR.md)放在独立环境里做，策略生成和参数优化都读不到那段行情。

## 核对回测结果

和聚宽对账时，先找出持仓或现金第一次对不上的日期。对照当天的委托和成交明细，看看有没有买不到的股票、没卖完的仓位，或是两边算的税费不同。具体做法见[逐日对账](docs/PARITY.md)。

没有行情也可以运行 `python scripts/m2_gold_scenarios.py`。它用合成数据检查下一交易日开盘成交、T+1、涨跌停、停牌和最低佣金等规则。

[历史指数成分股](docs/INDEX_UNIVERSE_SEMANTICS.md) · [回测接口](docs/CORE_INTERFACE_V1.md) · [项目结构](docs/ARCHITECTURE.md) · [开发进度](docs/STAGE_STATUS.md) · [参与开发](CONTRIBUTING.md) · [安全问题](SECURITY.md) · [MIT 许可](LICENSE)
