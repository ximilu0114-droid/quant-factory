# =====================================================================
# 聚宽策略：双均线 —— 本地 double_ma.py + runner.py 的等价复现
# ---------------------------------------------------------------------
# 聚宽页面回测设置：
#   起始资金 1,000,000
#   回测区间 2024-01-02 ~ 2024-12-31
#   频率：每天
#
# 与本地组件的对应：
#   本地文件                     聚宽实现
#   double_ma.py (选股信号)      rebalance() 内的双均线 + top_n 选股
#   runner.py    (T+1 撮合)      run_daily(before_open)：昨收算信号、当日开盘成交
#   costs.py     (成本/滑点)     set_order_cost / set_slippage
#   a_share_rules.py(涨跌停/停牌) 聚宽回测引擎自动处理
#
# 复权说明：本地用 Tushare 不复权 close 算均线，故聚宽 fq=None（不复权）取数，
#           并 use_real_price=True 用真实价成交/结算，与本地保持一致。
#           （如希望改成前复权算均线，把下面 fq=None 与 use_real_price 改成 fq='pre'
#            即可，但那样会与本地产码结果不一致。）
# =====================================================================

import numpy as np
import pandas as pd


def initialize(context):
    # ---- 股票池（原 data/universe/stock_pool.csv；.SH→.XSHG, .SZ→.XSHE）----
    g.stocks = [
        '600519.XSHG',  # 贵州茅台
        '000858.XSHE',  # 五粮液
        '600276.XSHG',  # 恒瑞医药
        '603259.XSHG',  # 药明康德
        '300750.XSHE',  # 宁德时代
        '002415.XSHE',  # 海康威视
        '600036.XSHG',  # 招商银行
        '600030.XSHG',  # 中信证券
        '000333.XSHE',  # 美的集团
        '601012.XSHG',  # 隆基绿能
    ]

    # ---- 策略参数（同 double_ma.py 默认）----
    g.short_window = 5          # 短期均线
    g.long_window = 20          # 长期均线
    g.top_n = 5                 # 最多持有
    g.weight = 1.0 / g.top_n    # 等权 0.2
    g.trade_unit = 100          # 100 股一手

    # 只用回测区间内的数据算均线，复现本地 quote_df 截断：前 19 个交易日无信号
    g.start_date = '2024-01-02'

    # ---- 回测基础设置 ----
    set_benchmark('000300.XSHG')           # 基准（本地无基准概念，仅展示用）
    set_option('use_real_price', True)     # 真实价成交/结算（= 本地不复权 open/close）
    set_option('avoid_future_data', True)
    log.set_level('order', 'error')

    # 滑点 0.1%（单边）：买入 open*1.001，卖出 open*0.999（同 costs.py slippage_rate=0.001）
    # 注意 PriceRelatedSlippage 入参是"价差"：0.002=价差0.2% → 买单+0.1%、卖单-0.1%
    set_slippage(PriceRelatedSlippage(0.002))

    # 交易成本：佣金万1.5（最低5元，双边），卖出印花税千0.5（2024年，2023-08-28减半后）
    # 注：过户费聚宽按真实规则收（≈万0.1，与本地 transfer_fee_rate=0.00001 一致）
    set_order_cost(OrderCost(
        open_commission=0.00015,   # 买入佣金 万1.5
        close_commission=0.00015,  # 卖出佣金 万1.5
        close_tax=0.0005,          # 卖出印花税 千0.5
        min_commission=5.0,        # 最低佣金 5 元
    ), type='stock')

    # 成交量参与率上限 10%（同 costs.py volume_participation=0.10）
    set_option('order_volume_ratio', 0.1)

    # 日频开盘前调仓：
    # 本地 = "当日收盘信号 + 次日开盘成交"；
    # 聚宽 before_open = "用昨收数据算信号 + 当日开盘成交"，二者等价对齐。
    run_daily(rebalance, time='before_open')


def rebalance(context):
    # 1) 取不复权收盘价：最近若干交易日，截断到回测起点之后，且不含当天
    count = g.long_window + 10
    closes = history(count, unit='1d', field='close',
                     security_list=g.stocks, df=True,
                     skip_paused=False, fq=None)
    closes = closes[closes.index >= pd.Timestamp(g.start_date)]
    if len(closes) < g.long_window:
        return  # 数据不足（前 19 个交易日），无信号，不动 —— 同本地

    # 2) 计算双均线 + 当日信号（同 double_ma.py.generate_target）
    ma_short = closes.rolling(g.short_window).mean()
    ma_long = closes.rolling(g.long_window).mean()
    last_short = ma_short.iloc[-1]
    last_long = ma_long.iloc[-1]

    diff = (last_short - last_long) / last_long
    # 金叉状态 = ma_short > ma_long；按相对强度排序，取前 top_n
    valid = diff[last_short > last_long].dropna()
    if not valid.empty:
        top = valid.sort_values(ascending=False).head(g.top_n)
        target_stocks = list(top.index)
    else:
        target_stocks = []

    # 3) 目标股数（同 runner：target_shares = int(nav * weight / close)，向下取整到 100 股）
    total_value = context.portfolio.total_value
    target_shares = {}
    last_close = closes.iloc[-1]
    for s in target_stocks:
        c = last_close.get(s)
        if c is None or c <= 0 or np.isnan(c):
            continue
        ts = int(total_value * g.weight / c)
        ts = (ts // g.trade_unit) * g.trade_unit
        if ts > 0:
            target_shares[s] = ts

    # 4) 先卖后买（同 runner 顺序：先卖减仓/清仓，后买加仓）
    positions = context.portfolio.positions
    # 先卖：清掉不在目标池里的，或仓位超过目标的
    for s in list(positions.keys()):
        cur = positions[s].total_amount
        tgt = target_shares.get(s, 0)
        if tgt < cur:
            order_target(s, tgt)
    # 后买：买入 / 补足到目标
    for s, tgt in target_shares.items():
        cur = positions[s].total_amount if s in positions else 0
        if tgt > cur:
            order_target(s, tgt)
