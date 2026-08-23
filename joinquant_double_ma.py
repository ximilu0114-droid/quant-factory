# =====================================================================
# 聚宽策略：双均线 —— 本地 double_ma.py + runner.py 的等价复现
# ---------------------------------------------------------------------
# 聚宽页面回测设置：
#   起始资金 1,000,000
#   回测区间 2025-01-02 ~ 2025-03-31
#   频率：每天
#
# 与本地组件的对应：
#   本地文件                     聚宽实现
#   double_ma.py (选股信号)      rebalance() 内的双均线 + top_n 选股
#   runner.py    (T+1 撮合)      run_daily(before_open)：昨收算信号、当日开盘成交
#   costs.py     (成本/滑点)     set_order_cost / set_slippage
#   a_share_rules.py(涨跌停/停牌) 聚宽回测引擎自动处理
#
# 当前本地默认合同：
#   --signal-price adjusted --volume-reference previous_day
# 因此信号使用 fq='pre' 的连续价，目标股数仍按信号日真实未复权收盘计算，成交使用真实开盘。
# 本脚本只用于独立平台差异诊断。Q1 固定窗口内本地 strict 模式未观测到公司行动，
# 但仍不预设聚宽结果必然一致。每项差异必须从首个分叉日开始解释，不能反调参数凑数。
# =====================================================================

import numpy as np
import pandas as pd


def initialize(context):
    # ---- 股票池（精确对应 data/universe/blue_chip.csv）----
    g.stocks = [
        '600519.XSHG',  # 贵州茅台
        '000858.XSHE',  # 五粮液
        '600036.XSHG',  # 招商银行
        '600276.XSHG',  # 恒瑞医药
    ]

    # ---- 策略参数（同 double_ma.py 默认）----
    g.short_window = 5          # 短期均线
    g.long_window = 20          # 长期均线
    g.top_n = 5                 # 最多持有
    g.weight = 1.0 / g.top_n    # 等权 0.2
    g.trade_unit = 100          # 100 股一手

    # 本地允许 warm-up，但首个回测日只有收盘后才产生信号，最早在第二个开市日开盘成交。
    g.start_date = '2025-01-02'

    # ---- 回测基础设置 ----
    set_benchmark('000300.XSHG')           # 基准（本地无基准概念，仅展示用）
    set_option('use_real_price', True)     # 真实价成交/结算（= 本地不复权 open/close）
    set_option('avoid_future_data', True)
    log.set_level('order', 'error')

    # 滑点 0.1%（单边）：买入 open*1.001，卖出 open*0.999（同 costs.py slippage_rate=0.001）
    # 注意 PriceRelatedSlippage 入参是"价差"：0.002=价差0.2% → 买单+0.1%、卖单-0.1%
    set_slippage(PriceRelatedSlippage(0.002))

    # 本次对齐只使用 OrderCost 公开的佣金/印花税字段：佣金万1.5（最低5元），
    # 卖出印花税千0.5。本地对齐运行显式把过户费设为 0，避免假设聚宽未公开的独立费用字段。
    set_order_cost(OrderCost(
        open_commission=0.00015,   # 买入佣金 万1.5
        close_commission=0.00015,  # 卖出佣金 万1.5
        close_tax=0.0005,          # 卖出印花税 千0.5
        min_commission=5.0,        # 最低佣金 5 元
    ), type='stock')

    # 关闭聚宽额外的“当日成交量”比例裁切；下方按上一交易日成交量手工执行 10% 因果上限。
    set_option('order_volume_ratio', 1.0)

    # 日频开盘前调仓：
    # 本地 = "当日收盘信号 + 次日开盘成交"；
    # 聚宽 before_open = "用昨收数据算信号 + 当日开盘成交"，二者等价对齐。
    run_daily(rebalance, time='before_open')


def rebalance(context):
    # 本地首个回测日收盘后才排队，不能在首日开盘偷用回测前最后一个信号。
    if context.current_dt.date() <= pd.Timestamp(g.start_date).date():
        return

    # 1) 信号用前复权连续收盘；显式把停牌填充值还原成 NaN，与本地行情矩阵一致。
    signal_bars = get_price(
        g.stocks,
        end_date=context.previous_date,
        count=g.long_window,
        frequency='daily',
        fields=['close', 'paused'],
        skip_paused=False,
        fq='pre',
        panel=False,
    )
    closes = _field_matrix(signal_bars, 'close')
    paused = _field_matrix(signal_bars, 'paused').astype(bool)
    closes = closes.mask(paused)
    if len(closes) < g.long_window:
        return

    # 目标股数和成交量上限必须使用上一交易日未复权数据，不能用连续价计算实际股数。
    raw_bars = get_price(
        g.stocks,
        end_date=context.previous_date,
        count=1,
        frequency='daily',
        fields=['close', 'volume', 'paused'],
        skip_paused=False,
        fq=None,
        panel=False,
    )
    raw_close = _field_matrix(raw_bars, 'close').iloc[-1]
    previous_volume = _field_matrix(raw_bars, 'volume').iloc[-1]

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
    for s in target_stocks:
        c = raw_close.get(s)
        if c is None or c <= 0 or np.isnan(c):
            continue
        ts = int(total_value * g.weight / c)
        ts = (ts // g.trade_unit) * g.trade_unit
        if ts > 0:
            target_shares[s] = ts

    # 4) 先卖后买，并按上一交易日成交量限制单次成交数量。
    positions = context.portfolio.positions
    for s in list(positions.keys()):
        cur = positions[s].total_amount
        tgt = target_shares.get(s, 0)
        if tgt < cur:
            _submit_causal_delta(s, tgt - cur, previous_volume.get(s))
    for s, tgt in target_shares.items():
        cur = positions[s].total_amount if s in positions else 0
        if tgt > cur:
            _submit_causal_delta(s, tgt - cur, previous_volume.get(s))


def _field_matrix(frame, field):
    """Normalize JoinQuant panel=False rows to a date × security matrix."""
    rows = frame.copy()
    if 'time' not in rows.columns:
        rows = rows.reset_index()
        if 'time' not in rows.columns:
            rows = rows.rename(columns={rows.columns[0]: 'time'})
    matrix = rows.pivot(index='time', columns='code', values=field)
    return matrix.reindex(columns=g.stocks).sort_index()


def _submit_causal_delta(security, desired_delta, previous_volume):
    """Mirror the local previous-session volume cap without reading today's volume."""
    if previous_volume is None or np.isnan(previous_volume) or previous_volume <= 0:
        return
    max_shares = int(float(previous_volume) * 0.10)
    max_shares = (max_shares // g.trade_unit) * g.trade_unit
    if max_shares <= 0:
        return
    quantity = min(abs(int(desired_delta)), max_shares)
    quantity = (quantity // g.trade_unit) * g.trade_unit
    if quantity <= 0:
        return
    order(security, quantity if desired_delta > 0 else -quantity)


def after_trading_end(context):
    """Emit a canonical daily line that can be copied into an independent parity file."""
    log.info(
        'QF_DAILY,%s,%.8f,%.4f,%.4f,%.4f' % (
            context.current_dt.strftime('%Y-%m-%d'),
            context.portfolio.total_value / 1000000.0,
            context.portfolio.total_value,
            context.portfolio.available_cash,
            context.portfolio.positions_value,
        )
    )
