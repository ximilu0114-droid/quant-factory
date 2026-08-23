"""13 个核心评价指标。

完整指标集：
1.  total_return         总收益率
2.  annual_return        年化收益率
3.  max_drawdown         最大回撤
4.  sharpe               夏普比率
5.  calmar               卡玛比率（年化收益 / 最大回撤绝对值）
6.  information_ratio    信息比率（vs 基准）
7.  volatility           年化波动率
8.  win_rate             日胜率（上涨天数 / 总天数）
9.  profit_loss_ratio    盈亏比（平均盈利 / 平均亏损）
10. turnover            换手率（年化）
11. max_consecutive_loss 最大连续亏损天数
12. beta                贝塔（vs 基准）
13. alpha               阿尔法（年化）

输入：
    nav_series: pd.Series, 净值曲线（index=日期）
    trades: List[TradeRecord], 交易流水（用于算换手）
    benchmark_series: pd.Series, 基准净值（可选，用于 IR / 贝塔 / 阿尔法）
    risk_free_rate: 年化无风险利率（默认 2%）
    trading_days_per_year: 244
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 244
DEFAULT_RF_RATE = 0.02  # 2%


@dataclass
class MetricsReport:
    total_return: float
    annual_return: float
    max_drawdown: float
    sharpe: float
    calmar: float
    information_ratio: float
    volatility: float
    win_rate: float
    profit_loss_ratio: float
    turnover: float
    max_consecutive_loss: int
    beta: float
    alpha: float

    def to_dict(self) -> dict:
        return asdict(self)


def _validated_level_series(series: pd.Series, *, label: str) -> pd.Series:
    """Return a sorted, strictly positive level series without hiding bad rows."""
    if not isinstance(series, pd.Series):
        raise TypeError(f"{label}必须是 pandas.Series")
    if series.index.has_duplicates:
        raise ValueError(f"{label}索引不得重复")
    levels = pd.to_numeric(series, errors="coerce").astype(float)
    if not np.isfinite(levels.to_numpy(dtype=float)).all():
        raise ValueError(f"{label}必须全部是有限数值，不能静默删除坏行")
    if (levels <= 0).any():
        raise ValueError(f"{label}必须全部大于 0")
    return levels.sort_index()


def _daily_returns(nav: pd.Series) -> pd.Series:
    """日收益率序列。"""
    return nav.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).dropna()


def _max_drawdown(nav: pd.Series) -> tuple[float, pd.Timestamp, pd.Timestamp]:
    """最大回撤及其起止日期。返回 (回撤幅度, 起点, 终点)。"""
    cummax = nav.cummax()
    drawdown = (nav - cummax) / cummax
    dd_min = drawdown.min()
    end_idx = drawdown.idxmin()
    # 起点：到回撤低点为止的最高净值。使用位置切片，避免整数索引
    # 在首个观测即为 idxmin 时得到空前缀。
    end_position = int(drawdown.to_numpy().argmin())
    start_idx = nav.iloc[: end_position + 1].idxmax()
    return float(dd_min), start_idx, end_idx


def _max_consecutive_loss(daily_ret: pd.Series) -> int:
    """最大连续亏损天数。"""
    if daily_ret.empty:
        return 0
    is_loss = (daily_ret < 0).astype(int)
    groups = (is_loss != is_loss.shift()).cumsum()
    loss_streaks = is_loss.groupby(groups).sum()
    loss_streaks = loss_streaks[is_loss.groupby(groups).first() == 1]
    return int(loss_streaks.max()) if not loss_streaks.empty else 0


def _beta_alpha(
    daily_ret: pd.Series,
    bench_ret: pd.Series,
    rf: float,
    trading_days_per_year: int,
) -> tuple[float, float]:
    """Beta 和 Alpha（CAPM，年化 Alpha）。"""
    if bench_ret.empty or daily_ret.empty:
        return float("nan"), float("nan")
    # 对齐
    aligned = pd.DataFrame({"s": daily_ret, "b": bench_ret}).dropna()
    if len(aligned) < 2:
        return float("nan"), float("nan")
    s = aligned["s"].values
    b = aligned["b"].values
    cov = np.cov(s, b)
    if cov[1, 1] < 1e-12:
        return float("nan"), float("nan")
    beta = cov[0, 1] / cov[1, 1]
    # 年化 alpha = (mean(s) - rf) - beta * (mean(b) - rf)
    daily_rf = (1 + rf) ** (1 / trading_days_per_year) - 1
    excess_s = s.mean() - daily_rf
    excess_b = b.mean() - daily_rf
    alpha_daily = excess_s - beta * excess_b
    alpha_annual = (1 + alpha_daily) ** trading_days_per_year - 1
    return float(beta), float(alpha_annual)


def _win_rate(daily_ret: pd.Series) -> float:
    if daily_ret.empty:
        return 0.0
    return float((daily_ret > 0).sum() / len(daily_ret))


def _profit_loss_ratio(daily_ret: pd.Series) -> float:
    if daily_ret.empty:
        return float("nan")
    wins = daily_ret[daily_ret > 0]
    losses = daily_ret[daily_ret < 0]
    if losses.empty or wins.empty:
        return float("nan")
    return float(wins.mean() / abs(losses.mean()))


def _turnover(
    trades,
    n_periods: int,
    avg_nav: float,
    trading_days_per_year: int,
) -> float:
    """年化换手率 = sum(|成交金额|) / 2 / 平均 nav / 年数。

    注：买入 + 卖出总成交额的一半算换手（避免重复计算）。
    """
    if not trades or avg_nav <= 0 or n_periods <= 0:
        return 0.0
    total_amount = sum(abs(t.amount) for t in trades)
    years = n_periods / trading_days_per_year
    if years <= 0:
        return 0.0
    return float(total_amount / 2 / avg_nav / years)


def _sharpe(daily_ret: pd.Series, rf: float, trading_days_per_year: int) -> float:
    if len(daily_ret) < 2 or daily_ret.std() < 1e-12:
        return float("nan")
    daily_rf = (1 + rf) ** (1 / trading_days_per_year) - 1
    excess = daily_ret - daily_rf
    return float(excess.mean() / excess.std() * np.sqrt(trading_days_per_year))


def _calmar(annual_return: float, max_drawdown: float) -> float:
    if max_drawdown >= 0 or abs(max_drawdown) < 1e-6:
        return float("nan")
    return float(annual_return / abs(max_drawdown))


def _information_ratio(
    daily_ret: pd.Series,
    bench_ret: pd.Series,
    trading_days_per_year: int,
) -> float:
    """信息比率：超额收益 / 跟踪误差（年化）。"""
    if bench_ret.empty or daily_ret.empty:
        return float("nan")
    aligned = pd.DataFrame({"s": daily_ret, "b": bench_ret}).dropna()
    if len(aligned) < 2:
        return float("nan")
    excess = aligned["s"] - aligned["b"]
    if excess.std() < 1e-12:
        return float("nan")
    return float(excess.mean() / excess.std() * np.sqrt(trading_days_per_year))


def compute_metrics(
    nav: pd.Series,
    trades: list | None = None,
    benchmark: pd.Series | None = None,
    risk_free_rate: float = DEFAULT_RF_RATE,
    trading_days_per_year: int = TRADING_DAYS,
) -> MetricsReport:
    """计算 13 个核心指标。

    Args:
        nav: 净值曲线，index=日期
        trades: TradeRecord 列表（用于换手）
        benchmark: 基准净值（可选）
        risk_free_rate: 年化无风险利率
        trading_days_per_year: 年化使用的交易日数，默认 A 股口径 244
    """
    if not np.isfinite(trading_days_per_year) or trading_days_per_year <= 0:
        raise ValueError("trading_days_per_year 必须为正数")
    if not np.isfinite(risk_free_rate) or risk_free_rate <= -1:
        raise ValueError("risk_free_rate 必须是大于 -1 的有限数")

    nav = _validated_level_series(nav, label="净值")
    if len(nav) < 2:
        undefined = float("nan")
        return MetricsReport(
            total_return=0.0,
            annual_return=undefined,
            max_drawdown=0.0,
            sharpe=undefined,
            calmar=undefined,
            information_ratio=undefined,
            volatility=undefined,
            win_rate=undefined,
            profit_loss_ratio=undefined,
            turnover=0.0,
            max_consecutive_loss=0,
            beta=undefined,
            alpha=undefined,
        )

    daily_ret = _daily_returns(nav)
    n_periods = len(nav) - 1

    # 收益
    total_return = float(nav.iloc[-1] / nav.iloc[0] - 1)
    annual_return = float((nav.iloc[-1] / nav.iloc[0]) ** (trading_days_per_year / n_periods) - 1)
    max_dd, _, _ = _max_drawdown(nav)
    volatility = (
        float(daily_ret.std() * np.sqrt(trading_days_per_year))
        if len(daily_ret) > 1
        else float("nan")
    )
    sharpe = _sharpe(daily_ret, risk_free_rate, trading_days_per_year)
    calmar = _calmar(annual_return, max_dd)
    win_rate = _win_rate(daily_ret)
    pl_ratio = _profit_loss_ratio(daily_ret)
    max_cons_loss = _max_consecutive_loss(daily_ret)

    # 换手
    avg_nav = float(nav.mean())
    turnover = _turnover(
        trades or [],
        n_periods,
        avg_nav,
        trading_days_per_year,
    )

    # 基准相关
    if benchmark is not None:
        benchmark_levels = _validated_level_series(benchmark, label="基准")
        if not nav.index.equals(benchmark_levels.index):
            raise ValueError("净值与基准必须使用完全相同且顺序一致的观测索引")
        bench_ret = _daily_returns(benchmark_levels)
    else:
        bench_ret = pd.Series(dtype=float)
    info_ratio = _information_ratio(daily_ret, bench_ret, trading_days_per_year)
    beta, alpha = _beta_alpha(
        daily_ret,
        bench_ret,
        risk_free_rate,
        trading_days_per_year,
    )

    return MetricsReport(
        total_return=total_return,
        annual_return=annual_return,
        max_drawdown=max_dd,
        sharpe=sharpe,
        calmar=calmar,
        information_ratio=info_ratio,
        volatility=volatility,
        win_rate=win_rate,
        profit_loss_ratio=pl_ratio,
        turnover=turnover,
        max_consecutive_loss=max_cons_loss,
        beta=beta,
        alpha=alpha,
    )


def compute_drawdown_series(nav: pd.Series) -> pd.Series:
    """回撤时间序列（用于画回撤曲线）。"""
    nav = _validated_level_series(nav, label="净值")
    cummax = nav.cummax()
    return (nav - cummax) / cummax


def compute_monthly_returns(nav: pd.Series) -> pd.DataFrame:
    """月度收益热力图数据：行=年，列=月，值=月收益率。"""
    nav = _validated_level_series(nav, label="净值")
    if nav.empty:
        return pd.DataFrame()
    try:
        dates = pd.DatetimeIndex(pd.to_datetime(nav.index))
    except (TypeError, ValueError) as exc:
        raise ValueError("净值索引必须可转换为日期") from exc

    dated_nav = pd.Series(nav.to_numpy(), index=dates, dtype=float).sort_index()
    month_period = dated_nav.index.to_period("M")
    month_end_nav = dated_nav.groupby(month_period).last()
    monthly_ret = month_end_nav.pct_change(fill_method=None)

    # 第一个月没有上月月末；以回测首日净值作为该月的期初净值。
    monthly_ret.iloc[0] = month_end_nav.iloc[0] / dated_nav.iloc[0] - 1
    monthly_ret.index = pd.MultiIndex.from_arrays(
        [monthly_ret.index.year, monthly_ret.index.month],
        names=["year", "month"],
    )
    return monthly_ret.unstack("month").reindex(columns=range(1, 13))


def compute_daily_returns_pivot(nav: pd.Series) -> pd.DataFrame:
    """每日收益热力图：行=年，列=日(每月第几天)，值=日收益。"""
    nav = _validated_level_series(nav, label="净值")
    if nav.empty:
        return pd.DataFrame()
    df = pd.DataFrame({"nav": nav})
    df.index = pd.to_datetime(df.index)
    df["year"] = df.index.year
    df["month"] = df.index.month
    df["day"] = df.index.day
    df["ret"] = df["nav"].pct_change(fill_method=None)
    return df.pivot_table(index=["year", "month"], columns="day", values="ret")
