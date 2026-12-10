"""AIFusionQuantSystem V1 - QuantDinger deployable inference runtime.

单文件自包含部署包：把因子工程、市场状态识别、动态权重、轻量集成模型、
买卖分析、风控与交易执行组装为一个可被 QuantDinger 沙箱直接编译运行的策略。
离线研究层（train_export.py 等）生成的模型参数以常量内嵌在本文件顶部。
数据来源为平台 CN 股票行情路由（东方财富/AkShare），标的池排除科创板(688)
与北交所(BJ)。
"""

import math
import json
import statistics
from datetime import datetime

import numpy as np
import pandas as pd

# =====================================================================
# 1. 模型参数区（由离线训练导出，部署时固化为常量；禁止运行期读写文件）
# =====================================================================

# 因子基础权重（线性打分）
MODEL_WEIGHTS = {
    "momentum": 0.25,
    "trend": 0.25,
    "lowvol": 0.15,
    "reversal": 0.10,
    "volume": 0.10,
    "alpha": 0.15,
}

# 市场状态对权重的动态调节系数（Bull/Bear/Sideway x HighVol/LowVol）
REGIME_ADJUST = {
    "bull": {"momentum": 1.20, "trend": 1.10, "lowvol": 0.80, "reversal": 0.85, "volume": 1.00, "alpha": 1.05},
    "bear": {"momentum": 0.70, "trend": 0.80, "lowvol": 1.30, "reversal": 1.20, "volume": 0.90, "alpha": 1.00},
    "sideway": {"momentum": 0.85, "trend": 1.00, "lowvol": 1.10, "reversal": 1.30, "volume": 1.00, "alpha": 0.95},
}

# 三棵轻量决策树（桩），纯 Python 实现，构成小型集成
TREE_STUMPS = [
    {"features": {"momentum20": 0.60, "ma_structure": 0.60}, "bonus": 0.20},
    {"features": {"rv20": 0.60, "obv_slope": 0.50}, "bonus": 0.15},
    {"features": {"reversal5": 0.70, "ma_structure": 0.50}, "bonus": 0.10},
]

LINEAR_WEIGHT = 0.75
TREE_WEIGHT = 0.25

# 交易参数（集中配置，禁止散落硬编码）
BUY_THRESHOLD_BULL = 0.50
BUY_THRESHOLD_BEAR = 0.60
MAX_HOLDINGS = 4
MAX_WEIGHT = 0.28
POSITION_RATIO = 0.92
TAKE_PROFIT_HALF = 0.08
TAKE_PROFIT_FULL = 0.15
STOP_ATR_MULT = 1.5
STOP_MIN = 0.05
STOP_MAX = 0.15
MAX_HOLD_DAYS = 28
MAX_ORDERS_PER_DAY = 6
DRAWDOWN_SCALE = 0.15
DRAWDOWN_CASH = 0.24

POOL = [
    "CNStock:000725.SZ",
    "CNStock:000002.SZ",
    "CNStock:600048.SH",
    "CNStock:300059.SZ",
    "CNStock:600030.SH",
    "CNStock:600837.SH",
    "CNStock:600028.SH",
    "CNStock:601857.SH",
    "CNStock:600050.SH",
    "CNStock:601728.SH",
    "CNStock:601012.SH",
    "CNStock:600438.SH",
    "CNStock:600089.SH",
    "CNStock:601899.SH",
    "CNStock:600111.SH",
    "CNStock:601600.SH",
    "CNStock:002460.SZ",
    "CNStock:600585.SH",
    "CNStock:601138.SH",
    "CNStock:000063.SZ",
    "CNStock:002475.SZ",
    "CNStock:600690.SH",
    "CNStock:000651.SZ",
    "CNStock:600887.SH",
    "CNStock:600741.SH",
    "CNStock:601766.SH",
    "CNStock:002415.SZ",
    "CNStock:603288.SH",
]


# =====================================================================
# 2. 基础工具函数
# =====================================================================

def _sigmoid(value):
    """数值稳定的 sigmoid。"""
    if value > 50.0:
        return 1.0
    if value < -50.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-value))


def _rank_map(value_map):
    """截面排名：值越小排名越靠前，返回 {key: 0..n-1}。"""
    ordered = sorted(value_map.items(), key=lambda item: item[1])
    return {key: index for index, (key, _) in enumerate(ordered)}


def _norm_rank(rank, count):
    """把排名归一化到 0..1（1 表示最好）。"""
    if count <= 1:
        return 0.5
    return 1.0 - rank / (count - 1)


def _rsi(close, period=14):
    """经典 Wilder RSI。"""
    if len(close) < period + 1:
        return 50.0
    delta = close.diff().dropna()
    gain = delta.clip(lower=0.0)
    loss = (-delta.clip(upper=0.0))
    avg_gain = float(gain.iloc[:period].mean())
    avg_loss = float(loss.iloc[:period].mean())
    for index in range(period, len(gain)):
        avg_gain = (avg_gain * (period - 1) + float(gain.iloc[index])) / period
        avg_loss = (avg_loss * (period - 1) + float(loss.iloc[index])) / period
    if avg_loss <= 0:
        return 100.0
    return 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)


def _atr_percent(high, low, close, period=14):
    """ATR 占价格比例（近似风险度量）。"""
    if len(high) < period + 1:
        return 0.03
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = float(tr.tail(period).mean())
    last = float(close.iloc[-1])
    return atr / last if last > 0 else 0.03


def _macd_histogram(close, fast=12, slow=26, signal=9):
    """MACD 柱。"""
    if len(close) < slow + signal:
        return 0.0
    line = close.ewm(span=fast, adjust=False).mean() - close.ewm(span=slow, adjust=False).mean()
    signal_line = line.ewm(span=signal, adjust=False).mean()
    return float((line - signal_line).iloc[-1])


def _obv_slope(close, volume, period=20):
    """OBV 归一化斜率。"""
    if len(close) < period + 1:
        return 0.0
    direction = np.sign(close.diff().fillna(0.0).to_numpy())
    obv = (direction * volume.to_numpy()).cumsum()
    if obv[-1] == obv[-period - 1]:
        return 0.0
    denom = max(abs(obv[-1]), abs(obv[-period - 1]), 1e-9)
    return float((obv[-1] - obv[-period - 1]) / denom)


def _vwap_distance(close, high, low, volume, period=20):
    """VWAP 偏离度。"""
    if len(close) < period:
        return 0.0
    typical = (high + low + close) / 3.0
    vwap = float((typical.tail(period) * volume.tail(period)).sum() / max(float(volume.tail(period).sum()), 1e-9))
    last = float(close.iloc[-1])
    return (last - vwap) / vwap if vwap > 0 else 0.0


# =====================================================================
# 3. 因子工程（部署侧子集：仅使用 OHLCV 与成交量）
# =====================================================================

def compute_features(data, symbol, count=90):
    """计算单标的特征字典；数据不足时返回 None。"""
    try:
        frame = data.history(symbol, count=count, fields=["open", "high", "low", "close", "volume"])
    except Exception:
        return None
    if frame is None or len(frame) < 40:
        return None

    close = pd.to_numeric(frame["close"], errors="coerce").dropna()
    high = pd.to_numeric(frame["high"], errors="coerce").dropna()
    low = pd.to_numeric(frame["low"], errors="coerce").dropna()
    volume = pd.to_numeric(frame["volume"], errors="coerce").dropna()
    if len(close) < 40 or len(volume) < 30:
        return None
    close = close.iloc[-90:]
    high = high.iloc[-90:]
    low = low.iloc[-90:]
    volume = volume.iloc[-90:]

    price = float(close.iloc[-1])
    if price <= 0 or price != price:
        return None

    returns = close.pct_change().dropna()
    features = {}
    features["price"] = price
    features["momentum3"] = float(close.pct_change(3).iloc[-1]) if len(close) > 3 else 0.0
    features["momentum5"] = float(close.pct_change(5).iloc[-1]) if len(close) > 5 else 0.0
    features["momentum10"] = float(close.pct_change(10).iloc[-1]) if len(close) > 10 else 0.0
    features["momentum20"] = float(close.pct_change(20).iloc[-1]) if len(close) > 20 else 0.0
    features["momentum60"] = float(close.pct_change(60).iloc[-1]) if len(close) > 60 else 0.0
    features["reversal5"] = -features["momentum5"]
    features["rsi14"] = _rsi(close, 14)
    features["macd_hist"] = _macd_histogram(close)

    ma5 = float(close.rolling(5).mean().iloc[-1])
    ma10 = float(close.rolling(10).mean().iloc[-1])
    ma20 = float(close.rolling(20).mean().iloc[-1])
    ma60 = float(close.rolling(60).mean().iloc[-1]) if len(close) >= 60 else ma20
    features["ma_structure"] = (
        (ma5 - ma10) / ma10 if ma10 > 0 else 0.0
    ) + (
        (ma10 - ma20) / ma20 if ma20 > 0 else 0.0
    ) + (
        0.5 * (price - ma20) / ma20 if ma20 > 0 else 0.0
    )
    features["above_ma20"] = 1.0 if price > ma20 else 0.0
    features["above_ma60"] = 1.0 if price > ma60 else 0.0

    std20 = float(close.tail(20).std())
    features["bb_position"] = (price - ma20) / (2.0 * std20) if std20 > 0 else 0.0

    high20 = float(high.tail(20).max())
    low20 = float(low.tail(20).min())
    prev_high20 = float(high.iloc[-21:-1].max()) if len(high) > 21 else high20
    prev_low20 = float(low.iloc[-21:-1].min()) if len(low) > 21 else low20
    features["breakout_up"] = 1.0 if price > high20 else 0.0
    features["breakdown"] = 1.0 if price < low20 else 0.0
    features["higher_high"] = 1.0 if price > prev_high20 else 0.0
    features["lower_low"] = 1.0 if price < prev_low20 else 0.0
    features["donchian_pos"] = (price - low20) / (high20 - low20) if high20 > low20 else 0.5

    # 最后一根 K 线的价格行为形态
    o = float(pd.to_numeric(frame["open"], errors="coerce").dropna().iloc[-1])
    h = float(high.iloc[-1])
    l = float(low.iloc[-1])
    c = float(close.iloc[-1])
    body = abs(c - o)
    rng = max(h - l, 1e-9)
    upper_wick = h - max(c, o)
    lower_wick = min(c, o) - l
    features["inside_bar"] = 1.0 if (h <= float(high.iloc[-2]) and l >= float(low.iloc[-2])) else 0.0
    features["outside_bar"] = 1.0 if (h > float(high.iloc[-2]) and l < float(low.iloc[-2])) else 0.0
    features["engulfing"] = 1.0 if (
        c > o and float(close.iloc[-2]) < float(pd.to_numeric(frame["open"], errors="coerce").dropna().iloc[-2])
        and c >= float(pd.to_numeric(frame["open"], errors="coerce").dropna().iloc[-2])
    ) else 0.0
    features["doji"] = 1.0 if body / rng < 0.10 else 0.0
    features["pin_bar"] = 1.0 if (lower_wick > 2.0 * body and upper_wick < body) else 0.0
    features["hammer"] = 1.0 if (lower_wick > 2.0 * body and upper_wick < body and c > o) else 0.0

    features["atr_pct"] = _atr_percent(high, low, close, 14)
    features["rv20"] = float(returns.tail(20).std() * math.sqrt(252)) if len(returns) >= 20 else 0.01
    ewma_var = returns.ewm(alpha=0.06).var()
    ewma_vol = float(ewma_var.iloc[-1] ** 0.5) if len(ewma_var) > 0 else 0.01
    features["ewma_vol"] = ewma_vol if math.isfinite(ewma_vol) and ewma_vol > 0 else 0.01

    features["obv_slope"] = _obv_slope(close, volume, 20)
    vol20 = float(volume.tail(20).mean()) if len(volume) >= 20 else 0.0
    vol5 = float(volume.tail(5).mean()) if len(volume) >= 5 else 0.0
    features["volume_ratio"] = vol5 / vol20 if vol20 > 0 else 0.0
    features["vwap_distance"] = _vwap_distance(close, high, low, volume, 20)
    features["turnover"] = float((close * volume).tail(20).mean()) if len(volume) >= 20 else 0.0
    return features


def compute_alpha(data, symbol, market_returns, window=45):
    """相对股票池等权市场的 CAPM Alpha（日频，年化）。"""
    try:
        frame = data.history(symbol, count=window + 20, fields=["close"])
    except Exception:
        return 0.0
    if frame is None or len(frame) < window:
        return 0.0
    close = pd.to_numeric(frame["close"], errors="coerce").dropna()
    returns = close.pct_change().dropna()
    market_aligned = market_returns.reindex(returns.index)
    both = pd.concat([returns, market_aligned], axis=1, keys=["r", "m"]).dropna()
    if len(both) < window:
        return 0.0
    rs = both["r"].iloc[-window:]
    ms = both["m"].iloc[-window:]
    var_m = float(ms.var()) if len(ms) > 2 else 0.0
    beta = float(rs.cov(ms) / var_m) if var_m > 1e-12 else 1.0
    alpha_daily = float(rs.mean() - beta * float(ms.mean()))
    return alpha_daily * 252.0


# =====================================================================
# 4. 市场状态识别（Regime Detection）
# =====================================================================

def detect_regime(market, market_returns):
    """返回 (regime, vol_regime, breadth, cvar20)。
    regime: bull / bear / sideway；vol_regime: high / low。
    breadth: 站上 MA20 的股票池占比（0..1）。
    cvar20: 池等权组合近 20 日 CVaR（负值，越小风险越大）。
    """
    if market is None or len(market) < 60:
        return "sideway", "low", 0.5, -0.02
    ma20 = float(market.rolling(20).mean().iloc[-1])
    ma60 = float(market.rolling(60).mean().iloc[-1])
    last = float(market.iloc[-1])
    slope20 = float(market.rolling(20).mean().iloc[-1] - market.rolling(20).mean().iloc[-6]) if len(market) > 25 else 0.0
    above20 = last > ma20
    above60 = last > ma60
    if above20 and above60 and slope20 > 0:
        regime = "bull"
    elif not above20 and not above60:
        regime = "bear"
    else:
        regime = "sideway"

    r20 = market_returns.tail(20)
    vol = float(r20.std()) if len(r20) > 5 else 0.01
    r60 = market_returns.tail(60)
    hist_vol = float(r60.std()) if len(r60) > 10 else vol
    vol_regime = "high" if vol > hist_vol * 1.15 else "low"

    breadth = float((market > market.rolling(20).mean()).tail(20).mean())
    var95 = float(np.percentile(r20.to_numpy(), 5)) if len(r20) >= 20 else -0.02
    tail = r20[r20 <= var95]
    cvar20 = float(tail.mean()) if len(tail) > 0 else var95
    return regime, vol_regime, breadth, cvar20


# =====================================================================
# 5. AI 打分（线性模型 + 树桩集成 + 动态权重）
# =====================================================================

def score_symbol(features, alpha, ranks, regime, vol_regime):
    """综合打分 0..1。"""
    weights = dict(MODEL_WEIGHTS)
    adjust = REGIME_ADJUST.get(regime, {})
    for key, factor in adjust.items():
        weights[key] = weights.get(key, 0.0) * factor
    if vol_regime == "high":
        weights["lowvol"] = weights.get("lowvol", 0.0) * 1.2
        weights["momentum"] = weights.get("momentum", 0.0) * 0.9

    momentum = 0.5 * ranks["momentum20"] + 0.3 * ranks["momentum10"] + 0.2 * ranks["momentum5"]
    trend = (
        0.60 * ranks["ma_structure"]
        + 0.25 * ranks["above_ma20"]
        + 0.15 * ranks["above_ma60"]
    )
    lowvol = 0.5 * ranks["rv20"] + 0.3 * ranks["ewma_vol"] + 0.2 * ranks["atr_pct"]
    reversal = 0.6 * ranks["reversal5"] + 0.4 * ranks["rsi14"]
    volume = 0.4 * ranks["obv_slope"] + 0.3 * ranks["volume_ratio"] + 0.3 * ranks["vwap_distance"]
    alpha_rank = ranks["alpha"]

    linear = (
        weights["momentum"] * momentum
        + weights["trend"] * trend
        + weights["lowvol"] * lowvol
        + weights["reversal"] * reversal
        + weights["volume"] * volume
        + weights["alpha"] * alpha_rank
    )

    tree_score = 0.0
    for stump in TREE_STUMPS:
        if all(ranks.get(feature, 0.0) >= minimum for feature, minimum in stump["features"].items()):
            tree_score += stump["bonus"]

    ensemble = LINEAR_WEIGHT * linear + TREE_WEIGHT * tree_score
    return _sigmoid((ensemble - 0.50) * 6.0)


def star_rating(score):
    """分数映射到 1~5 星。"""
    if score >= 0.75:
        return 5, "Strong Buy"
    if score >= 0.60:
        return 4, "Buy"
    if score >= 0.45:
        return 3, "Watch"
    if score >= 0.30:
        return 2, "Weak"
    return 1, "Reject"


# =====================================================================
# 6. 风控与仓位管理
# =====================================================================

def position_target(regime, vol_regime, cvar20, n_buy, max_weight):
    """返回目标单票权重（含市场状态、波动与尾部风险调整）。"""
    regime_scale = {"bull": 1.0, "sideway": 0.9, "bear": 0.6}.get(regime, 0.8)
    vol_scale = 0.8 if vol_regime == "high" else 1.0
    tail_scale = 0.8 if cvar20 < -0.035 else 1.0
    base = min(max_weight, POSITION_RATIO / max(n_buy, 1))
    return base * regime_scale * vol_scale * tail_scale


def stop_from_features(features):
    """ATR 自适应止损（%）。"""
    stop = STOP_ATR_MULT * features.get("atr_pct", 0.03)
    return max(STOP_MIN, min(STOP_MAX, stop))


# =====================================================================
# 7. QuantDinger 策略入口（initialize / rebalance）
# =====================================================================

def initialize(context):
    context.set_universe(POOL)
    context.subscribe(frequency="1d", fields=["open", "high", "low", "close", "volume"])
    context.set_warmup(120)
    context.set_benchmark("CNStock:300059.SZ")
    run_weekly(rebalance, weekday=1, time="09:35")
    g.peak_equity = 0.0
    g.entry_prices = {}
    g.entry_dates = {}
    g.partial_sold = {}
    g.last_analysis = {}


def rebalance(context, data):
    today = str(context.current_dt)[:10]
    equity = float(context.portfolio.total_value)
    if equity > g.peak_equity:
        g.peak_equity = equity
    drawdown = (g.peak_equity - equity) / g.peak_equity if g.peak_equity > 0 else 0.0
    holdings_now = [symbol for symbol in POOL if get_position(symbol).amount > 0]

    # 组合级回撤门
    if drawdown > DRAWDOWN_CASH:
        for symbol in holdings_now:
            order_target_percent(symbol, 0.0, reason="risk_drawdown_cash")
        return
    risk_scale = 0.5 if drawdown > DRAWDOWN_SCALE else 1.0

    # 市场代理：股票池等权指数
    market_frame = data.history(POOL, count=100, fields=["close"])
    closes = {}
    for symbol, frame in market_frame.items():
        series = pd.to_numeric(frame["close"], errors="coerce").dropna()
        if len(series) >= 70:
            closes[symbol] = series
    if len(closes) < 5:
        return
    market = pd.DataFrame(closes).mean(axis=1, skipna=True)
    market_returns = market.pct_change().dropna()
    regime, vol_regime, breadth, cvar20 = detect_regime(market, market_returns)

    # ---- 持仓管理：止盈 / 结构破位 / 趋势反转 / 超时 ----
    orders_placed = 0
    for symbol in holdings_now:
        if orders_placed >= MAX_ORDERS_PER_DAY:
            break
        frame = data.history(symbol, count=30, fields=["close", "high", "low"])
        if frame is None or len(frame) < 25:
            continue
        close = pd.to_numeric(frame["close"], errors="coerce").dropna()
        low = pd.to_numeric(frame["low"], errors="coerce").dropna()
        price = float(close.iloc[-1])
        entry = g.entry_prices.get(symbol, 0.0)
        if price <= 0 or entry <= 0:
            continue
        profit = price / entry - 1.0
        entry_date = g.entry_dates.get(symbol, "")
        hold_days = 0
        if entry_date:
            try:
                hold_days = (datetime.strptime(today, "%Y-%m-%d") - datetime.strptime(entry_date, "%Y-%m-%d")).days
            except Exception:
                hold_days = 0

        low20 = float(low.tail(20).min())
        ma20 = float(close.rolling(20).mean().iloc[-1])
        # 结构破位仅在熊市触发，避免正常波动反复打止损
        structure_break = regime == "bear" and price < low20
        trend_reverse = regime == "bear" and price < ma20

        if profit >= TAKE_PROFIT_FULL:
            order_target_percent(symbol, 0.0, reason="exit_take_profit_full")
            orders_placed += 1
            g.entry_prices[symbol] = 0.0
            continue
        if profit >= TAKE_PROFIT_HALF and not g.partial_sold.get(symbol, False):
            position = get_position(symbol)
            current_pct = (position.amount * price) / equity if equity > 0 else 0.0
            order_target_percent(symbol, current_pct * 0.5, reason="exit_take_profit_half")
            orders_placed += 1
            g.partial_sold[symbol] = True
            continue
        if structure_break or trend_reverse:
            order_target_percent(symbol, 0.0, reason="exit_structure_break")
            orders_placed += 1
            g.entry_prices[symbol] = 0.0
            continue
        if hold_days >= MAX_HOLD_DAYS:
            order_target_percent(symbol, 0.0, reason="exit_max_hold")
            orders_placed += 1
            g.entry_prices[symbol] = 0.0

    # ---- 选股打分（AI 层）----
    feature_map = {}
    alpha_map = {}
    for symbol in POOL:
        if get_position(symbol).amount > 0:
            continue
        features = compute_features(data, symbol)
        if features is None:
            continue
        # 硬性趋势门：股价必须在 20 日均线上方才有候选资格
        if features["above_ma20"] <= 0.0:
            continue
        if features["turnover"] <= 0 or features["price"] <= 0:
            continue
        alpha = compute_alpha(data, symbol, market_returns)
        feature_map[symbol] = features
        alpha_map[symbol] = alpha

    if len(feature_map) < 5:
        return

    # 截面排名
    ranks = {}
    for name in [
        "momentum3", "momentum5", "momentum10", "momentum20", "momentum60",
        "reversal5", "rsi14", "ma_structure", "bb_position", "donchian_pos",
        "above_ma20", "above_ma60", "higher_high", "breakout_up", "engulfing",
        "rv20", "ewma_vol", "atr_pct", "obv_slope", "volume_ratio",
        "vwap_distance", "turnover",
    ]:
        value_map = {symbol: feature_map[symbol][name] for symbol in feature_map}
        ranked = _rank_map(value_map)
        ranks[name] = {
            symbol: _norm_rank(ranked[symbol], len(feature_map))
            for symbol in feature_map
        }
    alpha_ranked = _rank_map(alpha_map)
    ranks["alpha"] = {symbol: _norm_rank(alpha_ranked[symbol], len(feature_map)) for symbol in feature_map}

    scores = {}
    for symbol in feature_map:
        symbol_ranks = {name: ranks[name][symbol] for name in ranks}
        scores[symbol] = score_symbol(feature_map[symbol], alpha_map[symbol], symbol_ranks, regime, vol_regime)

    ranked_scores = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    threshold = BUY_THRESHOLD_BEAR if regime == "bear" else BUY_THRESHOLD_BULL
    # 候选 = 评分最高的前 N 只（与门槛无关），用于轮动比较
    candidates = [symbol for symbol, _ in ranked_scores[:MAX_HOLDINGS]]

    # 轮动卖出：仅当持仓跌出前 N 名时卖出，避免无门槛时的清仓抖动
    for symbol in holdings_now:
        if symbol not in candidates:
            if orders_placed >= MAX_ORDERS_PER_DAY:
                break
            order_target_percent(symbol, 0.0, reason="exit_rotation")
            orders_placed += 1
            g.entry_prices[symbol] = 0.0

    # ---- 买入执行（熊市不开新仓，仅做持仓管理与现金防守）----
    if regime == "bear":
        _log_analysis(context, regime, vol_regime, breadth, ranked_scores[:3], today)
        return
    buy_list = [symbol for symbol, score in ranked_scores[:MAX_HOLDINGS] if symbol not in holdings_now and score >= threshold]
    if not buy_list:
        _log_analysis(context, regime, vol_regime, breadth, ranked_scores[:3], today)
        return

    target_weight = position_target(regime, vol_regime, cvar20, len(buy_list), MAX_WEIGHT) * risk_scale
    for symbol in buy_list:
        if orders_placed >= MAX_ORDERS_PER_DAY:
            break
        features = feature_map[symbol]
        stop_pct = stop_from_features(features)
        price = features["price"]
        if price <= 0:
            continue
        order_target_percent(
            symbol,
            target_weight,
            reason="ai_factor_entry",
            stop_loss_pct=stop_pct,
            trailing_stop_pct=stop_pct,
            trailing_activation_pct=max(0.02, stop_pct * 0.6),
        )
        orders_placed += 1
        g.entry_prices[symbol] = price
        g.entry_dates[symbol] = today
        g.partial_sold[symbol] = False

    _log_analysis(context, regime, vol_regime, breadth, ranked_scores[:3], today)


def _log_analysis(context, regime, vol_regime, breadth, top3, today):
    """固定 12 项 AI 分析输出。"""
    rows = []
    for symbol, score in top3:
        stars, label = star_rating(score)
        rows.append({"symbol": symbol, "score": round(score, 3), "stars": stars, "label": label})
    analysis = {
        "market": {"regime": regime, "vol": vol_regime, "breadth": round(breadth, 2)},
        "sector": "pool_equal_weight",
        "stock": rows,
        "price_action": "trend+structure confirmed" if regime != "bear" else "defensive",
        "growth": "not_available_in_sandbox_proxy_trend",
        "alpha": "capm_alpha_vs_pool",
        "momentum": "3/5/10/20/60d",
        "transformer": "ma_structure_proxy",
        "risk": {"position_cap": MAX_WEIGHT, "max_drawdown_gate": DRAWDOWN_CASH},
        "signal": "buy_top_ranked" if rows else "hold_cash",
        "position": "equal_weight_dynamic",
        "confidence": round(rows[0]["score"], 3) if rows else 0.0,
    }
    g.last_analysis = analysis
    log.info("AI_ANALYSIS %s %s", today, json.dumps(analysis, ensure_ascii=False))
