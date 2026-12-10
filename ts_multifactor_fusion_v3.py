"""TS_MultiFactor_Fusion_V3
QuantDinger Strategy API V2 port of the QMT TS_MultiFactor_Fusion_V2 model.
Weekly multi-factor selection on liquid CN main-board / ChiNext names whose
data is served by the Eastmoney feed through the platform CN stock router.
STAR Market (688) and Beijing Stock Exchange codes are excluded by design.
V3 improvements: tunable factor weights, volatility-adaptive trailing stop,
full take-profit tier, stricter market regime filter, portfolio drawdown
gate, per-rebalance order cap and a liquidity factor.
"""

import math

import pandas as pd

# @param holdings int 4 Max holdings range=2:8:1
# @param max_weight float 0.25 Max weight per position range=0.1:0.5:0.01
# @param period int 20 Factor lookback days range=10:40:2
# @param candidates_keep int 10 Keep top-N candidates in rotation range=5:20:1
# @param take_profit_half float 0.08 Sell half at this profit range=0.04:0.20:0.01
# @param take_profit_full float 0.12 Full exit at this profit range=0.05:0.30:0.01
# @param stop_trailing float 0.05 Trailing stop ratio range=0.02:0.15:0.01
# @param adaptive_stop int 1 Volatility-adaptive stop (1) or fixed (0) range=0:1:1
# @param max_hold_days int 28 Max calendar hold days range=10:60:2
# @param max_orders_per_day int 6 Max orders per rebalance range=2:12:1
# @param drawdown_scale float 0.15 Portfolio drawdown to halve exposure range=0.05:0.30:0.01
# @param drawdown_cash float 0.22 Portfolio drawdown to go to cash range=0.10:0.40:0.01
# @param regime_strict int 1 Require MA20 above and rising range=0:1:1
# @param w_ma float 0.25 MA-structure weight range=0.0:0.6:0.05
# @param w_alpha float 0.15 CAPM-alpha weight range=0.0:0.4:0.05
# @param w_ar float 0.25 AR(1) momentum weight range=0.0:0.4:0.05
# @param w_vol float 0.15 Low-volatility weight range=0.0:0.4:0.05
# @param w_rev float 0.10 Reversal weight range=0.0:0.3:0.05
# @param w_liq float 0.10 Liquidity weight range=0.0:0.3:0.05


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


def initialize(context):
    context.set_universe(POOL)
    context.subscribe(frequency="1d", fields=["close", "volume"])
    context.set_warmup(120)
    context.set_benchmark("CNStock:300059.SZ")
    run_weekly(rebalance, weekday=1, time="09:35")
    g.peak_equity = 0.0
    g.entry_prices = {}
    g.entry_dates = {}
    g.partial_sold = {}
    g.last_scores = {}


def rebalance(context, data):
    holdings = int(context.params.get("holdings", 4))
    max_weight = float(context.params.get("max_weight", 0.25))
    period = int(context.params.get("period", 20))
    candidates_keep = int(context.params.get("candidates_keep", 10))
    take_profit_half = float(context.params.get("take_profit_half", 0.08))
    take_profit_full = float(context.params.get("take_profit_full", 0.12))
    stop_trailing = float(context.params.get("stop_trailing", 0.05))
    adaptive_stop = int(context.params.get("adaptive_stop", 1))
    max_hold_days = int(context.params.get("max_hold_days", 28))
    max_orders = int(context.params.get("max_orders_per_day", 6))
    drawdown_scale = float(context.params.get("drawdown_scale", 0.15))
    drawdown_cash = float(context.params.get("drawdown_cash", 0.22))
    regime_strict = int(context.params.get("regime_strict", 1))

    w_ma = float(context.params.get("w_ma", 0.25))
    w_alpha = float(context.params.get("w_alpha", 0.15))
    w_ar = float(context.params.get("w_ar", 0.25))
    w_vol = float(context.params.get("w_vol", 0.15))
    w_rev = float(context.params.get("w_rev", 0.10))
    w_liq = float(context.params.get("w_liq", 0.10))

    today = str(context.current_dt)[:10]
    equity = float(context.portfolio.total_value)
    cash = float(context.portfolio.available_cash)
    if equity > g.peak_equity:
        g.peak_equity = equity
    drawdown = (g.peak_equity - equity) / g.peak_equity if g.peak_equity > 0 else 0.0

    holdings_now = [symbol for symbol in POOL if get_position(symbol).amount > 0]

    # Portfolio drawdown gate.
    if drawdown > drawdown_cash:
        for symbol in holdings_now:
            order_target_percent(symbol, 0.0, reason="drawdown_cash")
        return
    risk_scale = 0.5 if drawdown > drawdown_scale else 1.0

    # Build the pool equal-weight market proxy (Eastmoney daily closes).
    market_frame = data.history(POOL, count=period + 70, fields=["close"])
    closes = {}
    for symbol, frame in market_frame.items():
        series = pd.to_numeric(frame["close"], errors="coerce").dropna()
        if len(series) >= period + 20:
            closes[symbol] = series
    if len(closes) < 5:
        return
    market = pd.DataFrame(closes).mean(axis=1, skipna=True)
    market_returns = market.pct_change().dropna()
    market_ma20 = market.rolling(20).mean()
    regime_ok = float(market.iloc[-1]) > float(market_ma20.iloc[-1])
    if regime_strict == 1:
        reference = market_ma20.iloc[-6] if len(market_ma20) >= 6 else market_ma20.iloc[0]
        regime_ok = regime_ok and float(market_ma20.iloc[-1]) > float(reference)

    orders_placed = 0

    # ---- Manage existing holdings: take profit / max hold (trailing stop is
    # handled automatically by the platform protection engine). ----
    for symbol in holdings_now:
        if orders_placed >= max_orders:
            break
        price = data.current(symbol, "close")
        entry = g.entry_prices.get(symbol, 0.0)
        if price <= 0 or entry <= 0:
            continue
        profit = price / entry - 1.0
        entry_date = g.entry_dates.get(symbol, "")
        hold_days = 0
        if entry_date:
            try:
                from datetime import datetime
                hold_days = (datetime.strptime(today, "%Y-%m-%d") - datetime.strptime(entry_date, "%Y-%m-%d")).days
            except Exception:
                hold_days = 0

        if take_profit_full > 0 and profit >= take_profit_full:
            order_target_percent(symbol, 0.0, reason="take_profit_full")
            orders_placed += 1
            g.entry_prices[symbol] = 0.0
            continue
        if profit >= take_profit_half and not g.partial_sold.get(symbol, False):
            position = get_position(symbol)
            current_pct = (position.amount * price) / equity if equity > 0 else 0.0
            order_target_percent(symbol, current_pct * 0.5, reason="take_profit_half")
            orders_placed += 1
            g.partial_sold[symbol] = True
            continue
        if hold_days >= max_hold_days:
            order_target_percent(symbol, 0.0, reason="max_hold_exit")
            orders_placed += 1
            g.entry_prices[symbol] = 0.0

    # Market regime filter: pause new entries below a flat/falling MA20.
    if not regime_ok:
        return

    # ---- Score candidates. ----
    scores = {}
    for symbol in POOL:
        if get_position(symbol).amount > 0:
            continue
        result = _score_symbol(data, symbol, market_returns, period)
        if result is None:
            continue
        score, price, beta = result
        total_score = (
            w_ma * score[0]
            + w_alpha * score[1]
            + w_ar * score[2]
            + w_vol * score[3]
            + w_rev * score[4]
            + w_liq * score[5]
        )
        scores[symbol] = {"total": total_score, "price": price, "beta": beta}

    if len(scores) < 2:
        return
    g.last_scores = scores

    ranked = sorted(scores.items(), key=lambda item: item[1]["total"], reverse=True)
    candidates = [symbol for symbol, _ in ranked[:candidates_keep]]

    # ---- Rotation: sell holdings that fell out of the candidate list. ----
    for symbol in holdings_now:
        if symbol not in candidates:
            if orders_placed >= max_orders:
                break
            order_target_percent(symbol, 0.0, reason="rotation_exit")
            orders_placed += 1
            g.entry_prices[symbol] = 0.0

    # ---- Buy top-ranked names. ----
    buy_list = [symbol for symbol, _ in ranked[:holdings] if get_position(symbol).amount <= 0]
    if not buy_list:
        return
    target_weight = min(max_weight, 0.90 / len(buy_list)) * risk_scale
    stop_pct = stop_trailing
    if adaptive_stop == 1:
        vol_sample = _volatility_sample(data, buy_list[0], period)
        if vol_sample > 0:
            stop_pct = max(0.05, min(0.18, 1.2 * vol_sample * math.sqrt(period)))

    for symbol in buy_list:
        if orders_placed >= max_orders:
            break
        price = scores[symbol]["price"]
        if price <= 0:
            continue
        order_target_percent(
            symbol,
            target_weight,
            reason="factor_entry",
            stop_loss_pct=stop_pct,
            trailing_stop_pct=stop_pct,
            trailing_activation_pct=max(0.02, stop_pct * 0.6),
        )
        orders_placed += 1
        g.entry_prices[symbol] = price
        g.entry_dates[symbol] = today
        g.partial_sold[symbol] = False


def _score_symbol(data, symbol, market_returns, period):
    try:
        frame = data.history(symbol, count=period + 60, fields=["close", "volume"])
    except Exception:
        return None
    if frame is None or len(frame) < period + 20:
        return None
    close = pd.to_numeric(frame["close"], errors="coerce").dropna()
    volume = pd.to_numeric(frame["volume"], errors="coerce").dropna()
    if len(close) < period + 20 or len(volume) < period + 10:
        return None

    price = float(close.iloc[-1])
    if price <= 0 or price != price:
        return None

    ma5 = close.rolling(5).mean()
    ma10 = close.rolling(10).mean()
    ma20 = close.rolling(20).mean()

    # Trend-momentum gate from V2: price must stay above MA20.
    if float(ma20.iloc[-1]) > 0 and float(close.iloc[-1]) <= float(ma20.iloc[-1]):
        return None

    # MA-structure score (ported from the V2 "Transformer" proxy).
    v1 = (ma5.iloc[-1] - ma10.iloc[-1]) / ma10.iloc[-1] if ma10.iloc[-1] > 0 else 0.0
    v2 = (ma10.iloc[-1] - ma20.iloc[-1]) / ma20.iloc[-1] if ma20.iloc[-1] > 0 else 0.0
    v3 = (price - ma20.iloc[-1]) / ma20.iloc[-1] if ma20.iloc[-1] > 0 else 0.0
    ma_score = _sigmoid((v1 + v2 + 0.5 * v3) * 2.0 * 5.0)

    returns = close.pct_change().dropna()
    market_aligned = market_returns.reindex(returns.index)
    both = pd.concat([returns, market_aligned], axis=1, keys=["r", "m"]).dropna()
    if len(both) < period:
        return None
    r = both["r"]
    m = both["m"]

    window = min(45, len(r))
    rs = r.iloc[-window:]
    ms = m.iloc[-window:]
    var_m = float(ms.var()) if len(ms) > 2 else 0.0
    beta = float(rs.cov(ms) / var_m) if var_m > 1e-12 else 1.0
    alpha_daily = float(rs.mean() - beta * float(ms.mean()))
    alpha_score = _sigmoid(alpha_daily * 252.0 * 5.0)

    x = r.iloc[:-1]
    y = r.iloc[1:]
    var_x = float(x.var()) if len(x) > 1 else 0.0
    phi = float(y.cov(x) / var_x) if var_x > 1e-12 else 0.0
    phi = max(-0.99, min(0.99, phi))
    c = float(y.mean()) - phi * float(x.mean())
    ar_score = _sigmoid((c + phi * float(r.iloc[-1])) * 20.0 * 2.0)

    vol = float(r.ewm(alpha=0.06).var().iloc[-1] ** 0.5)
    if not math.isfinite(vol) or vol <= 0:
        vol = 0.01
    vol_score = 1.0 / (1.0 + vol * 50.0)

    roc5 = float(close.pct_change(5).iloc[-1]) if len(close) > 5 else 0.0
    rev_score = _sigmoid(-roc5 * 8.0)

    vol20 = float(volume.tail(20).mean()) if len(volume) >= 20 else 0.0
    vol5 = float(volume.tail(5).mean()) if len(volume) >= 5 else 0.0
    ratio = vol5 / vol20 if vol20 > 0 else 0.0
    liq_score = min(1.0, max(0.0, (ratio - 0.5) * 1.5))

    return ((ma_score, alpha_score, ar_score, vol_score, rev_score, liq_score), price, beta)


def _volatility_sample(data, symbol, period):
    try:
        frame = data.history(symbol, count=period + 5, fields=["close"])
    except Exception:
        return 0.0
    if frame is None or len(frame) < period + 2:
        return 0.0
    close = pd.to_numeric(frame["close"], errors="coerce").dropna()
    returns = close.pct_change().dropna().tail(period)
    if len(returns) < period:
        return 0.0
    value = float(returns.std())
    return value if math.isfinite(value) and value > 0 else 0.0


def _sigmoid(value):
    if value > 50.0:
        return 1.0
    if value < -50.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-value))
