"""离线单元测试：直接导入部署策略文件，验证纯函数逻辑。"""

from __future__ import annotations

import datetime
import importlib.util
import os

import numpy as np
import pandas as pd


def load_strategy():
    path = os.path.join(os.path.dirname(__file__), "quantdinger_strategy.py")
    spec = importlib.util.spec_from_file_location("quantdinger_strategy", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


qs = load_strategy()


def make_frame(days=120, seed=7):
    idx = pd.date_range("2024-01-01", periods=days, freq="B")
    rng = np.random.default_rng(seed)
    close = pd.Series(10 + np.cumsum(rng.normal(0, 0.05, days)), index=idx)
    high = close * (1 + np.abs(rng.normal(0, 0.01, days)))
    low = close * (1 - np.abs(rng.normal(0, 0.01, days)))
    open_ = close.shift(1).fillna(close.iloc[0])
    volume = pd.Series(rng.integers(1_000_000, 5_000_000, days), index=idx)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume})


class FakeData:
    def history(self, symbol, count=90, fields=None):
        frame = make_frame()
        if fields:
            frame = frame[[field for field in fields if field in frame.columns]]
        return frame.tail(count)

    def current(self, symbol, field="close", default=0.0):
        frame = self.history(symbol, count=1, fields=[field])
        return float(frame.iloc[-1][field]) if not frame.empty else default


def test_sigmoid():
    assert abs(qs._sigmoid(0.0) - 0.5) < 1e-9
    assert qs._sigmoid(100.0) == 1.0
    assert qs._sigmoid(-100.0) == 0.0


def test_rank():
    ranked = qs._rank_map({"a": 3.0, "b": 1.0, "c": 2.0})
    assert ranked == {"b": 0, "c": 1, "a": 2}
    assert qs._norm_rank(0, 4) == 1.0
    assert qs._norm_rank(3, 4) == 0.0


def test_features():
    features = qs.compute_features(FakeData(), "CNStock:000725.SZ")
    assert features is not None
    for key in ("momentum20", "ma_structure", "rv20", "obv_slope", "above_ma20"):
        assert key in features


def test_regime():
    close = make_frame()["close"]
    returns = close.pct_change().dropna()
    regime, vol, breadth, cvar = qs.detect_regime(close, returns)
    assert regime in ("bull", "bear", "sideway")
    assert vol in ("high", "low")
    assert 0.0 <= breadth <= 1.0
    assert cvar <= 0.0


def test_star():
    assert qs.star_rating(0.8)[0] == 5
    assert qs.star_rating(0.5)[0] == 3
    assert qs.star_rating(0.1)[0] == 1


def test_risk():
    target = qs.position_target("bear", "high", -0.05, 4, 0.28)
    assert 0.0 < target <= 0.28
    stop = qs.stop_from_features({"atr_pct": 0.02})
    assert stop >= qs.STOP_MIN


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"全部 {len(tests)} 项测试通过")
