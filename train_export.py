"""离线训练与参数导出（优化层）。

可选依赖：scikit-learn（pip install scikit-learn）。
无依赖时使用启发式先验权重并导出，保证部署策略开箱即用。
输出：打印可直接粘贴到 quantdinger_strategy.py 顶部的 MODEL_WEIGHTS 常量。
"""

from __future__ import annotations

import json


PRIOR_WEIGHTS = {
    "momentum": 0.25,
    "trend": 0.25,
    "lowvol": 0.15,
    "reversal": 0.10,
    "volume": 0.10,
    "alpha": 0.15,
}


def load_training_frame():
    """加载训练数据（K 线 + 标签）。

    生产环境可改为：akshare/tushare 下载 A 股日线 → 计算因子 → 未来 N 日收益标签。
    此处返回 None，代表使用先验权重。
    """
    try:
        import akshare  # noqa: F401
    except ImportError:
        return None
    return None


def train():
    """训练线性/树模型并返回权重；无数据时回退先验。"""
    frame = load_training_frame()
    if frame is None:
        print("未检测到训练数据，使用启发式先验权重。")
        return dict(PRIOR_WEIGHTS)

    # 示例：逻辑回归拟合（需要 sklearn 与特征矩阵 X、标签 y）
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier
    except ImportError as exc:
        raise SystemExit("需要 scikit-learn：pip install scikit-learn") from exc

    # X = frame[FEATURE_COLUMNS].values
    # y = (frame["future_return"] > 0).astype(int)
    # model = LogisticRegression(C=1.0).fit(X, y)
    # weights = dict(zip(FEATURE_COLUMNS, model.coef_[0]))
    return dict(PRIOR_WEIGHTS)


if __name__ == "__main__":
    weights = train()
    print("MODEL_WEIGHTS = " + json.dumps(weights, ensure_ascii=False, indent=4))
