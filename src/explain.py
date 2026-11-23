"""지연 요인 분석: SHAP 기여도 + 조건별 지연율 표."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


def shap_importance(model, X, out_png=None, max_display=20):
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X)
    if isinstance(sv, list):  # 구버전 호환
        sv = sv[1]
    imp = (
        pd.DataFrame({"feature": X.columns, "mean_abs_shap": np.abs(sv).mean(axis=0)})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    if out_png:
        plt.figure()
        shap.summary_plot(sv, X, max_display=max_display, show=False)
        plt.tight_layout()
        plt.savefig(out_png, dpi=150, bbox_inches="tight")
        plt.close()
    return imp


def condition_table(df, X, y, col, bins=None, min_count=30):
    s = X[col]
    if bins is not None:
        s = pd.cut(s, bins=bins)
    t = (
        pd.DataFrame({col: s.astype(str), "late": np.asarray(y)})
        .groupby(col)["late"].agg(late_rate="mean", n="size")
        .query("n >= @min_count")
        .sort_values("late_rate", ascending=False)
    )
    t["late_rate"] = t["late_rate"].round(4)
    return t
