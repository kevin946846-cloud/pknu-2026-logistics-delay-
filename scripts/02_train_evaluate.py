"""모델 선택(롤링 CV) → 3월 테스트(학습 방식 3종 비교) → 피처 구성 비교 → 요인 분석.

    python scripts/02_train_evaluate.py

출력
  outputs/cv_results.csv          롤링 CV 폴드별 성능 (모델 선택 근거)
  outputs/test_results.csv        3월 테스트: 모델 × 학습 방식(oracle/static/weekly)
  outputs/ablation.csv            피처 구성 비교 (LightGBM, 주간 재학습)
  outputs/predictions_{A,B}.csv   3월 주문별 위험 점수 (대응 방안 시뮬레이션 입력)
  outputs/shap_importance_{A,B}.csv, condition_tables.xlsx
  docs/figures/*.png
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.data import add_label, data_quality_report, load_raw  # noqa: E402
from src.evaluate import evaluate, evaluate_within_periods  # noqa: E402
from src.explain import condition_table, shap_importance  # noqa: E402
from src.features import build_features, feature_lists  # noqa: E402
from src.models import (LGB_PARAMS, lgb_fitter, lgb_for, make_logreg, make_rf,  # noqa: E402
                        rule_fitter, sk_fitter)
from src.plotting import COLORS, plt, save  # noqa: E402
from src.validation import (period_mask, rank_average, rank_average_within, rolling_cv,  # noqa: E402
                            survival_cv, survival_test_predictions, test_predictions, train_mask_at)

OUT = config.OUTPUT_DIR
FIG = config.ROOT / "docs" / "figures"

# 매주 바뀌는 '최근 주문량'은 물류 부하보다 시기 자체를 대리할 위험이 있어 최종 모델에서 제외
DRIFT_PROXIES = ("orders_prev_7d", "orders_prev_7d_to_customer_state")
# 최종 피처 구성 (롤링 CV + 3월 주간 평가로 선택, ablation.csv 참고)
FINAL_SETS = {"A": dict(realtime=False, drop=DRIFT_PROXIES),
              "B": dict(realtime=True, drop=DRIFT_PROXIES)}
# 생존 모델은 배송 중 주문으로 현재 상황을 직접 학습하므로 실시간 집계 피처가 필요 없다 (CV에서 오히려 저하)
SURV_SET = dict(realtime=False, drop=DRIFT_PROXIES)
V01_PARAMS = {k: v for k, v in LGB_PARAMS.items() if k != "n_estimators"}


def model_zoo(num, cat, sc, with_grid=False):
    zoo = {
        "rule_lane_rate": rule_fitter(),
        "logistic_regression": sk_fitter(make_logreg, num, cat),
        "random_forest": sk_fitter(make_rf, num, cat),
        "lightgbm": lgb_for(sc),
    }
    if with_grid:
        zoo.update({
            "lightgbm_reg_500": lgb_fitter(500),
            "lightgbm_reg_1000": lgb_fitter(1000),
            "lightgbm_v01_params_300": lgb_fitter(300, V01_PARAMS),
        })
    return zoo


def main():
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    df = add_label(load_raw())
    y = df["is_late"]
    te = period_mask(df, config.TEST_START, config.TEST_END)
    week = pd.cut(df.loc[te, "order_purchase_timestamp"],
                  pd.to_datetime(config.WEEKLY_RETRAIN_STARTS[:-1] + [config.TEST_END]),
                  right=False).astype(str).values  # 3/29~31 은 마지막 주에 합침
    summary = {"data_quality": data_quality_report(df)}

    feats = {sc: build_features(df, sc, realtime=True) for sc in "AB"}
    cv_all, test_rows, abl_rows = [], [], []

    for sc in "AB":
        Xf = feats[sc]
        num, cat = feature_lists(sc, **FINAL_SETS[sc])
        X = Xf[num + cat]

        # 1) 롤링 CV — 모델 선택
        cv, oof = rolling_cv(df, X, y, model_zoo(num, cat, sc, with_grid=True))
        ns, cs = feature_lists(sc, **SURV_SET)
        XS = Xf[ns + cs]
        cv_s, oof_s = survival_cv(df, XS, y, sc)
        ens_rows = []
        for fold, g in oof[oof["model"] == "lightgbm"].groupby("fold"):
            ps = oof_s[oof_s["fold"] == fold].loc[g.index, "p"].values
            w = config.ENSEMBLE_LGB_WEIGHT[sc]
            r = evaluate(g["y"].values, rank_average(g["p"].values, ps, weights=[w, 1 - w]), threshold=0.5)
            r.update(model="ensemble_lgb_survival", fold=fold, ece=np.nan, brier=np.nan, mean_pred=np.nan)
            ens_rows.append(r)
        cv = pd.concat([cv, cv_s, pd.DataFrame(ens_rows)])
        cv["scenario"] = sc
        cv_all.append(cv)

        # 2) 3월 테스트 — 학습 방식 비교
        preds = pd.DataFrame({"order_id": df.loc[te, "order_id"], "week": week, "is_late": y[te].values},
                             index=X.index[te])
        for name, fit in model_zoo(num, cat, sc).items():
            for prot in ["oracle", "static", "weekly"]:
                if name == "rule_lane_rate" and prot != "weekly":
                    continue
                p = test_predictions(df, X, y, fit, prot)
                r = {"scenario": sc, "model": name, "protocol": prot}
                r.update(evaluate(y[te], p.values, threshold=0.5))
                r.update(evaluate_within_periods(y[te], p.values, week))
                test_rows.append(r)
                if prot == "weekly":
                    preds[f"p_{name}"] = p.values
                if prot == "oracle" and name == "lightgbm":
                    preds["p_lightgbm_oracle"] = p.values
        for prot in ["static", "weekly"]:
            p = survival_test_predictions(df, XS, sc, prot)
            r = {"scenario": sc, "model": "survival_aft", "protocol": prot}
            r.update(evaluate(y[te], p.values, threshold=0.5))
            r.update(evaluate_within_periods(y[te], p.values, week))
            test_rows.append(r)
        preds["p_survival_aft"] = p.values  # weekly
        w = config.ENSEMBLE_LGB_WEIGHT[sc]
        preds["p_ensemble"] = rank_average_within(week, preds["p_lightgbm"], preds["p_survival_aft"],
                                                  weights=[w, 1 - w])
        r = {"scenario": sc, "model": "ensemble_lgb_survival", "protocol": "weekly"}
        r.update(evaluate(y[te], preds["p_ensemble"].values, threshold=0.5))
        r.update(evaluate_within_periods(y[te], preds["p_ensemble"].values, week))
        r.update(ece=np.nan, brier=np.nan, mean_pred=np.nan)  # 순위 점수이므로 확률 지표 제외
        test_rows.append(r)
        rng = np.random.default_rng(config.SEED)
        preds["p_random"] = rng.random(len(preds))
        preds.to_csv(OUT / f"predictions_{sc}.csv", index=False)

        # 3) 피처 구성 비교 (LightGBM, 주간 재학습)
        for label, kw in {"기본": dict(realtime=False), "기본−주문량": dict(realtime=False, drop=DRIFT_PROXIES),
                          "기본+실시간": dict(realtime=True),
                          "기본+실시간−주문량": dict(realtime=True, drop=DRIFT_PROXIES)}.items():
            n2, c2 = feature_lists(sc, **kw)
            p = test_predictions(df, Xf[n2 + c2], y, lgb_for(sc), "weekly")
            r = {"scenario": sc, "feature_set": label, "n_features": len(n2) + len(c2)}
            r.update(evaluate(y[te], p.values, 0.5))
            r.update(evaluate_within_periods(y[te], p.values, week))
            abl_rows.append(r)

        # 4) 요인 분석 — 4/1 시점 확정 라벨 전체로 학습한 모델의 SHAP (설명용, 평가와 분리)
        tr_all = train_mask_at(df, config.TEST_END)
        m_all = lgb_for(sc)(X[tr_all], y[tr_all])
        imp = shap_importance(m_all, X[te], out_png=FIG / f"shap_summary_{sc}.png", max_display=15)
        imp.to_csv(OUT / f"shap_importance_{sc}.csv", index=False)
        summary[f"top_features_{sc}"] = imp["feature"].head(10).tolist()

    cv = pd.concat(cv_all)
    cv.to_csv(OUT / "cv_results.csv", index=False)
    test = pd.DataFrame(test_rows)
    test.to_csv(OUT / "test_results.csv", index=False)
    abl = pd.DataFrame(abl_rows)
    abl.to_csv(OUT / "ablation.csv", index=False)

    show = ["roc_auc", "pr_auc", "precision@top10%"]
    print("=== 롤링 CV (평균) ===")
    print(cv.groupby(["scenario", "model"])[show + ["ece"]].mean().round(3).to_string())
    print("\n=== 3월 테스트 ===")
    print(test.sort_values(["scenario", "protocol"]).set_index(["scenario", "model", "protocol"])[
        ["wk_roc_auc", "wk_pr_auc", "wk_precision@top10%", "wk_lift@top10%", "roc_auc", "ece", "mean_pred"]
    ].round(3).to_string())
    print("\n=== 피처 구성 비교 (LightGBM, 주간 재학습) ===")
    print(abl.set_index(["scenario", "feature_set"])[
        ["wk_roc_auc", "wk_pr_auc", "wk_precision@top10%", "ece", "mean_pred"]].round(3).to_string())

    # --- 그림: 학습 방식별 성능 ---
    lg = test[test["model"] == "lightgbm"].set_index(["scenario", "protocol"])["wk_roc_auc"]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    protos = ["static", "weekly", "oracle"]
    labels = ["3/1 한 번 학습", "매주 재학습 (채택)", "미래 라벨 사용\n(실제 운영 불가, 상한)"]
    xs = np.arange(3)
    for i, sc in enumerate("AB"):
        vals = [lg[(sc, p)] for p in protos]
        bars = ax.bar(xs + (i - 0.5) * 0.36, vals, 0.36, color=COLORS[sc],
                      label="A 승인 직후" if sc == "A" else "B 인계 직후")
        ax.bar_label(bars, fmt="%.3f", fontsize=8)
    ax.set_xticks(xs, labels)
    ax.set_ylim(0.6, 0.8)
    ax.set_ylabel("주별 ROC-AUC (3월 평균)")
    ax.legend(fontsize=8, loc="upper left")
    save(fig, FIG / "protocol_comparison.png")

    # --- 그림: 최종 모델 비교 (매주 재학습) ---
    wk = test[test["protocol"] == "weekly"].set_index(["scenario", "model"])
    models = [("rule_lane_rate", "경로 규칙"), ("logistic_regression", "로지스틱"), ("random_forest", "랜덤포레스트"),
              ("lightgbm", "LightGBM"), ("survival_aft", "생존분석"), ("ensemble_lgb_survival", "앙상블")]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for j, (metric, title) in enumerate([("wk_roc_auc", "주별 ROC-AUC"), ("wk_precision@top10%", "매주 상위 10% 정밀도")]):
        xs = np.arange(len(models))
        for i, sc in enumerate("AB"):
            vals = [wk.loc[(sc, m), metric] for m, _ in models]
            bars = ax[j].bar(xs + (i - 0.5) * 0.38, vals, 0.38, color=COLORS[sc],
                             label="A 승인 직후" if sc == "A" else "B 인계 직후")
            ax[j].bar_label(bars, fmt="%.3f", fontsize=6.5)
        ax[j].set_xticks(xs, [n for _, n in models], fontsize=8)
        ax[j].set_title(title)
        ax[j].set_ylim(0.6 if metric == "wk_roc_auc" else 0.2, None)
    ax[0].legend(fontsize=8, loc="upper left")
    save(fig, FIG / "model_comparison.png")

    # --- 그림: 확률 보정 (B, 실시간 피처 유무) ---
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    wk_counts = pd.DataFrame({"week": week, "actual_late": y[te].values})
    for label, kw, col in [("LightGBM 기본", dict(realtime=False, drop=DRIFT_PROXIES), COLORS["rule"]),
                           ("LightGBM + 실시간 피처", FINAL_SETS["B"], COLORS["B"]),
                           ("생존분석 (채택)", "survival", COLORS["oracle"])]:
        if kw == "survival":
            n2, c2 = feature_lists("B", **SURV_SET)
            p = survival_test_predictions(df, feats["B"][n2 + c2], "B", "weekly").values
        else:
            n2, c2 = feature_lists("B", **kw)
            p = test_predictions(df, feats["B"][n2 + c2], y, lgb_for("B"), "weekly").values
        wk_counts[f"expected_{label}"] = p
        yy = y[te].values
        order = np.argsort(p)
        xs_, ys_ = zip(*[(p[b].mean(), yy[b].mean()) for b in np.array_split(order, 10)])
        ax.plot(xs_, ys_, "o-", color=col, label=f"{label} (평균 예측 {p.mean():.2f})")
    ax.plot([0, 0.7], [0, 0.7], "k--", lw=1)
    ax.set_xlabel("예측 지연 확률 (10분위 평균)")
    ax.set_ylabel("실제 지연율")
    ax.set_title(f"B 시나리오 확률 보정 — 3월 실제 지연율 {y[te].mean():.2f}", fontsize=10)
    ax.legend(fontsize=8)
    save(fig, FIG / "calibration_B.png")
    # 주별 예상 지연 건수(확률 합) vs 실제 — 대응 인력 배치 계획에 쓰는 값
    wk_counts.groupby("week").sum().round(0).to_csv(OUT / "weekly_expected_late_B.csv")
    print("\n=== 주별 예상 지연 건수 vs 실제 (B) ===")
    print(wk_counts.groupby("week").sum().round(0).to_string())

    # --- 조건별 지연율 표 ---
    XA = feats["A"]
    tables = {
        "lane_region": condition_table(df, XA, y, "lane_region"),
        "customer_state": condition_table(df, XA, y, "customer_state"),
        "promised_days": condition_table(df, XA, y, "promised_days", bins=[0, 14, 21, 28, 35, 200]),
        "distance_km": condition_table(df, XA, y, "distance_km", bins=[-1, 1, 500, 1000, 2000, 5000]),
        "handover_days": condition_table(df, feats["B"], y, "handover_days", bins=[-10, 1, 2, 3, 5, 7, 100]),
    }
    with pd.ExcelWriter(OUT / "condition_tables.xlsx") as w:
        for name, t in tables.items():
            t.to_excel(w, sheet_name=name)

    with open(OUT / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\nTop features:", json.dumps({k: v for k, v in summary.items() if k.startswith("top")},
                                        ensure_ascii=False))


if __name__ == "__main__":
    main()
