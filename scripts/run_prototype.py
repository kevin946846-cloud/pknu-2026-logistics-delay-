"""프로토타입 전체 파이프라인.

    python scripts/run_prototype.py

시나리오 A(결제 승인 직후) / B(물류 인계 직후) 각각에 대해
  1) 시간 기반 분할 (train: 1/1~2/14, valid: 2/15~2/28, test: 3월)
  2) 4개 모델 비교 (경로 지연율 규칙, 로지스틱 회귀, 랜덤 포레스트, LightGBM)
  3) valid 로 임계값 선택 → train+valid 재학습 → test 평가
  4) LightGBM SHAP 요인 분석 + 조건별 지연율 표
결과는 outputs/ 에 저장된다.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.data import add_label, data_quality_report, load_raw, time_split  # noqa: E402
from src.evaluate import best_f1_threshold, evaluate  # noqa: E402
from src.explain import condition_table, shap_importance  # noqa: E402
from src.features import build_features, feature_lists  # noqa: E402
from src.models import LGB_PARAMS, RuleBaseline, fit_lgb, make_logreg, make_rf  # noqa: E402

import lightgbm as lgb  # noqa: E402


def run_scenario(df, scenario, out_dir):
    X_all = build_features(df, scenario)
    y_all = df["is_late"]
    num, cat = feature_lists(scenario)
    cols = num + cat
    X_all = X_all[cols]

    tr, va, te = time_split(df)
    Xtr, Xva, Xte = X_all.loc[tr.index], X_all.loc[va.index], X_all.loc[te.index]
    ytr, yva, yte = y_all.loc[tr.index], y_all.loc[va.index], y_all.loc[te.index]
    Xtrva, ytrva = pd.concat([Xtr, Xva]), pd.concat([ytr, yva])

    results = {}

    def run_sklearn_like(name, factory):
        m = factory().fit(Xtr, ytr)
        thr = best_f1_threshold(yva, m.predict_proba(Xva)[:, 1])
        m_full = factory().fit(Xtrva, ytrva)
        results[name] = evaluate(yte, m_full.predict_proba(Xte)[:, 1], thr)

    run_sklearn_like("rule_lane_rate", lambda: RuleBaseline())
    run_sklearn_like("logistic_regression", lambda: make_logreg(num, cat))
    run_sklearn_like("random_forest", lambda: make_rf(num, cat))

    # LightGBM: valid 로 조기 종료 → 같은 반복 수로 train+valid 재학습
    m = fit_lgb(Xtr, ytr, Xva, yva)
    best_iter = m.best_iteration_ or LGB_PARAMS["n_estimators"]
    thr = best_f1_threshold(yva, m.predict_proba(Xva)[:, 1])
    lgb_full = lgb.LGBMClassifier(**{**LGB_PARAMS, "n_estimators": best_iter}).fit(Xtrva, ytrva)
    p_te = lgb_full.predict_proba(Xte)[:, 1]
    results["lightgbm"] = evaluate(yte, p_te, thr)
    results["lightgbm"]["best_iteration"] = int(best_iter)

    # --- 요인 분석 ---
    imp = shap_importance(lgb_full, Xte, out_png=out_dir / f"shap_summary_{scenario}.png")
    imp.to_csv(out_dir / f"shap_importance_{scenario}.csv", index=False)

    # 테스트 주문별 위험 점수 (운영 대시보드/우선 점검 목록의 원형)
    pd.DataFrame({
        "order_id": df.loc[te.index, "order_id"],
        "risk_score": p_te,
        "is_late": yte.values,
    }).sort_values("risk_score", ascending=False).to_csv(
        out_dir / f"test_risk_scores_{scenario}.csv", index=False)

    return results, imp


def main():
    out_dir = config.OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    df = add_label(load_raw())
    quality = data_quality_report(df)
    print("[data]", json.dumps(quality, ensure_ascii=False))

    all_results = {"data_quality": quality}
    for scenario in ["A", "B"]:
        res, imp = run_scenario(df, scenario, out_dir)
        all_results[f"scenario_{scenario}"] = res
        print(f"\n=== Scenario {scenario} (test = 2018-03) ===")
        print(pd.DataFrame(res).T[[
            "roc_auc", "pr_auc", "f1", "precision@top10%", "recall@top10%", "lift@top10%"
        ]].round(3).to_string())
        print("Top SHAP features:", ", ".join(imp["feature"].head(8)))

    # 조건별 지연율 (전체 기간, 시나리오 A 피처 기준) — 보고서용 근거 표
    XA = build_features(df, "A")
    tables = {
        "lane_region": condition_table(df, XA, df["is_late"], "lane_region"),
        "customer_state": condition_table(df, XA, df["is_late"], "customer_state"),
        "promised_days": condition_table(df, XA, df["is_late"], "promised_days",
                                          bins=[0, 14, 21, 28, 35, 200]),
        "holidays_in_window": condition_table(df, XA, df["is_late"], "holidays_in_window"),
        "distance_km": condition_table(df, XA, df["is_late"], "distance_km",
                                       bins=[-1, 1, 500, 1000, 2000, 5000]),
    }
    with pd.ExcelWriter(out_dir / "condition_tables.xlsx") as w:
        for name, t in tables.items():
            t.to_excel(w, sheet_name=name)

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved results to {out_dir}")


if __name__ == "__main__":
    main()
