"""미래 기간 검증 (같은 Olist 원천, 외부 공개 데이터 사용): 처음 보는 기간(2018-04-02 ~ 08-26, 21주)에 최종 모델·설정을 그대로 적용한다.

    bash scripts/00_fetch_olist.sh               # 원본 Olist 공개 데이터 (최초 1회)
    python scripts/13_external_validation.py     # 약 5분

[외부 공개 데이터] Brazilian E-Commerce Public Dataset by Olist (Kaggle olistbr/brazilian-ecommerce, CC BY-NC-SA 4.0)
- 대회 데이터의 원천과 같은 데이터셋이다. 같은 기준(배송 완료, 날짜 결측 없음)으로 2018-01~08 주문을 재구성하고,
  1~3월이 대회 데이터 20,627건과 17개 컬럼 모두 일치하는지 먼저 확인한다.
- 모델·피처·하이퍼파라미터·앙상블 가중치·학습 규칙(매주 월요일 재학습, 확정 라벨만, 워밍업)은 모두 대회 데이터로
  정한 그대로 쓴다. 재조정하지 않는다.
- 비교 모델(경로 규칙, 단순 4-피처, LightGBM, 생존 모델)도 같은 데이터·분할·지표로 평가한다 (대회 외부 데이터 규정).
- 확인용으로 같은 코드로 3월(대회 테스트 기간)도 다시 계산해, 보고된 값과 같은지 본다.

출력: outputs/ext_validation.csv, ext_validation_weekly.csv, ext_validation_capture.csv, ext_summary.json
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.data import add_label  # noqa: E402
from src.evaluate import evaluate_within_periods  # noqa: E402
from src.external import build_competition_format, load_tables, verify_against_competition  # noqa: E402
from src.features import build_features, feature_lists  # noqa: E402
from src.models import make_logreg  # noqa: E402
from src.robustness import weekly_rolling_scores  # noqa: E402
from src.validation import period_mask, train_mask_at  # noqa: E402

OUT = config.OUTPUT_DIR
DRIFT = ("orders_prev_7d", "orders_prev_7d_to_customer_state")
LGB_SETS = {"A": dict(realtime=False, drop=DRIFT), "B": dict(realtime=True, drop=DRIFT)}
SURV_SET = dict(realtime=False, drop=DRIFT)
SIMPLE = ["promised_days", "distance_km", "same_state", "kn_cs_late_rate"]
PERIODS = {
    "2018-03 (대회 테스트, 확인용)": (config.WEEKLY_RETRAIN_STARTS, config.TEST_END),  # 본문과 같은 5회 재학습
    "2018-04~08 (미래 기간 검증, 21주)": (list(pd.date_range("2018-04-02", "2018-08-20", freq="7D").strftime("%Y-%m-%d")),
                                  "2018-08-27"),
}
MODELS = {"rule_lane_rate": "경로 규칙", "simple_4feat": "단순 4-피처", "lightgbm": "LightGBM",
          "survival_aft": "생존 모델", "ensemble": "앙상블 (최종)"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def simple_scores(df, X, starts, end):
    """단순 4-피처 로지스틱 (클래스 가중 없음, 11_review_checks 와 같은 설정), 매주 재학습."""
    y = df["is_late"]
    out = []
    for s, e in zip(list(starts), list(starts[1:]) + [end]):
        wk = period_mask(df, s, e)
        if not wk.sum():
            continue
        tr = train_mask_at(df, s)
        m = make_logreg(SIMPLE, [])
        m.set_params(clf__class_weight=None)
        out.append(pd.Series(m.fit(X.loc[tr, SIMPLE], y[tr]).predict_proba(X.loc[wk, SIMPLE])[:, 1],
                             index=X.index[wk]))
    return pd.concat(out)


def main():
    OUT.mkdir(exist_ok=True)
    t = load_tables()
    df = add_label(build_competition_format(t, start="2018-01-01", end="2018-09-01"))
    comp = pd.read_csv(config.RAW_PATH, parse_dates=config.DATE_COLS)
    ver = verify_against_competition(df, comp)
    exact = all(v == 1.0 for k, v in ver.items() if k not in ("competition_rows", "matched_rows"))
    log(f"재구성 검증: {ver['matched_rows']}/{ver['competition_rows']}건, 17개 컬럼 모두 일치 = {exact}")
    monthly = df.groupby(df["order_purchase_timestamp"].dt.to_period("M"))["is_late"].agg(["size", "mean"])
    monthly.columns = ["orders", "late_rate"]
    log("월별 주문 수·지연율\n" + monthly.round(3).to_string())

    rows, weekly, capture = [], [], []
    for sc in "AB":
        log(f"피처 {sc} ({len(df):,}건)")
        X = build_features(df, sc, realtime=True)
        nl, cl = feature_lists(sc, **LGB_SETS[sc])
        ns, cs = feature_lists(sc, **SURV_SET)
        for period, (starts, end) in PERIODS.items():
            log(f"{sc} | {period}")
            s = weekly_rolling_scores(df, X[nl + cl], X[ns + cs], sc, starts, end)
            s["simple_4feat"] = simple_scores(df, X, starts, end).reindex(s.index).values
            if period.startswith("2018-03"):
                # 본문(02_train_evaluate)과 같게: 3/29에도 재학습하되, 평가는 3/29~31을 3/22 주에 합쳐 4개 주로 한다
                s["week"] = s["week"].replace("2018-03-29", "2018-03-22")
            rng = np.random.default_rng(config.SEED)
            s["random"] = rng.random(len(s))
            for m, name in MODELS.items():
                r = evaluate_within_periods(s["y"].values, s[m].values, s["week"].values)
                rows.append({"scenario": sc, "period": period, "model": name, "orders": len(s),
                             "late_rate": s["y"].mean(), **r})
            for m in ["ensemble", "rule_lane_rate", "random"]:
                flag = np.zeros(len(s), bool)
                for _, g in s.groupby("week"):
                    n = max(1, int(round(len(g) * 0.10)))
                    flag[s.index.get_indexer(g[m].sort_values(ascending=False).index[:n])] = True
                capture.append({"scenario": sc, "period": period, "policy": m, "flagged": int(flag.sum()),
                                "late_caught": int((flag & (s["y"].values == 1)).sum()), "total_late": int(s["y"].sum())})
            if period.startswith("2018-04"):
                for wk, g in s.groupby("week"):
                    weekly.append({"scenario": sc, "week": wk, "orders": len(g), "late_rate": g["y"].mean(),
                                   **{MODELS[m]: roc_auc_score(g["y"], g[m]) for m in MODELS}})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "ext_validation.csv", index=False)
    pd.DataFrame(weekly).to_csv(OUT / "ext_validation_weekly.csv", index=False)
    cap = pd.DataFrame(capture)
    cap.to_csv(OUT / "ext_validation_capture.csv", index=False)
    show = ["wk_roc_auc", "wk_pr_auc", "wk_precision@top10%", "late_rate"]
    log("결과\n" + res.set_index(["scenario", "period", "model"])[show].round(3).to_string())
    log("상위 10% 점검 포착\n" + cap.to_string(index=False))
    wk = pd.DataFrame(weekly)
    for sc in "AB":
        g = wk[wk["scenario"] == sc]
        log(f"{sc} 21주 중 앙상블이 경로 규칙보다 높은 주: {(g['앙상블 (최종)'] > g['경로 규칙']).sum()}/{len(g)}, "
            f"LightGBM보다 높은 주: {(g['앙상블 (최종)'] > g['LightGBM']).sum()}/{len(g)}, "
            f"단순 4-피처보다 높은 주: {(g['앙상블 (최종)'] > g['단순 4-피처']).sum()}/{len(g)}")
    summary = {"reconstruction": {"matched_rows": ver["matched_rows"], "competition_rows": ver["competition_rows"],
                                  "all_columns_exact": exact},
               "monthly": {str(k): v for k, v in monthly.round(4).to_dict("index").items()}}
    (OUT / "ext_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log("완료")


if __name__ == "__main__":
    main()
