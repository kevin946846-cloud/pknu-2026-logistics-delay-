"""원본 Olist 공개 데이터를 이용한 외부 검증과 성능 향상 실험 (대회 데이터만 쓰는 01~05와 분리).

    bash scripts/00_fetch_olist.sh               # 원본 데이터 받기 (최초 1회)
    python scripts/06_external_validation.py     # 약 15~25분

⚠ 대회 규정에서 외부 데이터 사용 가능 여부를 확인할 것.

0) 재현성: 원본으로 재구성한 데이터가 대회 데이터 20,627건을 100% 재현하는지
1) 외부 검증: 처음 보는 기간(2018-04-02 ~ 08-26, 21주)에서 최종 방법 성능 (재튜닝 없음)
2) 성능 향상: [학습 이력 2018-01 시작 vs 2017-01 시작] × [기본 피처 vs + 판매자 이력·출고 기한 등]
   → 2018년 3월(대회 테스트 기간)과 4~8월 각각 평가
3) 문제 정의 보강: 지연이 리뷰 점수에 미치는 영향, 배송 완료 주문만 쓰는 데 따른 선택 편향
출력: outputs/ext_*.csv, docs/figures/ext_*.png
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
from src.external import (EXTRA_COLS, build_competition_format, extra_order_features,  # noqa: E402
                          load_tables, seller_history_features, verify_against_competition)
from src.features import build_features, feature_lists  # noqa: E402
from src.plotting import COLORS, plt, save  # noqa: E402
from src.robustness import weekly_rolling_scores  # noqa: E402

OUT, FIG = config.OUTPUT_DIR, config.ROOT / "docs" / "figures"
DRIFT = ("orders_prev_7d", "orders_prev_7d_to_customer_state")
LGB_SETS = {"A": dict(realtime=False, drop=DRIFT), "B": dict(realtime=True, drop=DRIFT)}
SURV_SET = dict(realtime=False, drop=DRIFT)
MARCH = (config.WEEKLY_RETRAIN_STARTS[:-1], config.TEST_END)
EXT_WEEKS = (list(pd.date_range("2018-04-02", "2018-08-20", freq="7D").strftime("%Y-%m-%d")), "2018-08-27")
HISTORY = {"2018-01 시작 (대회 데이터와 같은 범위)": "2018-01-08", "2017-01 시작 (원본 전체 이력)": "2017-01-16"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    t = load_tables()

    # ---------------------------------------------------------------- 0) 재현성
    df = add_label(build_competition_format(t, start="2017-01-01", end="2018-09-01"))
    comp = pd.read_csv(config.RAW_PATH, parse_dates=config.DATE_COLS)
    ver = verify_against_competition(df, comp)
    log(f"재구성 검증: {ver['matched_rows']}/{ver['competition_rows']}건 일치, "
        f"전 컬럼 100% = {all(v == 1.0 for k, v in ver.items() if k not in ('competition_rows', 'matched_rows'))}")
    monthly = df.groupby(df["order_purchase_timestamp"].dt.to_period("M"))["is_late"].agg(["size", "mean"])
    monthly.columns = ["orders", "late_rate"]
    monthly.round(4).to_csv(OUT / "ext_monthly_late_rate.csv")

    # ---------------------------------------------------------------- 피처
    feats = {}
    for sc in "AB":
        log(f"피처 생성 {sc} ({len(df):,}건)")
        Xf = build_features(df, sc, realtime=True)
        sh = seller_history_features(df, config.DECISION_COL[sc])
        ex = extra_order_features(df, sc)
        feats[sc] = pd.concat([Xf, sh, ex], axis=1)

    # ---------------------------------------------------------------- 1)+2) 실험
    rows, weekly_rows = [], []
    for sc in "AB":
        nl, cl = feature_lists(sc, **LGB_SETS[sc])
        ns, cs = feature_lists(sc, **SURV_SET)
        variants = {"기본 피처": (nl + cl, ns + cs),
                    "+ 판매자 이력·출고 기한": (nl + cl + EXTRA_COLS[sc], ns + cs + EXTRA_COLS[sc])}
        for hist_name, warm in HISTORY.items():
            config.WARMUP_END = warm  # train_mask_at · survival_targets 가 실행 시점에 참조
            for fs_name, (cols_l, cols_s) in variants.items():
                for period, (starts, end) in {"2018-03 (대회 테스트)": MARCH,
                                              "2018-04~08 (외부 검증)": EXT_WEEKS}.items():
                    log(f"{sc} | {hist_name} | {fs_name} | {period}")
                    s = weekly_rolling_scores(df, feats[sc][cols_l], feats[sc][cols_s], sc, starts, end)
                    for m in ["rule_lane_rate", "lightgbm", "survival_aft", "ensemble"]:
                        r = evaluate_within_periods(s["y"].values, s[m].values, s["week"].values)
                        rows.append({"scenario": sc, "history": hist_name, "features": fs_name, "period": period,
                                     "model": m, "n": len(s), "late_rate": s["y"].mean(),
                                     "mean_pred": s[m].mean() if m == "survival_aft" else np.nan, **r})
                    if period.startswith("2018-04"):
                        for wk, g in s.groupby("week"):

                            weekly_rows.append({"scenario": sc, "history": hist_name, "features": fs_name,
                                                "week": wk, "late_rate": g["y"].mean(),
                                                "ensemble": roc_auc_score(g["y"], g["ensemble"]),
                                                "rule": roc_auc_score(g["y"], g["rule_lane_rate"])})
    config.WARMUP_END = "2018-01-08"
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "ext_experiments.csv", index=False)
    wk = pd.DataFrame(weekly_rows)
    wk.to_csv(OUT / "ext_weekly.csv", index=False)

    show = ["wk_roc_auc", "wk_pr_auc", "wk_precision@top10%", "wk_lift@top10%"]
    print("\n=== 외부 검증·향상 실험 (앙상블) ===")
    print(res[res["model"] == "ensemble"].set_index(["scenario", "period", "history", "features"])[show]
          .round(3).to_string())
    print("\n=== 모델별 (기본 피처, 2018-01 시작 = 제출 방법 그대로) ===")
    base = res[(res["features"] == "기본 피처") & (res["history"].str.startswith("2018"))]
    print(base.set_index(["scenario", "period", "model"])[show + ["late_rate"]].round(3).to_string())

    # 그림: 외부 검증 21주
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for i, sc in enumerate("AB"):
        g0 = wk[(wk["scenario"] == sc)]
        for (h, f), col, ls in [(("2018-01 시작 (대회 데이터와 같은 범위)", "기본 피처"), COLORS[sc], "-"),
                                (("2017-01 시작 (원본 전체 이력)", "+ 판매자 이력·출고 기한"), COLORS["oracle"], "-")]:
            g = g0[(g0["history"] == h) & (g0["features"] == f)]
            lab = "제출 방법 그대로" if f == "기본 피처" else "전체 이력 + 판매자 피처"
            ax[i].plot(pd.to_datetime(g["week"]), g["ensemble"], "o" + ls, ms=3, color=col, label=lab)
        g = g0[(g0["history"].str.startswith("2018")) & (g0["features"] == "기본 피처")]
        ax[i].plot(pd.to_datetime(g["week"]), g["rule"], "o-", ms=3, color=COLORS["rule"], label="경로 규칙")
        ax2 = ax[i].twinx()
        ax2.bar(pd.to_datetime(g["week"]), g["late_rate"] * 100, width=5, alpha=0.12, color="k")
        ax2.set_ylabel("주 지연율(%)", fontsize=8)
        ax2.grid(False)
        ax[i].set_title(f"{'A 승인 직후' if sc == 'A' else 'B 인계 직후'} — 외부 검증 2018년 4~8월 주별 ROC-AUC")
        ax[i].tick_params(axis="x", rotation=30)
    ax[0].legend(fontsize=8, loc="lower left")
    save(fig, FIG / "ext_validation_weekly.png")

    # ---------------------------------------------------------------- 3) 문제 정의 보강
    rv = t["reviews"].sort_values("review_creation_date").drop_duplicates("order_id", keep="last")
    d = df.merge(rv[["order_id", "review_score"]], on="order_id", how="left")
    d["delay_bucket"] = pd.cut(d["delay_days"], [-400, 0, 3, 7, 14, 400],
                               labels=["정시", "1~3일 지연", "4~7일", "8~14일", "15일 초과"])
    rev = d.groupby("delay_bucket").agg(orders=("order_id", "size"), review_mean=("review_score", "mean"),
                                        low_review_share=("review_score", lambda s: (s <= 2).mean()))
    rev.round(3).to_csv(OUT / "ext_review_by_delay.csv")
    q1 = d[(d["order_purchase_timestamp"] >= "2018-01-01") & (d["order_purchase_timestamp"] < "2018-04-01")]
    rev_q1 = q1.groupby("is_late")["review_score"].agg(["mean", lambda s: (s <= 2).mean()]).round(3)

    o = t["orders"]
    q1o = o[(o["order_purchase_timestamp"] >= "2018-01-01") & (o["order_purchase_timestamp"] < "2018-04-01")]
    status = q1o["order_status"].value_counts()
    print("\n=== 지연과 리뷰 점수 (2017-01~2018-08 배송 주문) ===")
    print(rev.round(3).to_string())
    print("2018년 1분기만:", rev_q1.to_dict())
    print("\n=== 2018년 1분기 주문 상태 (대회 데이터 = delivered) ===")
    print(status.to_string())

    fig, ax = plt.subplots(figsize=(6, 3.4))
    bars = ax.bar(rev.index.astype(str), rev["review_mean"], color=[COLORS["oracle"]] + [COLORS["B"]] * 4)
    ax.bar_label(bars, fmt="%.2f", fontsize=8)
    ax2 = ax.twinx()
    ax2.plot(rev.index.astype(str), rev["low_review_share"] * 100, "ko--", ms=4)
    ax2.set_ylabel("1~2점 리뷰 비율(%)", fontsize=8)
    ax2.grid(False)
    ax.set_ylabel("평균 리뷰 점수 (5점 만점)")
    ax.set_ylim(1, 5)
    ax.set_title("배송 지연이 길어질수록 리뷰 점수가 급락한다")
    save(fig, FIG / "ext_review_by_delay.png")

    summary = {"verification": ver, "q1_status": status.to_dict(),
               "review_q1": {str(k): v for k, v in rev_q1.to_dict().items()}}
    with open(OUT / "ext_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    log("완료")


if __name__ == "__main__":
    main()
