"""방법론 검증: 결과가 우연이 아닌지, 개선이 어디서 왔는지, 어디서 실패하는지.

    python scripts/05_robustness.py            (02 실행 후, 약 5~8분)

1) 일 단위 블록 부트스트랩 95% 신뢰구간 + 모델 간 쌍별 차이 검정
2) 생존 모델 개선의 원천 분리: 중도절단 vs 분류 모델과 같은 표본 vs 수령 완료분만
3) 8주 롤링 평가 (2/5~3/31): 평온기·정체기·회복기에 걸친 일관성
4) 시드 안정성 (5 seeds)
5) 라벨 정의 민감도: 1일·3일·7일 이상 지연
6) 하이퍼파라미터 랜덤 탐색 (롤링 CV) — 현재 설정의 위치 확인
7) 세그먼트별 성능 + 놓친 지연 주문 분석
출력: outputs/robust_*.csv, docs/figures/robust_*.png
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.data import add_label, load_raw  # noqa: E402
from src.evaluate import evaluate, evaluate_within_periods  # noqa: E402
from src.features import build_features, feature_lists  # noqa: E402
from src.models import LGB_REG_PARAMS, lgb_fitter  # noqa: E402
from src.plotting import COLORS, plt, save  # noqa: E402
from src.robustness import (day_block_bootstrap, segment_auc, top_k_flags,  # noqa: E402
                            weekly_rolling_scores, within_week_percentile)
from src.survival import SurvivalDelayModel  # noqa: E402
from src.validation import period_mask, survival_test_predictions, train_mask_at  # noqa: E402

OUT, FIG = config.OUTPUT_DIR, config.ROOT / "docs" / "figures"
DRIFT = ("orders_prev_7d", "orders_prev_7d_to_customer_state")
LGB_SETS = {"A": dict(realtime=False, drop=DRIFT), "B": dict(realtime=True, drop=DRIFT)}
SURV_SET = dict(realtime=False, drop=DRIFT)
MARCH_WEEKS = config.WEEKLY_RETRAIN_STARTS[:-1]  # 3/29~31 은 마지막 주에 합침


def week_labels(df, idx):
    return pd.cut(df.loc[idx, "order_purchase_timestamp"],
                  pd.to_datetime(MARCH_WEEKS + [config.TEST_END]), right=False).astype(str).values


def main():
    df = add_label(load_raw())
    y = df["is_late"]
    te = period_mask(df, config.TEST_START, config.TEST_END)
    feats = {sc: build_features(df, sc, realtime=True) for sc in "AB"}
    XL = {sc: feats[sc][sum(feature_lists(sc, **LGB_SETS[sc]), [])] for sc in "AB"}
    XS = {sc: feats[sc][sum(feature_lists(sc, **SURV_SET), [])] for sc in "AB"}
    week = week_labels(df, df.index[te])
    days = df.loc[te, "order_purchase_timestamp"].dt.date.astype(str).values

    # ------------------------------------------------------------------ 1) 부트스트랩
    boot_rows, pair_rows = [], []
    for sc in "AB":
        p = pd.read_csv(OUT / f"predictions_{sc}.csv")
        assert (p["order_id"].values == df.loc[te, "order_id"].values).all()
        scores = {"ensemble": p["p_ensemble"], "survival_aft": p["p_survival_aft"],
                  "lightgbm": p["p_lightgbm"], "rule_lane_rate": p["p_rule_lane_rate"]}
        b, pr = day_block_bootstrap(p["is_late"].values, scores, week, days, n_boot=1000,
                                    pairs=[("ensemble", "lightgbm"), ("survival_aft", "lightgbm"),
                                           ("ensemble", "survival_aft"), ("ensemble", "rule_lane_rate")])
        b["scenario"], pr["scenario"] = sc, sc
        boot_rows.append(b)
        pair_rows.append(pr)
    boot, pairs = pd.concat(boot_rows), pd.concat(pair_rows)
    boot.to_csv(OUT / "robust_bootstrap_ci.csv", index=False)
    pairs.to_csv(OUT / "robust_bootstrap_pairs.csv", index=False)
    print("=== 1) 일 단위 블록 부트스트랩 (B=1000) ===")
    print(boot.round(3).to_string(index=False))
    print(pairs.round(4).to_string(index=False))

    # ------------------------------------------------------------------ 2) 생존 모델 개선의 원천
    abl = []
    for sc in "AB":
        for sample, label in [("censored", "배송 중 주문 중도절단 (채택)"),
                              ("settled", "분류 모델과 같은 표본 (예정일 지난 주문)"),
                              ("delivered_only", "수령 완료 주문만")]:
            p = survival_test_predictions(df, XS[sc], sc, "weekly", sample=sample).values
            r = {"scenario": sc, "sample": label}
            r.update(evaluate_within_periods(y[te], p, week))
            r.update(ece=evaluate(y[te], p, 0.5)["ece"], mean_pred=p.mean())
            abl.append(r)
    abl = pd.DataFrame(abl)
    abl.to_csv(OUT / "robust_survival_ablation.csv", index=False)
    print("\n=== 2) 생존 모델: 학습 표본별 (3월, 매주 재학습) ===")
    print(abl[["scenario", "sample", "wk_roc_auc", "wk_pr_auc", "wk_precision@top10%", "ece", "mean_pred"]]
          .round(3).to_string(index=False))

    # ------------------------------------------------------------------ 3) 8주 롤링 평가
    starts8 = ["2018-02-05", "2018-02-12", "2018-02-19", "2018-02-26"] + MARCH_WEEKS
    series = []
    for sc in "AB":
        s = weekly_rolling_scores(df, XL[sc], XS[sc], sc, starts8, config.TEST_END)
        for wk, g in s.groupby("week"):
            row = {"scenario": sc, "week": wk, "n": len(g), "late_rate": g["y"].mean()}
            for m in ["rule_lane_rate", "lightgbm", "survival_aft", "ensemble"]:
                row[m] = roc_auc_score(g["y"], g[m])
            series.append(row)
    series = pd.DataFrame(series)
    series.to_csv(OUT / "robust_weekly_series.csv", index=False)
    print("\n=== 3) 8주 롤링 주별 ROC-AUC (2월 주는 모델 선택에 쓰인 기간) ===")
    print(series.round(3).to_string(index=False))
    for sc in "AB":
        g = series[series["scenario"] == sc]
        print(sc, "앙상블 > LightGBM 인 주:", int((g["ensemble"] > g["lightgbm"]).sum()), "/", len(g),
              "| 앙상블 > 규칙:", int((g["ensemble"] > g["rule_lane_rate"]).sum()), "/", len(g))

    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for i, sc in enumerate("AB"):
        g = series[series["scenario"] == sc]
        xs = pd.to_datetime(g["week"])
        for m, lab, col in [("rule_lane_rate", "경로 규칙", COLORS["rule"]), ("lightgbm", "LightGBM", "#7a9cc6"),
                            ("survival_aft", "생존분석", COLORS["oracle"]), ("ensemble", "앙상블", COLORS[sc])]:
            ax[i].plot(xs, g[m], "o-", label=lab, color=col, lw=2 if m == "ensemble" else 1.2)
        ax2 = ax[i].twinx()
        ax2.bar(xs, g["late_rate"] * 100, width=4, alpha=0.12, color="k")
        ax2.set_ylabel("주 지연율(%)", fontsize=8)
        ax2.grid(False)
        ax[i].axvline(pd.Timestamp(config.TEST_START), color="k", ls=":", lw=1)
        ax[i].set_title(f"{'A 승인 직후' if sc == 'A' else 'B 인계 직후'} — 주별 ROC-AUC (점선 오른쪽이 테스트)")
        ax[i].tick_params(axis="x", rotation=30)
    ax[0].legend(fontsize=8, loc="lower left")
    save(fig, FIG / "robust_weekly_series.png")

    # ------------------------------------------------------------------ 4) 시드 안정성
    seed_rows = []
    for sc in "AB":
        for seed in [0, 1, 2, 3, 4]:
            s = weekly_rolling_scores(df, XL[sc], XS[sc], sc, MARCH_WEEKS, config.TEST_END,
                                      lgb_seed=seed, surv_seed=seed)
            for m in ["lightgbm", "survival_aft", "ensemble"]:
                r = evaluate_within_periods(s["y"].values, s[m].values, s["week"].values)
                seed_rows.append({"scenario": sc, "seed": seed, "model": m, **r})
    seeds = pd.DataFrame(seed_rows)
    seeds.to_csv(OUT / "robust_seeds.csv", index=False)
    print("\n=== 4) 시드 안정성 (5 seeds, 3월) ===")
    print(seeds.groupby(["scenario", "model"])[["wk_roc_auc", "wk_precision@top10%"]]
          .agg(["mean", "std"]).round(4).to_string())

    # ------------------------------------------------------------------ 5) 라벨 정의 민감도
    lab_rows = []
    delay = df.loc[te, "delay_days"].values
    for sc in "AB":
        p = pd.read_csv(OUT / f"predictions_{sc}.csv")
        for k, name in [(1, "1일 이상 지연 (기본)"), (3, "3일 이상"), (7, "7일 이상 (심각)")]:
            yk = (delay >= k).astype(int)
            ps = survival_test_predictions(df, XS[sc], sc, "weekly", extra_days=k - 1).values
            for score, v in [("앙상블 (1일 기준 학습)", p["p_ensemble"].values),
                             (f"생존분석 P(지연≥{k}일)", ps)]:
                r = {"scenario": sc, "label": name, "positive_rate": yk.mean(), "score": score}
                r.update(evaluate_within_periods(yk, v, week))
                if score.startswith("생존"):
                    r.update(mean_pred=v.mean(), ece=evaluate(yk, v, 0.5)["ece"])
                lab_rows.append(r)
    labs = pd.DataFrame(lab_rows)
    labs.to_csv(OUT / "robust_label_sensitivity.csv", index=False)
    print("\n=== 5) 라벨 정의 민감도 (3월) ===")
    print(labs[["scenario", "label", "positive_rate", "score", "wk_roc_auc", "wk_precision@top10%",
                "mean_pred", "ece"]].round(3).to_string(index=False))

    # ------------------------------------------------------------------ 6) 하이퍼파라미터 탐색
    rng = np.random.default_rng(config.SEED)
    lgb_space = dict(num_leaves=[7, 15, 31], min_child_samples=[40, 80, 150], learning_rate=[0.02, 0.05],
                     colsample_bytree=[0.5, 0.6, 0.8], reg_lambda=[1.0, 5.0, 20.0], n_estimators=[100, 200, 400])
    surv_space = dict(sigma=[0.6, 0.7, 0.8, 0.9], max_depth=[3, 4, 5], learning_rate=[0.03, 0.05, 0.1],
                      n_rounds=[150, 300, 500], min_child_weight=[10, 20, 50])

    def sample(space, n):
        out = []
        while len(out) < n:
            c = {k: v[rng.integers(len(v))] for k, v in space.items()}
            if c not in out:
                out.append(c)
        return out

    hp_rows = []
    for sc in "AB":
        dcol = config.DECISION_COL[sc]
        # 현재(최종) 설정 = 비교 기준
        cur_s = config.SURVIVAL_SETTINGS[sc]["params"]
        surv_cur = dict(sigma=cur_s["aft_loss_distribution_scale"], max_depth=cur_s["max_depth"],
                        learning_rate=cur_s.get("learning_rate", 0.05),
                        n_rounds=config.SURVIVAL_SETTINGS[sc]["n_rounds"],
                        min_child_weight=cur_s.get("min_child_weight", 20))
        lg = {**LGB_REG_PARAMS, **config.LGB_SETTINGS[sc]["params"]}
        lgb_cur = {k: lg[k] for k in ["num_leaves", "min_child_samples", "learning_rate", "colsample_bytree",
                                      "reg_lambda"]}
        lgb_cur["n_estimators"] = config.LGB_SETTINGS[sc]["n_estimators"]
        for kind, cands in [("lightgbm", [lgb_cur] + sample(lgb_space, 20)),
                            ("survival_aft", [surv_cur] + sample(surv_space, 20))]:
            for ci, c in enumerate(cands):
                aps, lls = [], []
                for s, e in config.CV_FOLDS:
                    va = period_mask(df, s, e)
                    if kind == "lightgbm":
                        prm = {**LGB_REG_PARAMS, **{k: v for k, v in c.items() if k != "n_estimators"}}
                        tr = train_mask_at(df, s)
                        pv = lgb_fitter(c["n_estimators"], prm)(XL[sc][tr], y[tr]).predict_proba(XL[sc][va])[:, 1]
                    else:
                        m = SurvivalDelayModel(dcol, n_rounds=c["n_rounds"],
                                               monotone=config.SURVIVAL_SETTINGS[sc].get("monotone"), params={
                            "aft_loss_distribution_scale": c["sigma"], "max_depth": c["max_depth"],
                            "learning_rate": c["learning_rate"], "min_child_weight": c["min_child_weight"]})
                        pv = m.fit(df, XS[sc], s).predict_late_proba(df, XS[sc][va])
                    aps.append(average_precision_score(y[va], pv))
                    lls.append(log_loss(y[va], np.clip(pv, 1e-4, 1 - 1e-4)))
                hp_rows.append({"scenario": sc, "model": kind, "is_current": ci == 0, "config": str(c),
                                "cv_pr_auc": np.mean(aps), "cv_logloss": np.mean(lls),
                                **{f"fold{i + 1}_pr_auc": a for i, a in enumerate(aps)}})
    hp = pd.DataFrame(hp_rows)
    hp["rank_pr_auc"] = hp.groupby(["scenario", "model"])["cv_pr_auc"].rank(ascending=False)
    hp["rank_logloss"] = hp.groupby(["scenario", "model"])["cv_logloss"].rank()
    fcols = [f"fold{i + 1}_pr_auc" for i in range(len(config.CV_FOLDS))]
    cur_tbl = hp[hp["is_current"]].set_index(["scenario", "model"])
    def beats_current(r):  # 교체 규칙: 모든 폴드 PR-AUC 우위 & 평균 로그 손실 개선
        cur = cur_tbl.loc[(r["scenario"], r["model"])]
        return bool((r[fcols].values.astype(float) > cur[fcols].values.astype(float)).all()
                    and r["cv_logloss"] < cur["cv_logloss"])
    hp["beats_current_all_folds"] = hp.apply(beats_current, axis=1)
    hp.to_csv(OUT / "robust_hparam_search.csv", index=False)
    print("\n=== 6) 하이퍼파라미터 랜덤 탐색 (각 21개 설정, 롤링 CV) ===")
    for (sc, kind), g in hp.groupby(["scenario", "model"]):
        cur = g[g["is_current"]].iloc[0]
        best = g.sort_values("cv_pr_auc", ascending=False).iloc[0]
        print(f"{sc} {kind}: 현재 PR-AUC {cur.cv_pr_auc:.4f} (순위 {cur.rank_pr_auc:.0f}/21, 로그손실 순위 "
              f"{cur.rank_logloss:.0f}) | 최고 {best.cv_pr_auc:.4f} | 교체 규칙 충족 설정 수: "
              f"{int(g['beats_current_all_folds'].sum())}")

    # ------------------------------------------------------------------ 7) 세그먼트 · 오류 분석
    seg_rows, miss_rows = [], []
    o = df.loc[te]
    segs = {
        "고객 지역": np.where(o["customer_state"] == "SP", "SP", "SP 외"),
        "배송 범위": np.where(feats["A"].loc[te, "same_state"] == 1, "같은 주", "다른 주"),
        "상품 수": np.where(o["order_item_count"] > 1, "2개 이상", "1개"),
        "상품 금액": pd.qcut(o["price_total"], 4, labels=["하위25%", "25~50%", "50~75%", "상위25%"]).astype(str),
        "약속 기간": pd.cut(feats["A"].loc[te, "promised_days"], [0, 14, 21, 28, 200],
                        labels=["≤14일", "15~21일", "22~28일", ">28일"]).astype(str),
    }
    for sc in "AB":
        p = pd.read_csv(OUT / f"predictions_{sc}.csv")
        pct = within_week_percentile(p["p_ensemble"], week)
        s = segment_auc(p["is_late"], pct, segs)
        s["scenario"] = sc
        seg_rows.append(s)
        flag = top_k_flags(p["p_ensemble"], week, 0.20)
        yy = p["is_late"].values == 1
        for name, m in [("포착 (상위 20%)", yy & flag), ("놓침", yy & ~flag)]:
            miss_rows.append({
                "scenario": sc, "group": name, "n": int(m.sum()),
                "delay_days_median": float(np.median(delay[m])),
                "share_delay_le_3d": float((delay[m] <= 3).mean()),
                "share_customer_SP": float((o["customer_state"].values[m] == "SP").mean()),
                "share_same_state": float((feats["A"].loc[te, "same_state"].values[m] == 1).mean()),
                "promised_days_median": float(np.median(feats["A"].loc[te, "promised_days"].values[m])),
            })
    seg, miss = pd.concat(seg_rows), pd.DataFrame(miss_rows)
    seg.to_csv(OUT / "robust_segments.csv", index=False)
    miss.to_csv(OUT / "robust_missed_late.csv", index=False)
    print("\n=== 7) 세그먼트별 주별-백분위 ROC-AUC (앙상블) ===")
    print(seg.round(3).to_string(index=False))
    print(miss.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
