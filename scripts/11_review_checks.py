"""검토 대응 점검 (멘토 피드백, 2026-12-02).

    python scripts/11_review_checks.py            # 약속 엔진 백테스트는 캐시 재사용
    python scripts/11_review_checks.py --rerun

1) 단순 기준 모델: 피처 4개(약속 일수, 거리, 같은 주 여부, 고객 주 최근 지연율)만 쓰는 작은 모델.
   로지스틱은 클래스 가중 없이 학습한다. 그래도 3월 '고객 주 최근 지연율'이 학습 범위의 5배까지 올라가
   선형 외삽으로 확률이 커진다(순위 비교용).
   로지스틱 회귀와 얕은 LightGBM 중 '2월 롤링 CV 평균 PR-AUC'가 높은 쪽을 고른 뒤 3월에 보고한다.
2) 백분위 순위: 앙상블 순위를 '그 주 주문 안의 순위' 대신 '학습 주문 점수 분포 대비 백분위'로 계산.
   운영에서 주문 한 건만 채점해도 순위가 나오는 방식이다. 주별 지표를 두 방식으로 모두 보고한다.
3) 운영 관점 효과: 점검 대상 지연 주문을 조치로 d일 당길 수 있다면 구제되는 지연 건수(지연 ≤ d일).
3b) 데이터 기반 상한: d 를 임의로 두지 않고 주문마다 기록된 지연으로 정한다.
    - 판매자 인계를 승인 후 1일 안에 끝냈다면 (A 시점에서만 의미 있음: B 는 이미 인계됨)
    - 운송이 같은 경로(판매자 주→고객 주)·같은 구매 주의 중앙값 속도였다면
    지연 일수가 줄일 수 있는 일수 이하이면 '구제'. 조치 효과의 상한이며 인과 추정이 아니다.
    함께: A 상위 10% 주문의 판매자 인계 속도별 지연율 (관찰 비교)
4) 같은 정시율 비교: Olist 예정일 + 7일과 같은 3월 정시율이 되는 엔진 목표를 찾아 평균 약속과 최악 권역 비교.
6) 확률의 주별 안정성: B 생존 모델의 물류 인계 주별 예상÷실제 지연 건수(15쪽과 같은 방향·주 구분)와 80% 안전 예정일의 실제 적중률
7) 순위와 확률이 엇갈리는 정도: 앙상블 상위 5% 중 생존 모델 확률이 그 주 중앙값보다 낮은 주문 비율
8) 구제 가능 확률 순위: 같은 배송시간 분포에서 P(τ ≤ D < τ + d) (= d일 당기면 정시가 될 확률)로
   고른 목록과 지연 확률로 고른 목록을 비교. 운송 개입 대상과 재안내 대상을 나누는 근거.
9) 미래 라벨 상한을 같은 모델끼리: LightGBM 상한(0.758)과 비교 대상을 맞추려고, 생존 모델도 3/1 이전 구매 주문의
   실제 소요시간을 모두 알고 학습(중도절단 없음)한 뒤 LightGBM 상한과 같은 가중으로 앙상블한 상한을 계산.
5) 수치 정의: 월별·주별 지연율, 3/1 확정 학습 행 수(워밍업 포함/제외).

출력: outputs/review_*.csv, outputs/review_log.txt
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.data import add_label, load_raw  # noqa: E402
from src.evaluate import evaluate, evaluate_within_periods  # noqa: E402
from src.features import build_features, feature_lists  # noqa: E402
from src.models import lgb_fitter, lgb_for, make_logreg  # noqa: E402
from src.promise import backtest_engine  # noqa: E402
from src.survival import SurvivalDelayModel, late_threshold_days  # noqa: E402
from src.validation import period_mask, rolling_cv, test_predictions, train_mask_at  # noqa: E402

OUT = config.OUTPUT_DIR
OUT.mkdir(parents=True, exist_ok=True)
SIMPLE = ["promised_days", "distance_km", "same_state", "kn_cs_late_rate"]
DRIFT = ("orders_prev_7d", "orders_prev_7d_to_customer_state")
SETS = {"A": dict(realtime=False, drop=DRIFT), "B": dict(realtime=True, drop=DRIFT)}
SURV_SET = dict(realtime=False, drop=DRIFT)
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


def weeks_of(df, te):
    return pd.cut(df.loc[te, "order_purchase_timestamp"],
                  pd.to_datetime(config.WEEKLY_RETRAIN_STARTS[:-1] + [config.TEST_END]), right=False).astype(str).values


# ---------------------------------------------------------------------------- 1) 단순 기준 모델
def simple_baseline(df, feats, y, te, week):
    simple_lgb = lgb_fitter(100, {"num_leaves": 7, "min_child_samples": 50})

    def simple_logistic(X, y_):
        # 클래스 가중 없이 학습 (balanced 가중은 학습 지연율 6% 에서 지연 주문에 약 8배 가중 → 확률이 부풀어 ECE 0.68)
        m = make_logreg(SIMPLE, [])
        m.set_params(clf__class_weight=None)
        return m.fit(X, y_)
    rows, cv_rows = [], []
    for sc in "AB":
        X = feats[sc][SIMPLE]
        zoo = {"simple_logistic": simple_logistic, "simple_lgb": simple_lgb}
        cv, _ = rolling_cv(df, X, y, zoo)
        cv["scenario"] = sc
        cv_rows.append(cv)
        m = cv.groupby("model")["pr_auc"].mean()
        pick = m.idxmax()
        log(f"[1] {sc} 단순 모델 2월 CV PR-AUC: " + ", ".join(f"{k} {v:.3f}" for k, v in m.items()) + f" → {pick}")
        for name, fit in zoo.items():
            p = test_predictions(df, X, y, fit, "weekly")
            r = {"scenario": sc, "model": name, "chosen_by_cv": name == pick}
            r.update(evaluate(y[te], p.values, 0.5))
            r.update(evaluate_within_periods(y[te], p.values, week))
            rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "review_simple_baseline.csv", index=False)
    pd.concat(cv_rows).to_csv(OUT / "review_simple_baseline_cv.csv", index=False)
    log(res[["scenario", "model", "chosen_by_cv", "wk_roc_auc", "wk_pr_auc", "wk_precision@top10%", "ece"]]
        .round(3).to_string(index=False))
    return res


# ---------------------------------------------------------------------------- 2) 백분위 순위
def pct_of(ref_sorted, x):
    """학습 점수 분포 대비 백분위 (0~1). 같은 값은 중간 순위."""
    lo = np.searchsorted(ref_sorted, x, side="left")
    hi = np.searchsorted(ref_sorted, x, side="right")
    return (lo + hi) / 2 / len(ref_sorted)


def percentile_rank_check(df, feats, y, te, week):
    """앙상블 순위 계산 방식 3가지 비교 + 고정 기준(백분위 0.9 이상)으로 뽑으면 날마다 몇 %가 걸리는지.

    기준 분포 (a) 학습 주문 점수: 학습에 쓴 주문이라 점수가 극단적이고, 정체가 오면 새 주문이 한꺼번에 위로 몰린다.
    기준 분포 (b) 최근 14일 판단 주문 점수 (운영 채택): 라벨 확정 여부와 무관하게 '최근 들어온 주문'을 현재 모델로 채점.
    """
    rows, daily = [], []
    REF_DAYS = pd.Timedelta(config.RANK_REF_DAYS, unit="D")
    for sc in "AB":
        n, c = feature_lists(sc, **SETS[sc])
        ns, cs = feature_lists(sc, **SURV_SET)
        XL, XS = feats[sc][n + c], feats[sc][ns + cs]
        dcol = config.DECISION_COL[sc]
        w = config.ENSEMBLE_LGB_WEIGHT[sc]
        p_within = pd.read_csv(OUT / f"predictions_{sc}.csv")["p_ensemble"].values
        p_tr, p_rc = np.full(te.sum(), np.nan), np.full(te.sum(), np.nan)
        idx_te = np.where(te)[0]
        starts = config.WEEKLY_RETRAIN_STARTS + [config.TEST_END]
        for s, e in zip(starts[:-1], starts[1:]):
            wk = period_mask(df, s, e)
            if not wk.sum():
                continue
            tr = train_mask_at(df, s)
            lgbm = lgb_for(sc)(XL[tr], y[tr])
            surv = SurvivalDelayModel(dcol, **config.SURVIVAL_SETTINGS[sc]).fit(df, XS, s)
            recent = ((df[dcol] >= pd.Timestamp(s) - REF_DAYS) & (df[dcol] < pd.Timestamp(s))
                      & (df["order_purchase_timestamp"] >= config.WARMUP_END)).values
            pl = lgbm.predict_proba(XL[wk])[:, 1]
            ps = surv.predict_late_proba(df, XS[wk])
            pos = np.searchsorted(idx_te, np.where(wk)[0])
            for ref, out in [(tr, p_tr), (recent, p_rc)]:
                ref_l = np.sort(lgbm.predict_proba(XL[ref])[:, 1])
                ref_s = np.sort(surv.predict_late_proba(df, XS[ref]))
                out[pos] = w * pct_of(ref_l, pl) + (1 - w) * pct_of(ref_s, ps)
        day = df.loc[te, dcol].dt.normalize().values
        for label, p in [("주 안 순위 (평가용)", p_within), ("학습 주문 분포 대비 백분위", p_tr),
                         ("최근 14일 주문 분포 대비 백분위 (운영)", p_rc)]:
            r = {"scenario": sc, "ranking": label}
            r.update(evaluate_within_periods(y[te], p, week))
            r["pooled_roc_auc"] = evaluate(y[te], p, 0.5)["roc_auc"]
            if label != "주 안 순위 (평가용)":
                share = pd.Series(p >= 0.9).groupby(day).mean()
                share = share[pd.Series(day).value_counts().reindex(share.index) >= 30]   # 30건 이상인 날만
                r.update(daily_share_mean=share.mean(), daily_share_min=share.min(), daily_share_max=share.max())
                daily.append(share.rename(f"{sc} {label}"))
            rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "review_percentile_rank.csv", index=False)
    pd.concat(daily, axis=1).to_csv(OUT / "review_percentile_daily_share.csv")
    log("[2] 앙상블 순위 방식 비교 (3월) + 백분위 0.9 이상 주문의 일별 비율 (이상적이면 약 10%)")
    log(res[["scenario", "ranking", "wk_roc_auc", "wk_precision@top10%", "daily_share_mean", "daily_share_min",
             "daily_share_max"]].round(3).to_string(index=False))
    return res


# ---------------------------------------------------------------------------- 3) 운영 관점 효과
def rescue_table(df, te):
    d = df.loc[te]
    delay = (d["order_delivered_customer_date"].dt.normalize()
             - d["order_estimated_delivery_date"].dt.normalize()).dt.days.values
    rows = []
    for sc in "AB":
        pr = pd.read_csv(OUT / f"predictions_{sc}.csv")
        assert (pr["order_id"].values == d["order_id"].values).all()
        for pol, col in [("앙상블", "p_ensemble"), ("경로 규칙", "p_rule_lane_rate"), ("무작위", "p_random")]:
            for k in [0.05, 0.10, 0.20]:
                flag = np.zeros(len(pr), bool)
                for _, g in pr.groupby("week"):
                    n = max(1, int(round(len(g) * k)))
                    flag[g[col].sort_values(ascending=False).index[:n]] = True
                late = flag & (delay >= 1)
                r = {"scenario": sc, "policy": pol, "top_k": k, "flagged": int(flag.sum()),
                     "late_in_list": int(late.sum()), "on_time_in_list": int((flag & (delay < 1)).sum())}
                for dd in [1, 2, 3, 5, 7]:
                    r[f"rescued_d{dd}"] = int((late & (delay <= dd)).sum())
                rows.append(r)
    res = pd.DataFrame(rows)
    res["total_late"] = int((delay >= 1).sum())
    res.to_csv(OUT / "review_rescue.csv", index=False)
    log(f"[3] 조치로 d일 당길 때 구제되는 지연 건수 (3월 지연 총 {(delay >= 1).sum()}건)")
    log(res.round(3).to_string(index=False))
    return res


# ---------------------------------------------------------------------------- 3b) 데이터 기반 상한
def flag_top(pr, col, k=0.10):
    flag = np.zeros(len(pr), bool)
    for _, g in pr.groupby("week"):
        flag[g[col].sort_values(ascending=False).index[:max(1, int(round(len(g) * k)))]] = True
    return flag


def lever_scenarios(df, te):
    d = df.loc[te].reset_index(drop=True)
    delay = (d["order_delivered_customer_date"].dt.normalize()
             - d["order_estimated_delivery_date"].dt.normalize()).dt.days.values
    hand = (d["order_delivered_carrier_date"] - d["order_approved_at"]).dt.total_seconds() / 86400
    transit = (d["order_delivered_customer_date"] - d["order_delivered_carrier_date"]).dt.total_seconds() / 86400
    lane = d["seller_states"].astype(str).str.split(r"[,|; ]").str[0] + "->" + d["customer_state"]
    wk = d["order_purchase_timestamp"].dt.to_period("W")
    cut_seller = np.floor(np.clip(hand - 1, 0, None)).values                     # 인계를 1일 안에
    cut_transit = np.floor(np.clip(transit - transit.groupby([lane, wk]).transform("median"), 0, None)).values
    levers = {"A": {"판매자 인계 1일 이내": cut_seller, "운송 평소 속도": cut_transit,
                    "판매자 인계 1일 + 운송 평소 속도": cut_seller + cut_transit},
              "B": {"운송 평소 속도": cut_transit}}
    rows = []
    for sc in "AB":
        pr = pd.read_csv(OUT / f"predictions_{sc}.csv")
        for pol, col in [("앙상블", "p_ensemble"), ("무작위", "p_random")]:
            late = flag_top(pr, col) & (delay >= 1)
            for name, cut in levers[sc].items():
                rows.append({"scenario": sc, "policy": pol, "lever": name, "flagged": int(flag_top(pr, col).sum()),
                             "late_in_list": int(late.sum()), "rescued": int((late & (delay <= cut)).sum()),
                             "mean_cut_days_late": float(cut[late].mean())})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "review_levers.csv", index=False)
    log("[3b] 기록된 지연만큼 당길 때 구제되는 지연 (매주 상위 10%, 3월, 상한)")
    log(res.round(2).to_string(index=False))
    pr = pd.read_csv(OUT / "predictions_A.csv")
    top = flag_top(pr, "p_ensemble")
    bins = pd.cut(hand, [-np.inf, 1, 2, 3, 5, np.inf], labels=["1일 이하", "1~2일", "2~3일", "3~5일", "5일 이상"])
    obs = pd.DataFrame({"group": np.where(top, "A 상위 10%", "나머지"), "bin": bins.values, "late": delay >= 1})
    obs = obs.groupby(["group", "bin"], observed=True)["late"].agg(["size", "mean"]).reset_index()
    obs.to_csv(OUT / "review_handover_speed.csv", index=False)
    log("[3c] 판매자 인계 속도별 지연율 (관찰 비교, 인과 아님)")
    log(obs.round(3).to_string(index=False))
    return res


# ---------------------------------------------------------------------------- 6~8) 확률 안정성, 순위·확률, 구제 가능 확률
def survival_weekly(df, feats, te, sc="B"):
    """3월 매주 재학습한 생존 모델로 주문별 μ, τ 를 구한다."""
    from scipy.stats import norm
    ns, cs = feature_lists(sc, **SURV_SET)
    XS = feats[sc][ns + cs]
    dcol = config.DECISION_COL[sc]
    out = []
    starts = config.WEEKLY_RETRAIN_STARTS + [config.TEST_END]
    for s0, e0 in zip(starts[:-1], starts[1:]):
        wk = period_mask(df, s0, e0)
        if not wk.sum():
            continue
        m = SurvivalDelayModel(dcol, **config.SURVIVAL_SETTINGS[sc]).fit(df, XS, s0)
        idx = XS.index[wk]
        sig = m.params["aft_loss_distribution_scale"]
        mu = m.predict_mu(XS.loc[idx])
        tau = late_threshold_days(df.loc[idx], dcol)
        cdf = lambda days: norm.cdf((np.log(days) - mu) / sig)  # noqa: E731
        t0 = df.loc[idx, dcol]
        safe = (t0 + pd.to_timedelta(np.exp(mu + norm.ppf(0.8) * sig), unit="D")).dt.normalize()
        r = pd.DataFrame({"p_late": 1 - cdf(tau), "safe_eta": safe.values}, index=idx)
        for d in [1, 3, 5]:
            r[f"p_rescue_{d}"] = cdf(tau + d) - cdf(tau)
        out.append(r)
    return pd.concat(out).loc[df.index[te]]


def critique_checks(df, feats, te):
    d = df.loc[te]
    sv = survival_weekly(df, feats, te).reset_index(drop=True)
    pr = pd.read_csv(OUT / "predictions_B.csv")
    delay = (d["order_delivered_customer_date"].dt.normalize()
             - d["order_estimated_delivery_date"].dt.normalize()).dt.days.values
    late = delay >= 1
    # 6) 주별 확률 안정성
    covered = d["order_delivered_customer_date"].dt.normalize().values <= sv["safe_eta"].values
    wk = pr["week"]
    # 15쪽 모니터링(src/monitoring.py)과 같은 주 구분: 물류 인계 주(월요일 시작), 비율 = 예상 ÷ 실제
    hwk = d["order_delivered_carrier_date"].dt.to_period("W").dt.start_time.dt.date.astype(str).values
    stab = pd.DataFrame({"handover_week": hwk, "pred": sv["p_late"], "actual": late, "covered": covered}).groupby(
        "handover_week").agg(orders=("actual", "size"), expected_late=("pred", "sum"), actual_late=("actual", "sum"),
                             safe_eta_hit=("covered", "mean"))
    stab["expected_over_actual"] = stab["expected_late"] / stab["actual_late"]
    stab.loc["3월 구매 전체"] = [len(pr), sv["p_late"].sum(), late.sum(), covered.mean(), sv["p_late"].sum() / late.sum()]
    stab.to_csv(OUT / "review_weekly_calibration.csv")
    log("[6] B 생존 모델 주별 확률 안정성: 물류 인계 주별 예상÷실제, 80% 안전 예정일 적중률 (3월 구매, 최종 결과)")
    log(stab.round(3).to_string())
    # 7) 순위와 확률이 엇갈리는 정도
    top5 = flag_top(pr, "p_ensemble", 0.05)
    med = sv["p_late"].groupby(wk).transform("median")
    log(f"[7] 앙상블 상위 5% {top5.sum()}건 중 생존 확률이 그 주 중앙값 미만: {(sv['p_late'][top5] < med[top5]).mean():.1%}, "
        f"생존 확률 상위 20% 밖: {(~flag_top(pr.assign(ps=sv['p_late']), 'ps', 0.20))[top5].mean():.1%}")
    # 8) 구제 가능 확률 순위
    transit = (d["order_delivered_customer_date"] - d["order_delivered_carrier_date"]).dt.total_seconds() / 86400
    lane = d["seller_states"].astype(str).str.split(r"[,|; ]").str[0] + "->" + d["customer_state"]
    cut = np.floor(np.clip(transit - transit.groupby([lane.values, d["order_purchase_timestamp"].dt.to_period("W").values]
                                                     ).transform("median"), 0, None)).values
    rows = []
    cand = {"지연 확률 순 (앙상블)": pr["p_ensemble"], "구제 가능 확률 순 (d=3)": sv["p_rescue_3"],
            "구제 가능 확률 순 (d=1)": sv["p_rescue_1"], "구제 가능 확률 순 (d=5)": sv["p_rescue_5"],
            "무작위": pr["p_random"]}
    for name, score in cand.items():
        f = flag_top(pr.assign(sc_=score.values), "sc_", 0.10)
        lt = f & late
        r = {"ranking": name, "flagged": int(f.sum()), "late_in_list": int(lt.sum()),
             "late_delay_median": float(np.median(delay[lt])) if lt.any() else np.nan}
        for dd in [1, 3, 5]:
            r[f"rescued_d{dd}"] = int((lt & (delay <= dd)).sum())
        r["rescued_transit_typical"] = int((lt & (delay <= cut)).sum())
        rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "review_rescue_ranking.csv", index=False)
    log("[8] 매주 상위 10% (B): 지연 확률 순 vs 구제 가능 확률 순")
    log(res.to_string(index=False))


# ---------------------------------------------------------------------------- 9) 미래 라벨 상한 (같은 모델끼리)
def oracle_upper_bound(df, feats, y, te, week):
    from src.validation import rank_average_within
    rows = []
    past = (df["order_purchase_timestamp"] < config.TEST_START) & (df["order_purchase_timestamp"] >= config.WARMUP_END)
    for sc in "AB":
        ns, cs = feature_lists(sc, **SURV_SET)
        XS = feats[sc][ns + cs]
        pr = pd.read_csv(OUT / f"predictions_{sc}.csv")
        # 3/1 이전 구매 주문의 '최종' 소요시간을 모두 사용 (미래 정보, 운영 불가)
        m = SurvivalDelayModel(config.DECISION_COL[sc], **config.SURVIVAL_SETTINGS[sc]).fit(
            df[past], XS[past], "2099-01-01")
        p_surv = m.predict_late_proba(df, XS[te])
        w = config.ENSEMBLE_LGB_WEIGHT[sc]
        p_ens = rank_average_within(week, pr["p_lightgbm_oracle"].values, p_surv, weights=[w, 1 - w])
        for name, pp in [("LightGBM, 매주 재학습 (운영)", pr["p_lightgbm"].values),
                         ("LightGBM, 미래 라벨 (상한)", pr["p_lightgbm_oracle"].values),
                         ("생존 모델, 미래 라벨 (상한)", p_surv),
                         ("앙상블, 매주 재학습 (운영·최종)", pr["p_ensemble"].values),
                         ("앙상블, 미래 라벨 (상한)", p_ens)]:
            r = {"scenario": sc, "model": name}
            r.update(evaluate_within_periods(y[te], pp, week))
            rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "review_oracle.csv", index=False)
    log("[9] 미래 라벨 상한 (3/1 한 번 학습, 3월 주별)")
    log(res[["scenario", "model", "wk_roc_auc", "wk_pr_auc", "wk_precision@top10%"]].round(3).to_string(index=False))
    return res


# ---------------------------------------------------------------------------- 4) 같은 정시율 비교
def matched_promise(orders, rerun):
    cache = OUT / "review_promise_matched.csv"
    if cache.exists() and not rerun:
        res = pd.read_csv(cache)
    else:
        rows = []
        for t in [0.86, 0.865, 0.87]:
            s = backtest_engine(orders, config.TEST_START, config.TEST_END, target_on_time=t)
            rows.append({"target": t, **s})
            log(f"  목표 {t}: 정시율 {s['on_time']:.3f}, 평균 약속 {s['mean_promise_days']:.2f}일, "
                f"최악 권역 {s['worst_region_on_time']:.3f}")
        res = pd.DataFrame(rows)
        res.to_csv(cache, index=False)
    log("[4] 같은 정시율 비교용 엔진 목표")
    log(res[["target", "on_time", "mean_promise_days", "worst_region_on_time", "region_gap"]
            + [c for c in res.columns if c.startswith("on_time_")]].round(3).to_string(index=False))
    return res


def overshoot_by_week(df):
    """목표 0.90 엔진의 3월 주별 정시율 — 초과 달성이 언제 생겼는지."""
    per = pd.read_csv(OUT / "demand_per_order.csv", index_col=0)
    per = per[(per["period"] == "3월 (평가)") & (per["target"] == 0.9)]
    wk = df.set_index("order_id").loc[per.index, "order_purchase_timestamp"].dt.to_period("W").dt.start_time
    res = pd.DataFrame({"on_time": 1 - per["late"], "olist_on_time": 1 - per["olist_late"],
                        "days": per["promise_days"], "week": wk.values}).groupby("week").mean()
    res.to_csv(OUT / "review_promise_weekly.csv")
    log("[4b] 목표 0.90 엔진, 3월 구매 주별 정시율")
    log(res.round(3).to_string())


# ---------------------------------------------------------------------------- 5) 수치 정의
def definitions(df):
    m = df.groupby(df["order_purchase_timestamp"].dt.month)["is_late"].mean()
    w = df.groupby(df["order_purchase_timestamp"].dt.to_period("W").dt.start_time)["is_late"].mean()
    T = pd.Timestamp(config.TEST_START)
    n_all = int(train_mask_at(df, T, warmup=False).sum())
    n_warm = int(train_mask_at(df, T).sum())
    log("[5] 월별 지연율(구매월): " + ", ".join(f"{k}월 {v:.1%}" for k, v in m.items()))
    log("    주별 지연율(구매 주) 첫 주 {:.1%}, 최고 {:.1%} ({})".format(w.iloc[0], w.max(), w.idxmax().date()))
    log(f"    3/1 확정 학습 행: 워밍업(1/1~1/7) 포함 {n_all:,}건, 제외 {n_warm:,}건 (모델은 제외본 사용)")


def main():
    rerun = "--rerun" in sys.argv
    orders = load_raw()
    df = add_label(orders.copy())
    y = df["is_late"]
    te = period_mask(df, config.TEST_START, config.TEST_END)
    week = weeks_of(df, te)
    feats = {sc: build_features(df, sc, realtime=True) for sc in "AB"}
    definitions(df)
    simple_baseline(df, feats, y, te, week)
    percentile_rank_check(df, feats, y, te, week)
    rescue_table(df, te)
    lever_scenarios(df, te)
    critique_checks(df, feats, te)
    oracle_upper_bound(df, feats, y, te, week)
    overshoot_by_week(df)
    matched_promise(orders, rerun)
    (OUT / "review_log.txt").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
