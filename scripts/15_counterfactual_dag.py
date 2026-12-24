"""DAG 기반 반사실: "약속 기간을 1월 정책대로 두었다면 / 운송이 1월 속도였다면 2~3월 지연율은?"

    python scripts/15_counterfactual_dag.py      # 약 30분 (교차적합 재학습 부트스트랩 포함, CPU 2코어)

가정한 인과 그래프 (docs/report.md §1.1b)
    주문 특성 X (경로·거리·상품·요일 등) ─→ 약속 기간 P ←─ 시기별 약속 정책
    주문 특성 X ─────────────────────────→ 소요 일수 D ←─ 시기별 운송 상황 (정체)
    지연 = 1[D > P]    (대회 라벨과 같은 날짜 기준)
  - 핵심 가정: P → D 경로가 없다 (약속이 짧아졌다고 판매자·운송사가 더 빨리 보내지 않는다).
    근거: 판매자 인계 시간이 1월 3.5일 → 3월 3.1일로 거의 그대로 (eda).
  - X 가 주어지면 약속 정책과 운송 상황은 서로 독립이다 (관측되지 않은 공통 원인 없음). 검증할 수 없는 가정이다.

방법 (구조적 반사실, g-computation)
  1. 1월과 해당 월 주문을 합쳐 P ~ f(X, 기간) 과 log(1+D) ~ g(X, 기간) 을 LightGBM 으로 학습.
  2. 해당 월 주문마다 실제 X 는 그대로 두고 '기간'만 1월로 바꿨을 때의 예측 차이로
     약속: P̃ = P + [f(X, 1월) − f(X, 해당 월)]   (정책 차이만 옮기고 판매자 등 관측 안 된 주문 고유 편차는 유지)
     소요: D̃ = exp(log(1+D) + [g(X, 1월) − g(X, 해당 월)]) − 1   (운송 상황 차이만큼 비례 이동)
  3. 실제 지연율과 1[D > P̃], 1[D̃ > P], 1[D̃ > P̃] 를 비교해 약속 효과·정체 효과·주문 구성 효과·상호작용으로 나눈다.
  4. 신뢰구간: 해당 월 주문을 날짜 단위로 복원 추출(1,000회), 모델은 고정.
  위약 검정: 1월 전반을 기준, 후반을 '다른 기간'으로 같은 절차를 적용하면 효과가 0 근처여야 한다.

  신뢰구간 두 종류: dag_counterfactual.csv 는 모델 고정·날짜 재표집(조건부 구간, 모델 추정 불확실성 제외),
  dag_crossfit.csv 는 주 블록 교차적합 추정량을 날짜 재표집마다 다시 학습한 구간(모델 불확실성 포함, 100회).

출력: outputs/dag_counterfactual.csv, dag_crossfit.csv, dag_policy_fit.json
"""
import json
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.data import add_label, load_raw  # noqa: E402
from src.features import build_features  # noqa: E402

OUT = config.OUTPUT_DIR
OUT.mkdir(parents=True, exist_ok=True)
X_COLS = ["customer_state", "customer_region", "seller_state_main", "seller_region_main", "lane_region",
          "category_main", "same_state", "same_region", "distance_km", "multi_seller_state",
          "order_item_count", "seller_count", "price_total", "freight_value_total", "freight_ratio",
          "product_weight_g_total", "weight_per_item", "dim_sum_max", "purchase_dow", "purchase_hour"]
PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=30,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=config.SEED, verbose=-1)
N_BOOT = 1000
N_BOOT_REFIT = 100  # 재학습 포함 부트스트랩 (교차적합 추정량)


def crossfit_effects(X, P, D, logD, late, month, week, base_idx, other_idx, jan_rate):
    """주 블록 교차적합: other 주문의 기간 효과는 그 주문이 속한 주를 뺀 데이터로 학습한 모델에서만 예측한다.
    base_idx/other_idx 는 위치 배열(부트스트랩 중복 허용)."""
    dP = np.empty(len(other_idx))
    dL = np.empty(len(other_idx))
    wk_o = week[other_idx]
    for b in np.unique(wk_o):
        hold = wk_o == b
        trn = np.concatenate([base_idx, other_idx[~hold]])
        flag = np.r_[np.zeros(len(base_idx)), np.ones((~hold).sum())]
        Xt = X.iloc[trn].assign(period_other=flag)
        Xh = X.iloc[other_idx[hold]].assign(period_other=1.0)
        for tgt, out in ((P.astype(float), dP), (logD, dL)):
            m = lgb.LGBMRegressor(**PARAMS).fit(Xt, tgt[trn])
            out[hold] = m.predict(Xh.assign(period_other=0.0)) - m.predict(Xh)
    o = other_idx
    p_t = np.round(P[o] + dP)
    d_t = np.round(np.expm1(logD[o] + dL))
    a = late[o].mean()
    lp, ld, lpd = (D[o] > p_t).mean(), (d_t > P[o]).mean(), (d_t > p_t).mean()
    return {"actual": a, "cf_promise_jan": lp, "cf_transit_jan": ld, "cf_both_jan": lpd,
            "promise_effect": a - lp, "congestion_effect": a - ld, "composition_effect": lpd - jan_rate,
            "interaction": (a - jan_rate) - (a - lp) - (a - ld) - (lpd - jan_rate)}


def run_crossfit(df, X, P, D, month, day, rng, in_sample):
    """교차적합 점추정 + 날짜 재표집·재학습 부트스트랩. 기존(in-sample) 추정과 나란히 저장."""
    logD = np.log1p(D.astype(float))
    late = (D > P).astype(float)
    week = df["order_purchase_timestamp"].dt.isocalendar().week.values.astype(int)
    jan_idx = np.where(month == 1)[0]
    rows = []
    for m, name in [(2, "2월"), (3, "3월")]:
        o_idx = np.where(month == m)[0]
        est = crossfit_effects(X, P, D, logD, late, month, week, jan_idx, o_idx, late[jan_idx].mean())
        jd, od = np.unique(day[jan_idx]), np.unique(day[o_idx])
        jby = {d: jan_idx[day[jan_idx] == d] for d in jd}
        oby = {d: o_idx[day[o_idx] == d] for d in od}
        boot = []
        for _ in range(N_BOOT_REFIT):
            bj = np.concatenate([jby[d] for d in rng.choice(jd, len(jd))])
            bo = np.concatenate([oby[d] for d in rng.choice(od, len(od))])
            boot.append(crossfit_effects(X, P, D, logD, late, month, week, bj, bo, late[bj].mean()))
        boot = pd.DataFrame(boot)
        for k, v in est.items():
            lo, hi = np.percentile(boot[k], [2.5, 97.5])
            ins = in_sample[(in_sample["month"] == name) & (in_sample["quantity"] == k)].iloc[0]
            rows.append({"month": name, "quantity": k,
                         "in_sample_pp": ins["value_pp"], "in_sample_ci": f"[{ins['ci_low_pp']}, {ins['ci_high_pp']}]",
                         "crossfit_pp": round(100 * v, 2), "crossfit_ci_low_pp": round(100 * lo, 2),
                         "crossfit_ci_high_pp": round(100 * hi, 2)})
        print(name, "교차적합 완료", flush=True)
    return pd.DataFrame(rows)


def main():
    df = add_label(load_raw())
    X = build_features(df, "A", realtime=False)[X_COLS]
    purchase_day = df["order_purchase_timestamp"].dt.normalize()
    P = (df["order_estimated_delivery_date"] - purchase_day).dt.days.values          # 약속 일수
    D = (df["order_delivered_customer_date"].dt.normalize() - purchase_day).dt.days.values  # 실제 소요 일수
    assert np.array_equal((D > P).astype(int), df["is_late"].values), "라벨 정의와 불일치"
    month = df["order_purchase_timestamp"].dt.month.values
    day = purchase_day.values
    jan = month == 1

    logD = np.log1p(D.astype(float))
    late = (D > P).astype(float)
    fit = {"jan_actual_late": round(late[jan].mean(), 4)}

    def shift(base, other, target):
        """base(1월)∪other 주문으로 target ~ X + [other 기간 여부] 를 학습하고,
        other 주문에서 표시만 0(1월)으로 바꿨을 때의 예측 차이 = 같은 X 에서의 시기 효과."""
        i = base | other
        Xp = X[i].assign(period_other=other[i].astype(int))
        m = lgb.LGBMRegressor(**PARAMS).fit(Xp, target[i])
        Xo = X[other].assign(period_other=1)
        return m.predict(Xo.assign(period_other=0)) - m.predict(Xo)

    def counterfactual(base, other):
        """other 기간 주문에 1월(base) 약속 정책 / 1월 운송 상황을 적용한 지연 여부."""
        dP = shift(base, other, P.astype(float))   # 같은 주문에서 정책 차이만큼 약속 이동 (주문 고유 편차 유지)
        dlogD = shift(base, other, logD)           # 같은 주문에서 운송 상황 차이만큼 소요 일수를 비례 이동
        p_t = np.round(P[other] + dP)
        d_t = np.round(np.expm1(logD[other] + dlogD))
        return p_t, d_t

    p_tilde, D_tilde = P.astype(float).copy(), D.astype(float).copy()
    for m in (2, 3):
        i = month == m
        p_tilde[i], D_tilde[i] = counterfactual(jan, i)
    late_p = (D > p_tilde).astype(float)            # 약속만 1월 정책
    late_d = (D_tilde > P).astype(float)            # 운송만 1월 상황
    late_pd = (D_tilde > p_tilde).astype(float)     # 둘 다 1월 = 주문 구성만 바뀜
    fit["mean_promise_days"] = {int(m): round(float(P[month == m].mean()), 2) for m in (1, 2, 3)}
    fit["mean_counterfactual_promise_days"] = {int(m): round(float(p_tilde[month == m].mean()), 2) for m in (1, 2, 3)}
    fit["mean_transit_days"] = {int(m): round(float(D[month == m].mean()), 2) for m in (1, 2, 3)}
    fit["mean_counterfactual_transit_days"] = {int(m): round(float(D_tilde[month == m].mean()), 2) for m in (1, 2, 3)}

    # 위약 검정: 1월 전반(1~15일)을 기준, 후반(16~31일)을 '다른 기간'으로 같은 절차 → 효과가 0 근처여야 한다
    d1 = df["order_purchase_timestamp"].dt.day.values
    h1, h2 = jan & (d1 <= 15), jan & (d1 > 15)
    pp, dd = counterfactual(h1, h2)
    a2 = late[h2].mean()
    fit["placebo_jan_late_first_half"] = round(late[h1].mean(), 4)
    fit["placebo_jan_late_second_half"] = round(a2, 4)
    fit["placebo_promise_effect_pp"] = round(100 * (a2 - (D[h2] > pp).mean()), 2)
    fit["placebo_congestion_effect_pp"] = round(100 * (a2 - (dd > P[h2]).mean()), 2)
    jan_rate = late[jan].mean()
    rng = np.random.default_rng(config.SEED)

    def effects(idx):
        a, p_, d_, pd_ = late[idx].mean(), late_p[idx].mean(), late_d[idx].mean(), late_pd[idx].mean()
        prom, cong, comp = a - p_, a - d_, pd_ - jan_rate
        return {"actual": a, "cf_promise_jan": p_, "cf_transit_jan": d_, "cf_both_jan": pd_,
                "promise_effect": prom, "congestion_effect": cong, "composition_effect": comp,
                "interaction": (a - jan_rate) - prom - cong - comp}

    rows = []
    for m, name in [(2, "2월"), (3, "3월")]:
        idx = np.where(month == m)[0]
        est = effects(idx)
        days = np.unique(day[idx])
        by_day = {d: idx[day[idx] == d] for d in days}
        boot = []
        for _ in range(N_BOOT):
            pick = rng.choice(days, size=len(days), replace=True)
            boot.append(effects(np.concatenate([by_day[d] for d in pick])))
        boot = pd.DataFrame(boot)
        for k, v in est.items():
            lo, hi = np.percentile(boot[k], [2.5, 97.5])
            rows.append({"month": name, "quantity": k, "value_pp": round(100 * v, 2),
                         "ci_low_pp": round(100 * lo, 2), "ci_high_pp": round(100 * hi, 2)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "dag_counterfactual.csv", index=False)
    # 교차적합 검증: 각 주문의 기간 효과를 그 주문의 주(週)를 뺀 모델로만 예측, 신뢰구간은 재학습 포함
    cf = run_crossfit(df, X, P, D, month, day, np.random.default_rng(config.SEED + 1), out)
    cf.to_csv(OUT / "dag_crossfit.csv", index=False)
    print(cf.to_string(index=False))
    (OUT / "dag_policy_fit.json").write_text(json.dumps(fit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(fit, ensure_ascii=False, indent=2))
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
