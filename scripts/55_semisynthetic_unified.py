"""반합성 실험 통일 재실행 (심사 의견 대응: 실험마다 AFT 시작점·척도 규칙이 달랐던 문제).

모든 반합성 실험을 하나의 규칙으로 돌린다.
  시작점  : 관측 완료 건 log T 의 중앙값 (AFT_BASE = "obs_median")
  척도    : 생성기의 참 σ = 0.45 로 고정, 확률 계산에도 같은 값 (AFT_SCALE = σ, SIGMA_FROM = "scale")
  모형    : censored(진행 중 건 중도절단) 과 arrived(완료 건만) 의 같은 XGBoost AFT
척도·시작점을 바꾸는 비교는 'scale' 실험(6.8절)과 6.2절에서만 한다.

실험 (exp 열):
  phase     : 위상도(5.2절) — 균일/지역 × δ ∈ {1, 1.5, 2, 3} × s ∈ {0.5, 1, 1.5} × 시드 10
  stress    : 가정 위반(6.6절) — base / abrupt / skewed / abrupt_regional × δ ∈ {1, 1.5, 2} × s = 1 × 시드 5
  infcens   : 정보적 중도절단(6.7절) — 균일 δ ∈ {1, 2}, 지역 δ = 2 × 취소율 {0, 0.05, 0.15} × 시드 5
  scale     : 척도 진단(6.8절) — 같은 규칙에서 척도만 1.0(참값의 약 2.2배)으로 바꾼 것, 균일 δ ∈ {1, 3}, 지역 δ = 3 × 시드 5

실행: python scripts/55_semisynthetic_unified.py 출력.csv [실험 이름 ...]
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("rq1", HERE / "30_rq1_semisynthetic.py")
rq1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rq1)
spec34 = importlib.util.spec_from_file_location("p34", HERE / "34_rq1_hetero_drift.py")
p34 = importlib.util.module_from_spec(spec34)
spec34.loader.exec_module(p34)


def ramp(days):
    def f(tdays, t0_days, delta):
        r = np.clip((tdays - t0_days) / days, 0, 1)
        return 1.0 + (delta - 1.0) * r
    return f


def protocol(scale=None):
    rq1.AFT_BASE = "obs_median"
    rq1.AFT_SCALE = rq1.SIGMA if scale is None else scale
    rq1.SIGMA_FROM = "scale"


def cell(G, delta, s, seed, ramp_days=14.0, mask=None, noise="normal", rate=0.0, common_e=False):
    X, t, mu, promised, resid = G["X"], G["t"], G["mu"], G["promised"], G["resid"]
    if common_e:  # 기제 분리: 모든 건에 같은 약속 기간(관측 약속 기간의 중앙값)
        promised = np.full(len(promised), float(np.median(promised)))
    rng = np.random.default_rng(seed)
    t0 = (rq1.T0 - pd.Timestamp("2018-01-01")).days
    eps = rq1.SIGMA * rng.standard_normal(len(t)) if noise == "normal" else rng.choice(resid, len(t))
    dr = ramp(ramp_days)(t, t0, delta)
    if mask is not None:
        dr = np.where(mask, dr, 1.0)
    T = np.exp(mu + np.log(s) + np.log(dr) + eps)
    e = s * promised
    y = (T > e).astype(int)
    keep = np.ones(len(T), bool)
    if rate > 0:
        rank = pd.Series(np.log(T)).rank(pct=True).to_numpy()
        keep = rng.random(len(T)) >= rate * 2 * rank
    rows = []
    for tau in rq1.TAUS:
        tau_d = (tau - pd.Timestamp("2018-01-01")).days
        win = keep & (t >= tau_d - rq1.W_DAYS) & (t < tau_d)
        te = keep & (t >= tau_d) & (t < tau_d + 7)
        C = tau_d - t
        arrived = win & (T <= C)
        lo = np.where(T[win] <= C[win], T[win], C[win]).clip(min=0.01)
        hi = np.where(T[win] <= C[win], T[win], np.inf)
        preds = {"censored": rq1.aft_fit_predict(X[win], lo, hi, X[te], e[te], seed=seed),
                 "arrived": rq1.aft_fit_predict(X[arrived], T[arrived], T[arrived], X[te], e[te], seed=seed)}
        yt = y[te]
        for k, p in preds.items():
            rows.append(dict(tau=tau.date().isoformat(), model=k, auc=roc_auc_score(yt, p),
                             brier=brier_score_loss(yt, np.clip(p, 0, 1)), pcoc=float(np.mean(p) / yt.mean()),
                             late_rate=float(yt.mean())))
    return rows


def main(out, exps):
    df, X, t, real_T, promised = rq1.load()
    mu = rq1.fit_generator(X, real_T, t)
    pre = t < 31
    resid = np.log(real_T[pre]) - mu[pre]
    resid = resid - np.median(resid)
    regions, _ = p34.pick_affected(X)
    aff = X["customer_region"].astype(str).isin(regions).to_numpy()
    G = dict(X=X, t=t, mu=mu, promised=promised, resid=resid)
    plan = []
    if "phase" in exps:
        for drift, mask in (("uniform", None), ("regional", aff)):
            for delta in (1.0, 1.5, 2.0, 3.0):
                for s in (0.5, 1.0, 1.5):
                    plan.append(("phase", dict(drift=drift, delta=delta, s=s), dict(mask=mask), range(10), None))
    if "stress" in exps:
        for name, kw in (("base", {}), ("abrupt", dict(ramp_days=1.0)), ("skewed", dict(noise="resid")),
                         ("abrupt_regional", dict(ramp_days=1.0, mask=aff))):
            for delta in (1.0, 1.5, 2.0):
                plan.append(("stress", dict(scenario=name, delta=delta, s=1.0), kw, range(5), None))
    if "infcens" in exps:
        for drift, delta, mask in (("uniform", 1.0, None), ("uniform", 2.0, None), ("regional", 2.0, aff)):
            for rate in (0.0, 0.05, 0.15):
                plan.append(("infcens", dict(drift=drift, delta=delta, s=1.0, rate=rate), dict(mask=mask, rate=rate),
                             range(5), None))
    if "scale" in exps:
        for drift, delta, mask in (("uniform", 1.0, None), ("uniform", 3.0, None), ("regional", 3.0, aff)):
            for scale_name, scale in (("true_sigma", None), ("scale_1.0", 1.0), ("scale_0.6sigma", 0.6 * rq1.SIGMA)):
                plan.append(("scale", dict(drift=drift, delta=delta, s=1.0, scale_rule=scale_name), dict(mask=mask),
                             range(5), scale))
    if "mech" in exps:  # 기제 분리(3차 심사 대응): 약속 기간(건별/공통) × 드리프트(없음/균일/지역), δ = 2, s = 1, 시드 10
        for e_mode in ("per_case", "common"):
            for drift, delta, mask in (("none", 1.0, None), ("uniform", 2.0, None), ("regional", 2.0, aff)):
                plan.append(("mech", dict(drift=drift, delta=delta, s=1.0, e_mode=e_mode),
                             dict(mask=mask, common_e=(e_mode == "common")), range(10), None))
    rows, t0 = [], time.time()
    done = set()
    if Path(out).exists():  # 이어 돌리기: 이미 끝난 칸은 건너뛴다
        old = pd.read_csv(out)
        rows = old.to_dict("records")
        kcols = [c for c in ("exp", "drift", "scenario", "delta", "s", "rate", "scale_rule", "e_mode") if c in old]
        done = {tuple(str(r.get(c)) for c in kcols) for r in rows}
    for exp, key, kw, seeds, scale in plan:
        rec = {"exp": exp, **key}
        if done and tuple(str(rec.get(c, float("nan"))) for c in kcols) in done:
            continue
        protocol(scale)
        for seed in seeds:
            for r in cell(G, key["delta"], key["s"], seed, **kw):
                rows.append({"exp": exp, **{k: v for k, v in key.items()}, "seed": seed, **r})
        print(f"{exp} {key} ({time.time()-t0:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or ["phase", "stress", "infcens", "scale"])
