"""RQ1 파일럿: 라벨 지연 길이 x 드리프트 크기 격자에서 학습 표본 전략 비교 (반합성).

실제 주문의 피처(X)와 약속 기간은 그대로 두고, 배송 소요시간 T만 합성한다.
    log T_i = mu(x_i) + log s + log m(t_i) + sigma * eps_i
    e_i    = s * promised_days_i                      (약속 기간도 같은 배율 s)
    m(t)   = 1 (t < t0),  t0부터 14일 동안 1 -> delta 로 선형 증가, 이후 delta
s 는 라벨 지연 길이(배송이 길수록 결과 확정이 늦다), delta 는 드리프트 크기.

판단 시점 tau 마다 [tau-W, tau) 에 구매된 주문으로 학습하고, [tau, tau+7) 구매 주문의
실제(합성) 지연 여부로 평가한다. 학습 표본 전략:
    oracle      : 창 안 모든 주문의 실제 라벨 (미래 정보, 상한)
    complete    : tau 까지 도착한 주문만 (분류)
    known       : 라벨이 확정된 주문 = 도착했거나 예정일이 지난 주문 (분류)
    ipcw        : known + 도착으로만 확정된 주문에 1/F_KM(C) 가중 (분류)
    survival    : 창 안 모든 주문, 미도착은 C=tau-t 에서 우측 중도절단 (XGBoost AFT)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from scipy.stats import norm
from sklearn.metrics import roc_auc_score, brier_score_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data as D, features as F  # noqa: E402

OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

T0 = pd.Timestamp("2018-02-15")
TAUS = [pd.Timestamp(d) for d in ("2018-02-22", "2018-03-01", "2018-03-08", "2018-03-15")]
W_DAYS = 60
SIGMA = 0.45
AFT_SCALE = 1.0      # XGBoost AFT 분포 척도 (실제 연구는 0.6~0.8로 튜닝)
SIGMA_FROM = "resid"  # 예측 시 sigma: "resid"=관측 잔차 표준편차, "scale"=AFT_SCALE
AFT_BASE = "none"   # "obs_median": 시작점을 관측 사건 log T 중앙값으로 (33번 진단: 기본값 0.5 시작은 중도절단 시 AUC를 깎음)


def load():
    df = D.add_label(D.load_raw()).reset_index(drop=True)
    X = F.build_features(df, "A", realtime=False)
    num, cat = F.feature_lists("A", realtime=False, drop=("promised_busdays",))
    X = X[num + cat]
    t = (df["order_purchase_timestamp"] - df["order_purchase_timestamp"].min()).dt.total_seconds() / 86400
    real_T = (df["order_delivered_customer_date"] - df["order_purchase_timestamp"]).dt.total_seconds() / 86400
    promised = X["promised_days"].clip(lower=2).to_numpy(float)
    return df, X, t.to_numpy(), real_T.clip(lower=0.5).to_numpy(), promised


def fit_generator(X, real_T, t):
    """mu(x): 1월(드리프트 전) 실제 소요시간으로 학습한 log T 회귀."""
    pre = t < 31
    m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31,
                          min_child_samples=40, verbose=-1, random_state=0)
    m.fit(X[pre], np.log(real_T[pre]))
    return m.predict(X)


def drift(tdays, t0_days, delta):
    ramp = np.clip((tdays - t0_days) / 14.0, 0, 1)
    return 1.0 + (delta - 1.0) * ramp


def km_cdf(time_obs, event):
    """Kaplan-Meier F(t) = 1 - S(t) 를 계단 함수로 반환."""
    order = np.argsort(time_obs)
    tt, ee = time_obs[order], event[order]
    uniq, idx = np.unique(tt, return_index=True)
    n = len(tt)
    at_risk = n - idx
    d = np.add.reduceat(ee, idx)
    S = np.cumprod(1 - d / at_risk)
    def F_(x):
        k = np.searchsorted(uniq, x, side="right") - 1
        return np.where(k < 0, 0.0, 1 - S[np.clip(k, 0, None)])
    return F_


def clf_fit_predict(Xtr, ytr, Xte, w=None, seed=0):
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                           min_child_samples=30, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, verbose=-1, random_state=seed)
    m.fit(Xtr, ytr, sample_weight=w)
    return m.predict_proba(Xte)[:, 1]


def aft_fit_predict(Xtr, lo, hi, Xte, e_te, seed=0):
    dtr = xgb.DMatrix(Xtr, enable_categorical=True)
    dtr.set_float_info("label_lower_bound", lo)
    dtr.set_float_info("label_upper_bound", hi)
    params = dict(objective="survival:aft", eval_metric="aft-nloglik",
                  aft_loss_distribution="normal", aft_loss_distribution_scale=AFT_SCALE,
                  tree_method="hist", learning_rate=0.05, max_depth=5,
                  min_child_weight=10, subsample=0.8, colsample_bytree=0.8, seed=seed)
    if AFT_BASE == "obs_median":
        obs0 = np.isfinite(hi)
        params["base_score"] = float(np.exp(np.median(np.log(lo[obs0]))))
    b = xgb.train(params, dtr, num_boost_round=300)
    mu = b.predict(xgb.DMatrix(Xte, enable_categorical=True), output_margin=True)
    # 학습 잔차 척도 추정 대신 aft scale(1.0)을 쓰면 확률이 무뎌지므로,
    # 관측된 사건의 잔차로 sigma 를 추정한다.
    mu_tr = b.predict(dtr, output_margin=True)
    obs = np.isfinite(hi)
    sig = np.std(np.log(lo[obs]) - mu_tr[obs]) if obs.sum() > 50 else 0.5
    if SIGMA_FROM == "scale":
        sig = AFT_SCALE
    return 1 - norm.cdf((np.log(e_te) - mu) / max(sig, 0.05))


def run_cell(X, t, mu, promised, delta, s, seed, noise="normal", resid=None):
    rng = np.random.default_rng(seed)
    t0 = (T0 - pd.Timestamp("2018-01-01")).days
    eps = SIGMA * rng.standard_normal(len(t)) if noise == "normal" else rng.choice(resid, len(t))
    T = np.exp(mu + np.log(s) + np.log(drift(t, t0, delta)) + eps)
    e = s * promised
    y = (T > e).astype(int)
    rows = []
    for tau in TAUS:
        tau_d = (tau - pd.Timestamp("2018-01-01")).days
        win = (t >= tau_d - W_DAYS) & (t < tau_d)
        te = (t >= tau_d) & (t < tau_d + 7)
        C = tau_d - t
        arrived = win & (T <= C)
        known = win & ((T <= C) | (e <= C))
        Xte, yte, ete = X[te], y[te], e[te]
        preds = {}
        preds["oracle"] = clf_fit_predict(X[win], y[win], Xte, seed=seed)
        preds["complete"] = clf_fit_predict(X[arrived], y[arrived], Xte, seed=seed)
        preds["known"] = clf_fit_predict(X[known], y[known], Xte, seed=seed)
        # IPCW: 예정일 전 도착으로만 확정된 주문은 P(T<=C) 가 작을수록 크게 가중
        Fkm = km_cdf(np.minimum(T[win], C[win]), (T[win] <= C[win]).astype(float))
        kn_idx = np.where(known)[0]
        w = np.ones(len(kn_idx))
        only_arr = (e[kn_idx] > C[kn_idx])
        w[only_arr] = 1.0 / np.clip(Fkm(C[kn_idx][only_arr]), 0.05, 1)
        preds["ipcw"] = clf_fit_predict(X[known], y[known], Xte, w=w, seed=seed)
        lo = np.where(T[win] <= C[win], T[win], C[win]).clip(min=0.01)
        hi = np.where(T[win] <= C[win], T[win], np.inf)
        preds["survival"] = aft_fit_predict(X[win], lo, hi, Xte, ete, seed=seed)
        # 분해용: 모델 종류 효과(oracle 라벨로 AFT)와 중도절단 효과(도착 주문만으로 AFT)
        preds["survival_oracle"] = aft_fit_predict(X[win], T[win], T[win], Xte, ete, seed=seed)
        preds["survival_complete"] = aft_fit_predict(X[arrived], T[arrived], T[arrived], Xte, ete, seed=seed)
        base = dict(noise=noise, delta=delta, s=s, seed=seed, tau=tau.date().isoformat(),
                    n_train_win=int(win.sum()), n_complete=int(arrived.sum()), n_known=int(known.sum()),
                    late_rate_train_true=float(y[win].mean()), late_rate_test=float(yte.mean()),
                    n_test=int(te.sum()))
        for k, p in preds.items():
            rows.append({**base, "strategy": k,
                         "auc": roc_auc_score(yte, p) if 0 < yte.sum() < len(yte) else np.nan,
                         "brier": brier_score_loss(yte, np.clip(p, 0, 1)),
                         "mean_pred": float(np.mean(p))})
    return rows


def main(deltas=(1.0, 1.15, 1.3, 1.5), scales=(0.5, 1.0, 1.5), seeds=(0, 1, 2),
         noises=("normal",), out_name="rq1_pilot_raw.csv"):
    df, X, t, real_T, promised = load()
    mu = fit_generator(X, real_T, t)
    pre = t < 31
    resid = np.log(real_T[pre]) - mu[pre]          # 1월 실제 잔차 (치우친 분포) 재표집용
    resid = resid - np.median(resid)
    rows = []
    t_start = time.time()
    for noise in noises:
        for delta in deltas:
            for s in scales:
                for seed in seeds:
                    rows += run_cell(X, t, mu, promised, delta, s, seed, noise=noise, resid=resid)
                print(f"{noise} delta={delta} s={s} done ({time.time()-t_start:.0f}s)", flush=True)
                pd.DataFrame(rows).to_csv(OUT / out_name, index=False)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / out_name, index=False)
    return res


if __name__ == "__main__":
    main()
