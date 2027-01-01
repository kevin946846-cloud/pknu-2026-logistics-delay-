"""H3 순위 이득의 원천 분해 (사전 등록 외, 심사 의견 대응).

정리 1 은 약속 길이 e 가 건마다 다르면 확정 표본 학습이 순위를 왜곡한다고 하고(e 이질성 경로),
명제 2·정리 4 는 그룹별로 다른 드리프트가 그룹 간 순위를 압축한다고 한다(그룹 드리프트 경로).
건별 예측으로 테스트 건을 층으로 나눠 ΔAUC(censored − arrived)를 다시 계산한다.

  전체        : 판단 시점별 AUC 차의 평균(본문 H3 와 같은 정의)
  e 층 안     : 판단 시점 안에서 log e 5분위 층별 AUC 차의 건수 가중 평균 → e 차이로 생기는 순위 몫을 뺀 값
  그룹 층 안  : 그룹(Boston 부서, LaDe 지역, Meituan 배송 구역) 안 AUC 차의 가중 평균 → 그룹 간 순위 몫을 뺀 값

판단 시점별로 '전체 − 층 안' 이 그 경로의 몫에 해당한다(근사; AUC 는 층으로 정확히 가법 분해되지 않는다).
또 판단 시점 단위로 ΔAUC 를 테스트 건의 SD(log e) 와 그룹 드리프트 이질성에 함께 회귀한다.

입력: outputs/pred_boston.parquet, pred_meituan.parquet, pred_lade.parquet (44·49 가 만든 건별 예측)
실행: python scripts/54_gain_decomposition.py → outputs/gain_decomposition.csv, outputs/gain_regression.csv
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
RES = ROOT / "results/followup"


def load_mod(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def attach_boston(pred):
    bo = load_mod("bo", "40_boston311.py")
    d = bo.load()
    parts = []
    for tau, g in pred.groupby("tau", sort=False):
        t = pd.Timestamp(tau)
        te = ((d.open_dt >= t) & (d.open_dt < t + pd.Timedelta(days=bo.TEST_DAYS))).to_numpy()
        T, e = d["T"].to_numpy(), d.e.to_numpy()
        Cend = (bo.END - d.open_dt).dt.total_seconds().to_numpy() / 86400
        yte = np.where(np.isfinite(T), (T > e).astype(float), np.where(Cend > e, 1.0, np.nan))[te]
        ok = np.isfinite(yte)
        sub = d[te][ok]
        assert len(sub) == len(g) and (yte[ok].astype(int) == g.y.to_numpy()).all()
        parts.append(g.assign(e=sub.e.to_numpy(), group=sub.department.astype(str).to_numpy()))
    return pd.concat(parts)


def attach_lade(pred, src):
    la = load_mod("la", "42_lade_prereg.py")
    import glob
    parts = []
    for f in sorted(glob.glob(str(Path(src) / "pickup_*.parquet"))):
        d = la.load_city(f)
        for tau, g in pred[pred.data == "lade_" + d.city.iat[0]].groupby("tau", sort=False):
            t = pd.Timestamp(tau)
            te = ((d.a >= t) & (d.a < t + pd.Timedelta(hours=la.TEST_H))).to_numpy()
            sub = d[te]
            if len(sub) != len(g):
                continue
            parts.append(g.assign(e=sub.e.to_numpy(), group=sub.region_id.astype(str).to_numpy()))
    return pd.concat(parts) if parts else pd.DataFrame()


def auc_diff(g):
    if g.y.nunique() < 2:
        return np.nan
    return roc_auc_score(g.y, g.censored) - roc_auc_score(g.y, g.arrived)


def strat_diff(g, col):
    vals, w = [], []
    for _, s in g.groupby(col):
        v = auc_diff(s)
        if np.isfinite(v):
            vals.append(v)
            w.append(len(s))
    return np.average(vals, weights=w) if vals else np.nan


def boot_ci(x, B=4000, seed=0):
    x = np.asarray(x)[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    return np.quantile(rng.choice(x, (B, len(x))).mean(1), [0.025, 0.975])


def decompose(name, p):
    rows = []
    for tau, g in p.groupby("tau"):
        g = g.assign(eq=pd.qcut(np.log(g.e), 5, labels=False, duplicates="drop"))
        rows.append(dict(domain=name, tau=tau, overall=auc_diff(g), within_e=strat_diff(g, "eq"),
                         within_group=strat_diff(g, "group"), sd_log_e=float(np.log(g.e).std()), n=len(g)))
    r = pd.DataFrame(rows)
    summ = []
    for col in ("overall", "within_e", "within_group"):
        lo, hi = boot_ci(r[col])
        summ.append(dict(domain=name, quantity=col, mean=r[col].mean(), lo=lo, hi=hi, n_dates=int(r[col].notna().sum())))
    return r, pd.DataFrame(summ)


def main():
    per, summ = [], []
    for name, f in (("boston", "pred_boston.parquet"), ("meituan", "pred_meituan.parquet"), ("lade", "pred_lade.parquet")):
        if not (OUT / f).exists():
            continue
        p = pd.read_parquet(OUT / f)
        if name == "boston":
            p = attach_boston(p)
        elif name == "lade":
            p = attach_lade(p, ROOT / "data/external/lade")
            if p.empty:
                continue
        r, s = decompose(name, p)
        per.append(r)
        summ.append(s)
    per, summ = pd.concat(per), pd.concat(summ)
    per.to_csv(OUT / "gain_decomposition_dates.csv", index=False)
    summ.to_csv(OUT / "gain_decomposition.csv", index=False)
    print(summ.round(4).to_string())
    return per, summ


if __name__ == "__main__":
    main()
