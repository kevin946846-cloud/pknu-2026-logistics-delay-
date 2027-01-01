"""사전 등록 검증: Boston 311 2023~2025 (docs/preregistration_boston2023.md). 재튜닝 없음.

전처리·피처·AFT·분류기는 scripts/40_boston311.py, 기한 상대 위험 모형은 scripts/57 의 boston 설정 그대로다.
바꾸는 것은 연구 기간뿐이다: 접수 2023-01-01 ~ 2025-12-31, 판단 시점 2023-04-01 ~ 2025-12-01 매월 1일,
테스트 라벨의 관측 끝(END) = 자료의 마지막 접수 시각 + 1일.

사용: BOSTON2023_DIR=<연도별 CSV 폴더> python scripts/63_boston2023_prereg.py
출력: outputs/boston2023_prereg.csv (판단 시점 × 모형), outputs/pred_boston2023.parquet (건별 예측)
"""
import glob
import importlib.util
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "outputs"
SRC = Path(os.environ.get("BOSTON2023_DIR", ROOT / "data/external/boston311_2023"))
MIN_CLASS = int(os.environ.get("BOSTON2023_MIN_CLASS", 5))


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, str(HERE / file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


b = _load("b40", "40_boston311.py")
h = _load("h57", "57_deadline_hazard_all.py")


def load():
    cols = ["case_enquiry_id", "open_dt", "sla_target_dt", "closed_dt", "on_time", "case_status"] + b.CATS
    parts = [pd.read_csv(f, usecols=cols, low_memory=False) for f in sorted(glob.glob(str(SRC / "*.csv")))]
    d = pd.concat(parts, ignore_index=True).drop_duplicates("case_enquiry_id")
    for c in ["open_dt", "sla_target_dt", "closed_dt"]:
        d[c] = pd.to_datetime(d[c], errors="coerce", format="mixed")
    d = d[d.open_dt.notna() & d.sla_target_dt.notna()]
    d = d[(d.open_dt >= "2023-01-01") & (d.open_dt < "2026-01-01")]
    d["e"] = (d.sla_target_dt - d.open_dt).dt.total_seconds() / 86400
    d = d[d.e > 1 / 24]
    d["T"] = (d.closed_dt - d.open_dt).dt.total_seconds() / 86400
    d.loc[d["T"] < 0, "T"] = np.nan
    return d.sort_values("open_dt").reset_index(drop=True)


def main():
    d = load()
    END = d.open_dt.max().normalize() + pd.Timedelta(days=1)
    print(f"cases {len(d)}, open_dt {d.open_dt.min()} ~ {d.open_dt.max()}, END {END}", flush=True)
    X = b.features(d)
    T, e = d["T"].to_numpy(), d.e.to_numpy()
    Cend = (END - d.open_dt).dt.total_seconds().to_numpy() / 86400
    rows, preds_all, t0 = [], [], time.time()
    for tau in pd.date_range("2023-04-01", "2025-12-01", freq="MS"):
        win = ((d.open_dt >= tau - pd.Timedelta(days=b.W_DAYS)) & (d.open_dt < tau)).to_numpy()
        te = ((d.open_dt >= tau) & (d.open_dt < tau + pd.Timedelta(days=b.TEST_DAYS))).to_numpy()
        C = (tau - d.open_dt).dt.total_seconds().to_numpy() / 86400
        closed_before = win & np.isfinite(T) & (T <= C)
        known = win & (closed_before | (e <= C))
        yte = np.where(np.isfinite(T), (T > e).astype(float), np.where(Cend > e, 1.0, np.nan))[te]
        ok = np.isfinite(yte)
        Xte, ete, yte = X[te][ok], e[te][ok], yte[ok].astype(int)
        if yte.sum() < MIN_CLASS or (1 - yte).sum() < MIN_CLASS or win.sum() == 0:
            print(f"{tau.date()} 제외: 테스트 {len(yte)}건, 지연 {int(yte.sum())}건", flush=True)
            continue
        lo = np.where(closed_before[win], T[win], C[win]).clip(min=1e-3)
        hi = np.where(closed_before[win], T[win], np.inf)
        scale = float(np.std(np.log(np.clip(T[closed_before], 1e-3, None))) * 0.5)
        preds = {"censored": b.aft_late(b.fit_aft(X[win], lo, hi, scale), Xte, ete, scale)}
        Ta = T[closed_before].clip(min=1e-3)
        preds["arrived"] = b.aft_late(b.fit_aft(X[closed_before], Ta, Ta, scale), Xte, ete, scale)
        yk = np.where(closed_before, (T > e), True)[known].astype(int)
        preds["known"] = b.clf(X[known], yk, Xte)
        m, _ = h.fit_dth(X[win], lo, closed_before[win], e[win], 1.0, 60)
        preds["dth_dl"] = h.late_prob(m, Xte, ete, 1.0, 60)
        h.record(rows, dict(tau=tau.date().isoformat(), n_train=int(win.sum()), n_test=len(yte),
                            late_rate=float(yte.mean()), scale=scale), preds, yte)
        preds_all.append(pd.DataFrame({"data": "boston2023", "tau": tau.date().isoformat(), "y": yte, **preds}))
        pd.DataFrame(rows).to_csv(OUT / "boston2023_prereg.csv", index=False)
        pd.concat(preds_all).to_parquet(OUT / "pred_boston2023.parquet", index=False)
        a = {r["model"]: r["auc"] for r in rows[-4:]}
        print(f"{tau.date()} late={yte.mean():.3f} AUC c/a/k/h={a['censored']:.3f}/{a['arrived']:.3f}/"
              f"{a['known']:.3f}/{a['dth_dl']:.3f} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
