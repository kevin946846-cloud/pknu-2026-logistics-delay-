"""E5 요약: 데이터 4종 × 모형 6종(K, mature, 가중 K, C 조건부 가중, censored AFT, 기한 상대 위험 모형)을 같은 판단 시점에서 비교.

censored·위험 모형 예측은 기존 건별 예측(pred_all_*, LaDe 는 pred_lade + pred_lade_dth_dl), 분류기들은 68번(e5_pred_*).
같은 (데이터, 판단 시점) 안에서 행 순서와 라벨이 같은지 확인한 뒤 붙인다.
판단 시점별 AUC·Brier·PCOC, K 대비 차이의 평균과 이동 블록(길이 3; LaDe 는 도시 층화 단순) 부트스트랩 95% 구간.

사용: python scripts/74_e5_summary.py  →  outputs/e5_summary.csv, outputs/e5_by_tau.csv
"""
import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
O = ROOT / "outputs"
spec = importlib.util.spec_from_file_location("r72", str(HERE / "72_recalibration.py"))
r72 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r72)
MODELS = ["known", "mature", "wK_02", "ipcw_C", "censored", "dth_dl"]


def sets():
    out = {}
    b = pd.read_parquet(O / "pred_all_boston.parquet")
    e5 = pd.read_parquet(O / "e5_pred_boston.parquet").assign(data="boston")
    out["boston"] = r72.align(b.drop(columns=["known"]), e5, ["known", "mature", "wK_02", "ipcw_C"])
    o = pd.read_parquet(O / "pred_all_olist_K.parquet").drop(columns=["known", "known_K", "known_mature"])
    e5 = pd.read_parquet(O / "e5_pred_olist.parquet").assign(data="olist_A")
    out["olist_A"] = r72.align(o, e5, ["known", "mature", "wK_02", "ipcw_C"])
    m = pd.read_parquet(O / "pred_all_meituan.parquet")
    e5 = pd.read_parquet(O / "e5_pred_meituan.parquet").assign(data="meituan")
    out["meituan"] = r72.align(m.drop(columns=["known"]), e5, ["known", "mature", "wK_02", "ipcw_C"])
    if os.environ.get("SKIP_LADE") == "1":
        return out
    # LaDe: 위험 모형은 도시마다 적격 판단 시점의 4번째마다만(72번 load 와 같은 규칙), 나머지 모형은 모든 판단 시점
    la = r72.load()["lade"].drop(columns=["known"])
    e5 = pd.read_parquet(O / "e5_pred_lade.parquet")
    e5["data"] = "lade_" + e5.group
    out["lade"] = r72.align(la, e5, ["known", "mature", "ipcw_C"])
    return out


def boot(v, block, B=4000, rng=np.random.default_rng(0)):
    n = len(v)
    if block:
        k = int(np.ceil(n / 3))
        bs = [v[np.concatenate([np.arange(s, min(s + 3, n)) for s in rng.integers(0, n - 2, k)])[:n]].mean() for _ in range(B)]
    else:
        bs = [rng.choice(v, n).mean() for _ in range(B)]
    return np.quantile(bs, [0.025, 0.975])


def main():
    rows = []
    for name, d in sets().items():
        for (data, tau), g in d.groupby(["data", "tau"], sort=True):
            y = g.y.to_numpy()
            for m in MODELS:
                if g[m].isna().any():
                    continue
                p = g[m].to_numpy()
                rows.append(dict(set=name, data=data, tau=tau, model=m, auc=roc_auc_score(y, p),
                                 brier=brier_score_loss(y, np.clip(p, 0, 1)), pcoc=float(p.mean() / y.mean())))
    bt = pd.DataFrame(rows)
    bt.to_csv(O / "e5_by_tau.csv", index=False)
    summ = []
    for name, g in bt.groupby("set"):
        piv = g.pivot_table(index=["data", "tau"], columns="model", values="auc").sort_index()
        for m in MODELS:
            gm = g[g.model == m]
            r = dict(set=name, model=m, n_taus=len(gm), auc=gm.auc.mean(), brier=gm.brier.mean(), pcoc_median=gm.pcoc.median())
            for ref in ("known", "censored", "mature"):
                if m == ref:
                    continue
                v = (piv[m] - piv[ref]).dropna().to_numpy()
                if len(v) < 3:
                    continue
                lo, hi = boot(v, block=(name != "lade"))
                r[f"dauc_vs_{ref}"], r[f"dauc_vs_{ref}_lo"], r[f"dauc_vs_{ref}_hi"] = v.mean(), lo, hi
                r[f"wins_vs_{ref}"] = int((v > 0).sum())
            summ.append(r)
    s = pd.DataFrame(summ)
    s.to_csv(O / "e5_summary.csv", index=False)
    print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
