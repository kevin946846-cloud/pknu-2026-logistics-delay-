"""(E21-3: 같은 스크립트에 상위 10% 포착률을 더해 103 의 결과를 다시 만든다) E15 보조(결과를 본 뒤 추가, 판정 없음): 같은 판단 시점에서 표본 K, M 으로 학습한 LightGBM 분류기와, 첫 판단 시점 W 재적합 일치 확인.
출력: outputs/e15c/<data>__<tau>.csv (AUC cK, cM), results/followup/e15_refit_check.csv
사용: OMP_NUM_THREADS=1 python scripts/103_clf_and_check.py <data>... """
import re, sys, importlib.util
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
HERE = Path(__file__).resolve().parent
s = importlib.util.spec_from_file_location("f98", HERE / "98_full_decomp.py"); F = importlib.util.module_from_spec(s); s.loader.exec_module(F)
OUT = HERE.parent / "outputs"; (OUT / "e15c2").mkdir(exist_ok=True)
WP = {"boston": "pred_all_boston", "boston2023": "pred_boston2023", "meituan": "pred_dth_meituan", "olist2018": "pred_dth_olist", "olist2017": "pred_olist2017", "philly": "pred_philly"}


def rec10(y, p):  # 상위 10% 포착률(scripts/100 과 같은 규칙)
    ix = np.argsort(-p, kind="stable")[:max(1, int(np.ceil(len(y) * .1)))]; return y[ix].sum() / y.sum()


def one(name, tau, X, late, K, M, te, y, extra=None):
    f = OUT / "e15c2" / f"{name}__{re.sub('[^0-9A-Za-z-]', '_', tau)}.csv"
    if f.exists():
        return
    r = dict(set=name, tau=tau)
    for nm, s in (("cK", K), ("cM", M)):
        p = F.h.lgbm().fit(X[s], late[s].astype(int)).predict_proba(X[te])[:, 1] if len(np.unique(late[s])) == 2 else np.zeros(te.sum())
        r["auc_" + nm], r["pcoc_" + nm] = roc_auc_score(y[te], p), p.mean() / y[te].mean()
        r["rec10_" + nm] = rec10(y[te], p)
    pd.DataFrame([{**r, **(extra or {})}]).to_csv(f, index=False)


for name in sys.argv[1:]:
    if name == "lade":
        import glob
        lade = F._load("l46", "46_lade_deadline_hazard.py").lade
        for f0 in sorted(glob.glob(str(F.ROOT / "data/external/lade/pickup_*.parquet"))):
            d = lade.load_city(f0); X = lade.features(d); T, e = d["T"].to_numpy(), d.e.to_numpy(); y = (T > e).astype(int); city = d.city.iat[0]
            for day in pd.date_range("2022-05-16", "2022-10-30", freq="2D"):
                tau = day + pd.Timedelta(hours=12)
                te = ((d.a >= tau) & (d.a < tau + pd.Timedelta(hours=lade.TEST_H))).to_numpy()
                if y[te].sum() < 5 or (1 - y[te]).sum() < 5: continue
                C = (tau - d.a).dt.total_seconds().to_numpy() / 3600
                win = ((d.a >= tau - pd.Timedelta(hours=24)) & (d.a < tau)).to_numpy(); cl = win & (d.p <= tau).to_numpy()
                one("lade", f"{city}_{tau.date()}", X, y, win & (cl | (e <= C)), win & (e <= C), te, y, dict(data="lade_" + city, dt=str(tau)))
        continue
    gen = {"meituan": F.meituan, "olist2017": F.olist2017, "olist2018": F.olist2018}.get(name, lambda: F.city311(name))()
    for i, (tau, go) in enumerate(gen):
        X, dur, cl, e, win, C, te, y, BIN, MAXB, *km = go()
        if y[te].sum() < 5 or (1 - y[te]).sum() < 5: continue
        K, M = km if km else (win & (cl | (e <= C)), win & (e <= C))
        late = np.where(cl, dur > e, True)
        one(name, tau, X, late, K, M, te, y)
        if i == 0 and False:
            m, _ = F.h.fit_dth(X[win].reset_index(drop=True), dur[win], cl[win], e[win], BIN, MAXB)
            p = F.h.late_prob(m, X[te], e[te], BIN, MAXB)
            w = pd.read_parquet(OUT / f"{WP[name]}.parquet", columns=["tau", "dth_dl"]); w = w[w.tau.astype(str) == tau].dth_dl.to_numpy()
            print(name, tau, "refit max |diff| =", np.abs(p - w).max(), "AUC", roc_auc_score(y[te], p), roc_auc_score(y[te], w), flush=True)
            if name in ("philly", "boston", "boston2023"):
                L = 90
                print("  test share e>L:", (e[te] > L).mean(), " e>0.5L:", (e[te] > .5 * L).mean(), " train e quantiles W/M:", np.quantile(e[win], [.5, .75, .9]), np.quantile(e[M], [.5, .75, .9]), flush=True)
