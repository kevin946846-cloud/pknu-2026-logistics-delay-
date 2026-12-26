"""E27-1 → results/followup/e27_incomplete_<data>.csv. 사용: python scripts/126_incomplete_orders.py {meituan|olist2017}"""
import importlib.util, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
s = importlib.util.spec_from_file_location("s98", Path(__file__).parent / "98_full_decomp.py"); F = importlib.util.module_from_spec(s); s.loader.exec_module(F); h = F.h; out = []
def run(X, T, e, y, t, taus, W, H, unit, BIN, MAXB, inc, name, wt=None):
    wt = t if wt is None else wt  # wt: 학습 창·경과의 기준 시각, t: 평가 구간의 기준 시각
    for tau in taus:
        C = (tau - wt).dt.total_seconds().to_numpy() / unit; win = (C > 0) & (C <= W); q = (t - tau).dt.total_seconds().to_numpy() / unit; te = (q >= 0) & (q < H) & ~inc
        if min(y[te].sum(), (1 - y[te]).sum()) < 5: continue
        cl = win & (T <= C); dur = np.where(cl, T, C).clip(min=1e-3); r = dict(tau=str(tau), n_inc=int((win & inc).sum()), n_win=int(win.sum()))
        for tag, keep in (("0", ~inc), ("1", np.ones(len(inc), bool))):
            for nm, m in (("W", win), ("K", win & (cl | (e <= C))), ("M", win & (e <= C))):
                m = m & keep; mod, _ = h.fit_dth(X[m].reset_index(drop=True), dur[m], cl[m], e[m], BIN, MAXB); r[nm + tag] = A(y[te], h.late_prob(mod, X[te], e[te], BIN, MAXB))
        out.append(r); pd.DataFrame(out).to_csv(f"results/followup/e27_incomplete_{name}.csv", index=False); print(r, flush=True)
if sys.argv[1] == "meituan":
    mt = F._load("m49", "49_meituan_prereg.py"); real = pd.read_csv
    class Z:  # 완료 기록이 없는 주문의 도착 시각을 먼 미래로 채워 같은 load() 를 통과시킨다
        pass
    FAR = 4102444800
    def rd(f, *a, **k):
        w = real(f, *a, **k); g = w.groupby("order_id").arrive_time.transform("max"); w.loc[g <= 0, "arrive_time"] = FAR; return w
    mt.pd.read_csv = rd; d = mt.load(); mt.pd.read_csv = real
    inc = (d["T"] > 1e6).to_numpy(); print("완료 기록 없는 주문", inc.sum(), len(d)); X = mt.features(d).drop(columns=["hour"]); T = np.where(inc, np.inf, d["T"]); e = d.e.to_numpy()
    taus = [pd.Timestamp(x) + pd.Timedelta(hours=hh) for x in pd.date_range("2022-10-18", "2022-10-24") for hh in range(10, 22, 2)]
    run(X, T, e, (T > e).astype(int), d.a, taus, 120, mt.TEST_MIN, 60, 5., 36, inc, "meituan")
else:
    sys.path.insert(0, str(F.ROOT)); o = F._load("o85", "85_olist2017_prereg.py"); orig = o.load_tables; far = pd.Timestamp("2099-01-01")
    def lt():
        t = dict(orig()); q = t["orders"].copy(); bad = (q.order_status != "delivered") | q.order_delivered_customer_date.isna(); q.loc[bad, "order_delivered_customer_date"] = far
        q["order_delivered_carrier_date"] = q.order_delivered_carrier_date.fillna(far); q["order_status"] = "delivered"; t["orders"] = q; return t
    o.load_tables = lt; d = o.load(); inc = (d["T"] > 5000).to_numpy(); print("미배송 주문", inc.sum(), len(d)); X = o.features(d); T = np.where(inc, np.inf, d["T"]); e = d.e.to_numpy()
    run(X, T, e, np.where(inc, 1, d.is_late).astype(int), d.order_purchase_timestamp, pd.date_range("2017-04-03", "2017-12-25", freq="W-MON"), o.W_DAYS, o.TEST_DAYS, 86400, 1., o.W_DAYS, inc, "olist2017", wt=d.order_approved_at)
