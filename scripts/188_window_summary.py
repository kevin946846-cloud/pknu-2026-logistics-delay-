"""E51 요약(docs/plan_E50_split_window.md): 학습 창을 설정과 함께 과거 로그 손실로 고른다 → results/tuned/e51_summary.csv, e51_diff.csv, e51_by_tau.csv
기호: cK, cM 기본 창(90일, LaDe 24시간), * 창을 고른 것, o 절편 보정, W 기본 창의 전체 창 위험 모형. 사용: python scripts/188_window_summary.py"""

import glob, importlib.util
from pathlib import Path
import numpy as np, pandas as pd

s = importlib.util.spec_from_file_location("s186", "scripts/186_split_hybrid_capacity.py")
src = Path("scripts/186_split_hybrid_capacity.py").read_text()
ns = {"__name__": "x"}
exec(compile(src[: src.index("SM, DF, BT, REL = ")], "186", "exec"), ns)
A, boot, off, sg, lg, rec, BLOCK, HOR, R, Tq = (ns[k] for k in ("A", "boot", "off", "sg", "lg", "rec", "BLOCK", "HOR", "R", "Tq"))
SM, DF, BT = [], [], []
for name in ("boston", "boston2023", "philly", "dc", "lade"):
    L0, LS, u = (24, (24, 48, 72), "h") if name == "lade" else (90, (30, 90, 180, 365), "D")
    rows = []
    D = []
    for f in sorted(glob.glob(f"outputs/e51/{name}__*.parquet")):
        g = pd.read_parquet(f)
        b = Path(f).name
        day = b.split("__")[1][:10]
        r0 = pd.read_parquet(
            f"outputs/e40/{day}.parquet"
            if name == "dc"
            else (f"outputs/e33/{b}" if name == "lade" else glob.glob(f"outputs/e33/{name}__{day}*.parquet")[0])
        )
        r1 = None if name == "lade" else pd.read_parquet(glob.glob(f"outputs/e47/{name}__{day}*.parquet")[0])
        assert (g.y.to_numpy() == r0.y.to_numpy()).all() and (r1 is None or (g.y.to_numpy() == r1.y.to_numpy()).all())
        P = {}
        for a in ("cK", "cM", "W"):
            for L in LS:
                h, t = (
                    (r0, f"{a}_")
                    if L == L0
                    else (r1, "cM180_") if (a == "cM" and L == 180 and r1 is not None) else (g, f"{a}{L}_")
                )
                if a == "W" and L != L0:
                    continue
                for i in range(6):
                    P[(a, L, i)] = h[f"{t}{i}"].to_numpy(float)
        tau = pd.Timestamp(str(g.tau.iat[0]))
        tau = tau.tz_localize(None) if tau.tzinfo else tau
        D.append((str(g.data.iat[0]), tau, g.y.to_numpy(float), g.e.to_numpy(float), P))
    for city in dict.fromkeys(d[0] for d in D):
        C = sorted([d for d in D if d[0] == city], key=lambda d: d[1])
        Y, E = np.concatenate([d[2] for d in C]), np.concatenate([d[3] for d in C])
        src_ = np.concatenate([np.full(len(d[2]), i) for i, d in enumerate(C)])
        mat = np.concatenate([(d[1] + pd.to_timedelta(HOR[name] + d[3], unit=u)).to_numpy().astype("datetime64[ns]") for d in C])
        PP = {k: np.concatenate([d[4][k] for d in C]) for k in C[0][4]}
        LL = {
            k: -(Y * np.log(np.clip(v, 1e-6, 1 - 1e-6)) + (1 - Y) * np.log1p(-np.clip(v, 1e-6, 1 - 1e-6))) for k, v in PP.items()
        }
        for j, d in enumerate(C):
            m, now = (mat <= np.datetime64(d[1])) & (src_ < j), src_ == j
            y, e, yy, ee = Y[now], E[now], Y[m], E[m]
            ok = m.sum() >= 200 and yy.sum() >= 10
            if not 5 <= y.sum() <= len(y) - 5:
                continue
            pk = lambda a, Ls: min(((a, L, i) for L in Ls for i in range(6)), key=lambda k: LL[k][m].mean()) if ok else (a, L0, 3)
            sel = {
                "cK": pk("cK", (L0,)),
                "cM": pk("cM", (L0,)),
                "cK*": pk("cK", LS),
                "cM*": pk("cM", LS),
                "W": pk("W", (L0,)),
                **{f"cK{LS[-1]}": pk("cK", LS[-1:]), f"cM{LS[-1]}": pk("cM", LS[-1:])},
            }
            if not ok:
                sel[f"cK{LS[-1]}"], sel[f"cM{LS[-1]}"] = ("cK", LS[-1], 3), ("cM", LS[-1], 3)
            cur, past = {a: PP[k][now] for a, k in sel.items()}, {a: PP[k][m] for a, k in sel.items()}
            ed = np.array([90.0]) if name != "lade" else (np.quantile(ee, [1 / 3, 2 / 3]) if len(ee) else np.array([24.0]))
            gb, gp = np.searchsorted(ed, e, "right"), np.searchsorted(ed, ee, "right")
            for a in ("cK", "cM", "cK*", "cM*"):
                v = cur[a].copy()
                for b in range(len(ed) + 1):
                    s_ = gp == b
                    if s_.sum() >= 200 and min(yy[s_].sum(), (1 - yy[s_]).sum()) >= 10:
                        v[gb == b] = sg(lg(cur[a][gb == b]) + off(lg(past[a][s_]), yy[s_]))
                cur[a + "o"] = v
            r = dict(set=name, data=city, tau=str(d[1]), LK=sel["cK*"][1], LM=sel["cM*"][1], late=y.sum(), n=len(y))
            qr = yy.mean() if ok else 0.1
            for a, v in cur.items():
                r["auc_" + a], r["q10_" + a], r["q30_" + a], r["qr_" + a], r["sum_" + a] = (
                    A(y, v),
                    rec(y, v, 0.1),
                    rec(y, v, 0.3),
                    rec(y, v, qr),
                    v.sum(),
                )
            rows.append(r)
    t = pd.DataFrame(rows)
    BT.append(t)
    st = t.data.to_numpy()
    mx = LS[-1]
    ms = [c[4:] for c in t if c.startswith("auc_")]
    for a in ms:
        SM.append(
            dict(
                set=name,
                method=a,
                n=len(t),
                auc=t["auc_" + a].mean(),
                level=t["sum_" + a].sum() / t.late.sum(),
                q10=t["q10_" + a].mean(),
                q30=t["q30_" + a].mean(),
                qr=t["qr_" + a].mean(),
                pick=str((t.LK if a == "cK*" else t.LM).value_counts().to_dict()) if a in ("cK*", "cM*") else "",
            )
        )
    for a, b in (
        ("cK*", "cK"),
        ("cM*", "cM"),
        (f"cK{mx}", "cK"),
        (f"cM{mx}", "cM"),
        ("cM*", "cK*"),
        ("cM", "cK"),
        ("cK*o", "cK*"),
        ("cKo", "cK*"),
        ("cM*o", "cK*o"),
        ("cK*o", "cKo"),
        ("W", "cK*"),
        ("W", "cK*o"),
        ("W", "cM*o"),
    ):
        o = dict(set=name, pair=f"{a} - {b}".replace(str(mx), "max"), n=len(t))
        o.update(zip(("est", "lo", "hi", "lo90", "hi90"), boot(t["auc_" + a] - t["auc_" + b], st, BLOCK[name])))
        x = (t["auc_" + a] - t["auc_" + b]).to_numpy()
        g = pd.Series(x).groupby([st, pd.Series(st).groupby(st).cumcount().to_numpy() // BLOCK[name]]).mean().to_numpy()
        h = Tq.ppf(0.975, len(g) - 1) * g.std(ddof=1) / len(g) ** 0.5
        o["t_lo"], o["t_hi"] = g.mean() - h, g.mean() + h
        for k in ("q10", "q30", "qr"):
            o[k], o[k + "_lo"], o[k + "_hi"], *_ = boot(t[f"{k}_{a}"] - t[f"{k}_{b}"], st, BLOCK[name])
        DF.append(o)
    print(name, len(t), flush=True)
pd.set_option("display.width", 240)
pd.set_option("display.max_rows", 300)
s = pd.DataFrame(SM)
s.to_csv(R + "e51_summary.csv", index=False)
d = pd.DataFrame(DF)
d.to_csv(R + "e51_diff.csv", index=False)
pd.concat(BT).to_csv(R + "e51_by_tau.csv", index=False)
print(s.round(3).to_string())
print(d.round(3).to_string())
