"""E33 설정 선택과 요약(docs/plan_E33_tuned_main.md). 사용: python scripts/147_tuned_select.py
1) outputs/e33 의 설정별 예측에서 시점마다 과거의 확정된 평가 건으로 설정을 고른다.
2) tuned/(고른 설정)와 fixed/(가장 자주 뽑힌 설정 하나) 작업 폴더를 만들어 기존 요약 스크립트가 그대로 읽을 형식으로 쓴다.
3) results/tuned/e33_choice.csv(시점별 선택), e33_sens.csv(고정 설정과 AUC 기준 선택의 민감도)."""
import glob, importlib.util, os, re, shutil
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
s = importlib.util.spec_from_file_location("s100", "scripts/100_e15_summary.py"); S = importlib.util.module_from_spec(s); s.loader.exec_module(S)
S.BLOCK["philly"] = 7; SM = ("W", "K", "M", "D", "cK", "cM"); DEF = 3; OUT = Path("results/tuned"); OUT.mkdir(exist_ok=True)


def mirror(root, blk):
    root = Path(root); (root / "outputs").mkdir(parents=True, exist_ok=True); (root / "results/followup").mkdir(parents=True, exist_ok=True); (root / "scripts").mkdir(exist_ok=True)
    for n in ("data", "src", "docs"):
        if not (root / n).exists(): os.symlink(Path(n).resolve(), root / n)
    for f in glob.glob("scripts/*.py"): shutil.copy(f, root / "scripts")
    for f in glob.glob("outputs/*"):
        t = root / "outputs" / Path(f).name
        if Path(f).is_file() and not t.exists() and not t.is_symlink(): os.symlink(Path(f).resolve(), t)
    p = root / "scripts/100_e15_summary.py"; x = p.read_text(); x = re.sub(r'WP = \{.*?\n.*?\}', "WP = {}", x, count=1, flags=re.S).replace('"philly": 13', f'"philly": {blk}'); assert "WP = {}" in x; p.write_text(x)
    for d in ("e15", "e15c", "e15c2"): shutil.rmtree(root / "outputs" / d, ignore_errors=True); (root / "outputs" / d).mkdir()
    return root


def rec10(y, p): return y[np.argsort(-p, kind="stable")[:max(1, int(np.ceil(len(y) * .1)))]].sum() / y.sum()


T, Fx = mirror("tuned", 7), mirror("fixed", 7); choice, sens = [], []
for name in S.BLOCK:
    fs = sorted(glob.glob(f"outputs/e33/{name}__*.parquet"))
    if not fs: continue
    D = [(f, pd.read_parquet(f)) for f in fs]; D = [(f, g, pd.Timestamp(g.tau.iat[0]), g.data.iat[0]) for f, g in D]; u = S.UNIT.get(name, "D"); picks = []
    for city in sorted({q[3] for q in D}):
        Q = sorted([q for q in D if q[3] == city], key=lambda q: q[2]); y = np.concatenate([q[1].y for q in Q]); mat = np.concatenate([(q[2] + pd.to_timedelta(S.HOR[name] + q[1].e, unit=u)).to_numpy().astype("datetime64[ns]") for q in Q]); src = np.concatenate([np.full(len(q[1]), i) for i, q in enumerate(Q)])
        P = {f"{a}_{i}": np.clip(np.concatenate([q[1][f"{a}_{i}"] for q in Q]).astype(float), 1e-6, 1 - 1e-6) for a in SM for i in range(6)}; LL = {k: -(y * np.log(v) + (1 - y) * np.log1p(-v)) for k, v in P.items()}
        for j, (f, g, tau, _) in enumerate(Q):
            m = mat <= np.datetime64(tau); r = dict(set=name, data=city, tau=str(g.tau.iat[0]), n_past=int(m.sum()), late_past=int(y[m].sum()), f=f); ok = m.sum() >= 200 and y[m].sum() >= 10
            for a in SM:
                r["c_" + a] = int(np.argmin([LL[f"{a}_{i}"][m].mean() for i in range(6)])) if ok else DEF
                au = [[A(y[m & (src == t)], P[f"{a}_{i}"][m & (src == t)]) for t in range(j) if 5 <= y[m & (src == t)].sum() <= (m & (src == t)).sum() - 5] for i in range(6)]
                r["a_" + a] = int(np.argmax([np.mean(v) for v in au])) if ok and len(au[0]) else DEF
            for a in SM:
                for i in range(6): r[f"auc_{a}_{i}"] = A(g.y, g[f"{a}_{i}"]); r[f"lvl_{a}_{i}"] = g[f"{a}_{i}"].mean() / g.y.mean()
            picks.append(r)
    c = pd.DataFrame(picks); choice.append(c); mode = int(pd.concat([c["c_" + a] for a in "WKMD"]).mode().iat[0]); byf = {q[0]: q[1] for q in D}; print(name, len(c), "mode", mode, {a: c["c_" + a].value_counts().to_dict() for a in SM}, flush=True)
    for r in picks:
        g = byf[r["f"]]
        for root, col in ((T, None), (Fx, mode)):
            z = pd.DataFrame({"data": g.data, "tau": g.tau, "y": g.y, "e": g.e, **{a: g[f"{a}_{r['c_' + a] if col is None else col}"].astype(float) for a in "WKMD"}, **{"n_" + a: g["n_" + a] for a in "WKMD"}}); z.to_parquet(root / "outputs/e15" / Path(r["f"]).name, index=False)
            q = {"set": name, "tau": r["tau"], "data": r["data"], "dt": r["tau"]}
            for a in ("cK", "cM"): p = g[f"{a}_{r['c_' + a] if col is None else col}"].to_numpy(); q.update({"auc_" + a: A(g.y, p), "pcoc_" + a: p.mean() / g.y.mean(), "rec10_" + a: rec10(g.y.to_numpy(), p)})
            for dd in ("e15c", "e15c2"): pd.DataFrame([q]).to_csv(root / "outputs" / dd / (Path(r["f"]).stem + ".csv"), index=False)
    rng = np.random.default_rng(S.SEED)
    for lab, get in [("logloss", lambda a: "c_" + a), ("auc", lambda a: "a_" + a)] + [(f"fixed{i}", i) for i in range(6)]:
        v = {a: np.array([r[f"auc_{a}_{r[get(a)] if callable(get) else get}"] for r in picks]) for a in SM}; l = {a: np.mean([r[f"lvl_{a}_{r[get(a)] if callable(get) else get}"] for r in picks]) for a in SM}; o = dict(set=name, rule=lab, n_tau=len(c), **{"auc_" + a: x.mean() for a, x in v.items()}, **{"lvl_" + a: x for a, x in l.items()})
        for a, b in (("W", "K"), ("W", "M"), ("M", "K"), ("cM", "cK"), ("W", "cM"), ("W", "cK")): o[a + b], o[a + b + "_lo"], o[a + b + "_hi"], o[a + b + "_lo90"], o[a + b + "_hi90"], *_ = S.ci(c.assign(x=v[a] - v[b]), "x", S.BLOCK[name], rng)
        sens.append(o)
    pd.DataFrame([dict(set=name, mode=mode)]).to_csv(OUT / f"e33_mode_{name}.csv", index=False)
pd.concat(choice).drop(columns="f").to_csv(OUT / "e33_choice.csv", index=False); r = pd.DataFrame(sens); r.to_csv(OUT / "e33_sens.csv", index=False); pd.set_option("display.width", 250)
r["WK_"] = [f"{a:+.3f} [{b:+.3f},{c:+.3f}]" for a, b, c in zip(r.WK, r.WK_lo, r.WK_hi)]; r["WM_"] = [f"{a:+.3f} [{b:+.3f},{c:+.3f}]" for a, b, c in zip(r.WM, r.WM_lo, r.WM_hi)]; r["WcM_"] = [f"{a:+.3f} [{b:+.3f},{c:+.3f}]" for a, b, c in zip(r.WcM, r.WcM_lo, r.WcM_hi)]
print(r[["set", "rule", "n_tau"] + ["auc_" + a for a in SM] + ["lvl_W", "lvl_K", "lvl_M", "WK_", "WM_", "WcM_"]].round(3).to_string())
