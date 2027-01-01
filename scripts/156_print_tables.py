"""본문 표의 값을 results/tuned 의 CSV 에서 다시 출력한다(원자료 불필요). 시점별 AUC 의 평균에서 Table P29 의 점추정도 다시 계산해 요약과 비교한다."""
from pathlib import Path
import pandas as pd
M, F, T = "results/tuned/main/", "results/tuned/fixed/", "results/tuned/"
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)


def ci(d, k, m=1, n=3): return [f"{m*a:+.{n}f} [{m*b:+.{n}f}, {m*c:+.{n}f}]" for a, b, c in zip(d[k], d[k + "_lo"], d[k + "_hi"])]


def show(title, d): print("\n== " + title); print(d.to_string(index=False))


s = pd.read_csv(M + "e15_summary.csv"); t = pd.read_csv(M + "e15_by_tau.csv")
show("Table P24 (e21_sim, e35_sim)", pd.concat([pd.read_csv(F + f"{f}_sim_summary.csv").assign(run=f) for f in ("e21", "e35")]).pipe(lambda d: pd.DataFrame({"run": d.run, "cond": d.cond, "W": d.lvl_W.round(2), "M": d.lvl_M.round(2), "K": d.lvl_K.round(2), "Kw": d.lvl_Kw.round(2), "W-M": d.WM.round(3), "W-K": ci(d, "WK")})))
l = pd.read_csv(T + "e36_levels.csv").set_index("set").loc[s.set]
for a in "WMKD": s["pcoc_" + a] = l["lvl_" + a].to_numpy()
show("Table 3", pd.DataFrame({"set": s.set, **{"auc_" + a: s["auc_" + a].round(3) for a in "WMKD"}, **{"lvl_" + a: s["pcoc_" + a].round(2) for a in "WMKD"}, "W-K": ci(s, "WK"), "W-M": ci(s, "WM"), "verdict": s.WM_verdict}))
m = t.groupby("set")[["auc_W", "auc_M", "auc_K"]].mean(); d = (m.auc_W - m.auc_K - s.set_index("set").WK).abs().max(); assert d < 1e-9; print("시점별 AUC 에서 다시 계산한 W-K 와의 최대 차이:", d)
import importlib.util; _s = importlib.util.spec_from_file_location("s100", "scripts/100_e15_summary.py"); S = importlib.util.module_from_spec(_s); _s.loader.exec_module(S); S.BLOCK["philly"] = 7
import numpy as np; rows = []
for n_, g_ in t.groupby("set", sort=False):
    o_ = dict(set=n_)
    for a_, b_ in (("W", "K"), ("W", "M")): o_[f"{a_}-{b_}"] = "%+.3f [%+.3f, %+.3f]" % tuple(S.ci(g_.assign(x=g_["auc_" + a_] - g_["auc_" + b_]), "x", S.BLOCK[n_], np.random.default_rng(1))[:3])
    rows.append(o_)
show("Table 3 의 차이와 95% 구간을 시점별 AUC 에서 다시 계산(난수가 달라 끝자리는 다를 수 있음)", pd.DataFrame(rows))
q = pd.concat([pd.read_csv(T + f) for f in ("e33_sens.csv", "e33_sens_philly.csv")]); show("Table P13", pd.DataFrame({"set": q.set, "rule": q.rule, "W-K": ci(q, "WK"), "W-M": ci(q, "WM")}))
show("Table P29", pd.read_csv(M + "e15_beyond.csv").round(3))
w = pd.read_csv(F + "e18_summary.csv"); show("Table P26", pd.DataFrame({"set": w.set, "L": w.L, "beyond": w.beyond.round(3), "W": w.auc_W.round(3), "W-K": ci(w, "WK"), "W-M": ci(w, "WM")}))
show("Table P25", pd.read_csv(F + "e19_summary.csv").round(3)); show("Table P25, one feature at a time", pd.read_csv(F + "e22_summary.csv").round(3))
z = pd.read_csv(F + "e20_summary.csv"); show("Table P15", pd.DataFrame({"set": z.set, **{k: z[k].round(3) for k in ("W", "Ws", "M", "K", "Kw")}, "Ws-M": ci(z, "WsM"), "Kw-K": ci(z, "KwK")})); show("Table P15, no model", pd.read_csv("results/followup/e31_rates.csv").round(2))
c = pd.read_csv(M + "e16_capacity.csv"); show("Table P32", pd.DataFrame({"set": c.set, "q": c.q, "W": (100 * c.W).round(1), "K": (100 * c.K).round(1), "M": (100 * c.M).round(1), "W-K": ci(c, "WK", 100, 1), "W-M": ci(c, "WM", 100, 1)}))
v = pd.read_csv(T + "e35_clf_capture.csv"); show("Table P32, against classifiers", pd.DataFrame({"set": v.set, "W-cK": ci(v, "WcK", 100, 1), "W-cM": ci(v, "WcM", 100, 1), "per 1,000 interventions": ci(v, "p1000", 1, 1)}))
x = pd.read_csv(T + "e36_sample_model.csv"); show("Table P30", pd.DataFrame({"set": x.set, "cK": x.cK.round(3), "cM": x.cM.round(3), "cM-cK": ci(x, "cMcK"), "W-cK": ci(x, "WcK"), "W-cM": ci(x, "WcM"), "M-cM": ci(x, "McM")}))
show("Table P14", pd.read_csv(F + "e17_summary.csv").round(3))
y = pd.read_csv(T + "e37_cost.csv"); show("Table P33", pd.DataFrame({"set": y.set, "m": y.m, "kappa": y.k.round(2), "cM-cK (sample)": ci(y, "cMcK", 1, 1), "W-cM (model)": ci(y, "WcM", 1, 1), "W-cK (total)": ci(y, "WcK", 1, 1)}))
print("\n기호: W = Full, M = Past, K = Settled, D = Done, cM/cK = 분류기 cPast/cSettled, Kw = 가중한 Settled, Ws = 건수를 맞춘 Full")
for f in ("e38_year", "e38_blocks", "e38_routing_all", "e38_unexplained", "e37_loss_summary", "e37_loss_sim", "e37_loss_diag", "e36_routing", "e36_lade_2x2", "e36_capture_auc", "e35_meta_hk", "e35_lade_days", "e35_lade_bins"): show(f, pd.read_csv(T + f + ".csv").round(4))
for l_, f_ in (("1차 등록", "results/followup/e23_tests.csv"), ("1차, 제외 없음", "results/followup/e23_all_tests.csv"), ("2차 등록", T + "e40_tests.csv"), ("2차, 제외 없음", T + "e40_all_tests.csv")):  # 워싱턴 DC
    show(f"Table 4 과 Table P16, {l_}", pd.read_csv(f_).round(4))
b_ = pd.read_csv(T + "e40_by_tau.csv"); print("시점별 AUC 에서 다시 계산한 등록 차이:", {k: round(float((b_["auc_" + x] - b_["auc_" + y]).mean()), 4) for k, x, y in (("N1", "W", "K"), ("N2", "W", "M"), ("N3", "cM", "cK"))})
show("Table P30 과 Table P17, 분류기 기준선", pd.read_csv(T + "e42_summary.csv", index_col=0)[["auc_cK", "auc_cKw", "auc_cM", "auc_cImp", "cKw-cK", "cM-cKw", "cImp-cK", "cImp-cM", "W-cImp", "lM-lK", "lKw-lK"]].round(3)); show("Table P17 의 임의효과 평균", pd.read_csv(T + "e42_meta.csv").round(3))
show("Table P18 비용", pd.read_csv(T + "e42_cost.csv").round(1)); show("Table P18 t 구간", pd.read_csv(T + "e42_t.csv").round(4))
show("본문 5.2절, 담당 피처를 뺀 DC(E43)", pd.read_csv(T + "e43_tests.csv").round(4))
show("기한 점검(E44), 311 세 자료", pd.read_csv(T + "e44_cities.csv").round(4)); show("기한 점검(E44), DC", pd.read_csv(T + "e44_tests.csv").round(4))
show("Table P31, 단순한 대안(탐색)", pd.read_csv(T + "e49_summary.csv").round(3)); show("Table P31, 차이", pd.read_csv(T + "e49_diff.csv").round(3))
h = pd.read_csv(T + "e50_diff.csv"); show("Table 2, Table 5, Table P34 (보정과 표본의 몫)", h[["set", "pair", "n", "est", "lo", "hi", "t_lo", "t_hi", "q10", "q30", "qr", "nb0.5", "nb0.5_lo", "nb0.5_hi", "nb4", "nb4_lo", "nb4_hi"]].round(4)); show("Table 2, AUC", pd.read_csv(T + "e50_summary.csv").round(3))
if Path(T + "e51_diff.csv").exists(): show("Table P35 (학습 창)", pd.read_csv(T + "e51_diff.csv").round(4)); show("Table P35, 고른 창", pd.read_csv(T + "e51_summary.csv").round(3))
