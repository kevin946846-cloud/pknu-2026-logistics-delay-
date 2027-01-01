"""본문 그림 2~4. 사용: python scripts/187_main_figs.py <출력 폴더>   입력: results/tuned/e50_*.csv, results/tuned/main/e15_summary.csv, results/tuned/e40_tests.csv"""

import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.ticker import MultipleLocator

plt.rcParams.update(
    {
        "font.family": "Liberation Serif",
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "savefig.dpi": 400,
        "pdf.fonttype": 42,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
    }
)
out, R = sys.argv[1], "results/tuned/"
NM = dict(
    boston="Boston 2018–22",
    boston2023="Boston 2023–25",
    philly="Philadelphia",
    dc="Washington, DC",
    meituan="Meituan",
    olist2018="Olist 2018",
    olist2017="Olist 2017",
    lade="LaDe-P",
)
C4 = ["boston", "boston2023", "philly", "dc"]
BL, OR, GR, GY = "#1b4f8a", "#c8501e", "#4d7a30", "#555555"
d = pd.read_csv(R + "e50_diff.csv").set_index(["set", "pair"])


def save(f, n):
    f.savefig(f"{out}/{n}.pdf", bbox_inches="tight", pad_inches=0.02)
    f.savefig(f"{out}/{n}.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(f)
    print(n)


# 그림 2: 숲 그림 (분류기 세 비교)
P = [
    ("cKo - cK", "Recalibration\n" r"(cSettled$^\circ$ − cSettled)", OR, "s"),
    ("cMo - cKo", "Sample, once recalibrated\n" r"(cPast$^\circ$ − cSettled$^\circ$)", BL, "o"),
    ("W - cMo", "Hazard model with open cases\n" r"(Full − cPast$^\circ$)", GR, "D"),
]
f, ax = plt.subplots(1, 3, figsize=(7.1, 2.35), sharey=True)
O = list(NM)
yy = [0, 1, 2, 3, 4.5, 5.5, 6.5, 7.5]
for a, (p, t, c, m) in zip(ax, P):
    a.axvspan(-0.01, 0.01, color="#ececec", lw=0, zorder=0)
    a.axvline(0, color="#444", lw=0.7, zorder=1)
    for y, s in zip(yy, O):
        r = d.loc[(s, p)]
        a.plot([r.lo, r.hi], [y, y], color=c, lw=1.3, solid_capstyle="butt", zorder=2)
        a.plot(r.est, y, m, color=c, ms=4, zorder=3)
    a.set_title(t, loc="left", linespacing=1.15)
    a.set_xlim(-0.045, 0.105)
    a.xaxis.set_major_locator(MultipleLocator(0.05))
    a.set_xlabel("difference in AUC")
    a.tick_params(axis="y", length=0)
ax[0].set_yticks(yy, [NM[s] for s in O])
ax[0].set_ylim(8.1, -0.6)
f.subplots_adjust(wspace=0.07)
save(f, "fig_forest")

# 그림 3: 약속 길이별 실제와 예측
r = pd.read_csv(R + "e50_rel.csv")
f, ax = plt.subplots(1, 4, figsize=(7.1, 1.95), sharey=True)
x = np.arange(5)
for a, s in zip(ax, C4):
    q = r[r.set == s].sort_values("bin")
    a.axvspan(2.5, 4.4, color="#f3ece4", lw=0, zorder=0)
    a.plot(x, 100 * q.y / q.n, "-o", color="k", lw=1.5, ms=3.8, label="observed", zorder=5)
    for k, l, c, m, ls in (
        ("cK", "cSettled", OR, "s", "-"),
        ("cKo", r"cSettled$^\circ$", OR, "s", (0, (3, 1.5))),
        ("cM", "cPast", BL, "^", "-"),
        ("W", "Full", GR, "D", (0, (1, 1.2))),
    ):
        a.plot(x, 100 * q[k] / q.n, color=c, marker=m, ls=ls, lw=1.1, ms=3.2, label=l, mfc="white" if k == "cKo" else c, zorder=4)
    a.set_title(NM[s], loc="left")
    a.set_xticks(x, ["<30", "30", "60", "90", "180+"])
    a.set_xlim(-0.3, 4.4)
    a.set_ylim(-2, 74)
ax[0].set_ylabel("late (%)")
f.supxlabel("promised days (left edge of the bin); shaded: as long as the 90-day window or longer", fontsize=8, y=-0.07)
f.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.97))
f.subplots_adjust(wspace=0.1)
save(f, "fig_promise")

# 그림 4: 용량별 포착률의 이득
f, ax = plt.subplots(1, 4, figsize=(7.1, 1.95), sharey=True)
K = ["q5", "q10", "q20", "q30", "qr"]
x = np.array([0, 1, 2, 3, 4.3])
for a, s in zip(ax, C4):
    a.axhline(0, color="#444", lw=0.7)
    for i, (p, l, c, m) in enumerate(
        (("cKo - cK", r"cSettled$^\circ$", OR, "s"), ("cMo - cK", r"cPast$^\circ$", BL, "o"), ("W - cK", "Full", GR, "D"))
    ):
        q = d.loc[(s, p)]
        xx = x + (i - 1) * 0.2
        a.errorbar(
            xx,
            [100 * q[k] for k in K],
            yerr=[[100 * (q[k] - q[k + "_lo"]) for k in K], [100 * (q[k + "_hi"] - q[k]) for k in K]],
            fmt=m,
            color=c,
            ms=3.4,
            lw=1.1,
            label=l,
        )
    a.set_title(NM[s], loc="left")
    a.set_xticks(x, ["5", "10", "20", "30", "late\nrate"])
    a.set_xlim(-0.5, 4.8)
ax[0].set_ylabel("gain in capture (pp)")
f.supxlabel("share of cases intervened on (%)", fontsize=8, y=-0.1)
f.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.97))
f.subplots_adjust(wspace=0.1)
save(f, "fig_capacity")
