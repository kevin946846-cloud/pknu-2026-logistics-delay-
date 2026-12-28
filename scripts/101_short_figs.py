"""본문 그림. 사용: python scripts/101_short_figs.py {concept|decomp} 출력 폴더"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": .7, "xtick.major.width": .7, "ytick.major.width": .7, "savefig.dpi": 300, "pdf.fonttype": 42})
COL = {"W": "#1b4f8a", "K": "#c8501e", "M": "#5b8c3a", "D": "#777777"}


def concept(out):
    fig, ax = plt.subplots(figsize=(3.4, 2.75))
    # (접수, 소요, 기한): 판단 시점 0, 접수는 음수
    rows = [(-54, 14, 30, "on time"), (-47, 41, 28, "late"), (-41, 60, 27, "late, open"), (-20, 9, 30, "on time"),
            (-16, 11, 27, "on time"), (-14, 40, 28, "in progress"), (-7, 33, 26, "in progress")]
    inc = {"Full": [1] * 7, "Settled": [1, 1, 1, 1, 1, 0, 0], "Past": [1, 1, 1, 0, 0, 0, 0], "Done": [1, 1, 0, 1, 1, 0, 0]}
    for i, (a, T, e, lab) in enumerate(rows):
        y = -i
        end = min(a + T, 0)
        done = a + T <= 0
        ax.plot([a, end], [y, y], color="#333", lw=1.6, solid_capstyle="butt")
        if not done:
            ax.annotate("", (3.5, y), (end - .5, y), arrowprops=dict(arrowstyle="->", lw=1, color="#333"))
        else:
            ax.plot(end, y, "o", ms=4, color="#333")
        ax.plot([a + e] * 2, [y - .28, y + .28], color=COL["K"], lw=1.6)
        ax.text(a - 1.2, y, lab, ha="right", va="center", fontsize=7)
        for j, k in enumerate(["Full", "Settled", "Past", "Done"]):
            ax.text(27 + 10.5 * j, y, "●" if inc[k][i] else "–", ha="center", va="center", fontsize=8, family="DejaVu Sans",
                    color="#222" if inc[k][i] else "#aaa")
    ax.axvline(0, ymax=.9, color="k", lw=.8, ls=(0, (3, 2)))
    ax.text(0, .95, "decision date", ha="center", fontsize=7)
    for j, k in enumerate(["Full", "Settled", "Past", "Done"]):
        ax.text(27 + 10.5 * j, .95, k, ha="center", fontsize=6.8, fontweight="bold")
    ax.axhspan(-6.45, -2.5, xmin=0, xmax=1, color="#f3ece4", zorder=-5, lw=0)
    ax.set_xlim(-73, 64); ax.set_ylim(-6.6, 1.5)
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xticks([-60, -40, -20, 0, 20]); ax.set_xlabel("days from the decision date")
    fig.tight_layout(pad=.3); fig.savefig(f"{out}/fig_concept.pdf"); fig.savefig(f"{out}/fig_concept.png")


def decomp(out):
    import os; R = "results/tuned/main" if os.path.exists("results/tuned/main/e15_summary.csv") else "results/followup"  # 본문 그림은 현재 주 분석의 결과로 그린다
    s = pd.read_csv(f"{R}/e15_summary.csv").set_index("set")
    names = [("boston", "Boston 2018–22"), ("boston2023", "Boston 2023–25"), ("philly", "Philadelphia"), ("meituan", "Meituan"),
             ("olist2018", "Olist 2018"), ("olist2017", "Olist 2017"), ("lade", "LaDe-P")]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.35), sharey=True, sharex=True)
    for ax, (c, t, k) in zip(axs, [("WK", "Full − Settled (settled sample loses)", "K"), ("MK", "Past − Settled (past-deadline alternative)", "M"),
                                   ("WM", "Full − Past (the two alternatives)", "W")]):
        if c == "WM":
            ax.axvspan(-.01, .01, color="#e4e9ef", lw=0, zorder=-3)
        for i, (n, lab) in enumerate(names):
            r = s.loc[n]
            ax.plot([r[c + "_lo"], r[c + "_hi"]], [-i, -i], color=COL[k], lw=1.4)
            ax.plot(r[c], -i, "o", ms=4.2, color=COL[k])
        ax.axvline(0, color="k", lw=.7); ax.set_title(t, fontsize=8, loc="left"); ax.set_xlabel("difference in AUC")
        ax.grid(axis="x", color="#ddd", lw=.5, zorder=-4)
    axs[0].set_yticks([-i for i in range(7)]); axs[0].set_yticklabels([n[1] for n in names])
    fig.tight_layout(pad=.4, w_pad=1.2); fig.savefig(f"{out}/fig_decomp.pdf"); fig.savefig(f"{out}/fig_decomp.png")


def year(out):
    d = pd.read_csv("../results/tuned/e38_year.csv") if not __import__("os").path.exists("results/tuned/e38_year.csv") else pd.read_csv("results/tuned/e38_year.csv")
    fig, ax = plt.subplots(figsize=(3.4, 2.5)); ax.plot([0, .2], [0, .2], color="#999", lw=.8, ls=(0, (4, 3)), zorder=0)
    for n, lab, c, mk in (("boston", "Boston 2018–22", COL["W"], "o"), ("boston2023", "Boston 2023–25", COL["M"], "s"), ("philly", "Philadelphia", COL["K"], "^")):
        g = d[d.set == n]; ax.plot(g.pred, g.WK, mk, color=c, ms=5, label=lab)
        for _, r in g.iterrows():
            if n == "boston2023" or (n, r.year) in (("boston", 2020),): continue
            dx, dy, ha = (-5, 1, "right") if n == "boston" and r.year != 2018 else (5, -3, "left")
            if (n, r.year) == ("boston", 2018): dx, dy, ha = 6, -8, "left"
            if (n, r.year) == ("boston", 2022): dx, dy, ha = 2, 8, "left"
            if (n, r.year) == ("philly", 2024): dx, dy, ha = -5, -3, "right"
            ax.annotate("2018, 2020" if (n, r.year) == ("boston", 2018) else f"{int(r.year)}", (r.pred, r.WK), xytext=(dx, dy), textcoords="offset points", fontsize=7, ha=ha, color="#333")
    ax.set_xlim(0, .205); ax.set_ylim(0, .18); ax.set_xticks([0, .05, .1, .15, .2]); ax.set_xlabel("loss predicted without labels"); ax.set_ylabel("observed loss in AUC, Full − Settled"); ax.legend(frameon=False, fontsize=7, loc="upper left", handletextpad=.2)
    fig.tight_layout(pad=.3); fig.savefig(f"{out}/fig_year.pdf"); fig.savefig(f"{out}/fig_year.png")


if __name__ == "__main__":
    {"concept": concept, "decomp": decomp, "year": year}[sys.argv[1]](sys.argv[2])
