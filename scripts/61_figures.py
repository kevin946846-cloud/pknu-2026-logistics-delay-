"""논문 Figure 1~4 를 results/followup/ 의 결과 CSV 만으로 다시 그린다(원자료 불필요).

  Figure 1  rq1_phase_censoring.png   반합성 위상도 (rq1_phase_censoring_effect_10seeds.csv)
  Figure 2  fig_boston311_auc.png     Boston 311 판단 시점별 AUC (boston311_rq1.csv)
  Figure 3  fig_cost_saving.png       확률 임계 정책 비용 절감 (cost_sim_dth_*.csv, cost_sim_lade.csv.gz)
  Figure 4  fig_budget_policy.png     예산 정책 비용 절감

사용: python scripts/61_figures.py [출력 폴더, 기본 results/figures]
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = Path(__import__("os").environ.get("RESULTS_DIR", ROOT / "results/followup"))
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight"})

COLS = {"censored": "#1f5fa8", "arrived": "#d9822b", "known": "#2e8b57", "dth_dl": "#7b4fa0", "dth": "#b07cc6",
        "hybrid": "#8c8c8c"}
MK = {"censored": "o", "arrived": "s", "known": "^", "dth_dl": "D", "dth": "d", "hybrid": "v"}
LAB = {"censored": "Censored AFT", "arrived": "Closed-only AFT", "known": "Settled-only classifier",
       "dth_dl": "Deadline-relative hazard (exploratory)", "dth": "Elapsed-time hazard (exploratory)",
       "hybrid": "Hybrid (exploratory)", "oracle": "Oracle"}


def letter(ax, s):
    ax.text(-0.18, 1.02, s, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom")


def figure1():
    r = pd.read_csv(R / "rq1_phase_censoring_effect_10seeds.csv")
    deltas, ss = [1.0, 1.5, 2.0, 3.0], [0.5, 1.0, 1.5]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), layout="constrained")
    titles = {"uniform": "Uniform slowdown", "regional": "Regional slowdown (30% of orders)"}
    for j, met in enumerate(["auc", "brier"]):
        vmax = np.ceil(np.abs(r[r.metric == met]["mean"]).max() * 1000) / 1000
        norm = TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax)
        for i, drift in enumerate(["uniform", "regional"]):
            ax = axes[i, j]
            g = r[(r.drift == drift) & (r.metric == met)]
            M = g.pivot_table(index="delta", columns="s", values="mean").loc[deltas, ss].values
            P = g.pivot_table(index="delta", columns="s", values="p_holm").loc[deltas, ss].values
            im = ax.imshow(M, cmap="RdBu_r" if met == "brier" else "PuOr_r", norm=norm, origin="lower", aspect="auto")
            for a in range(4):
                for b in range(3):
                    v = M[a, b]
                    ax.text(b, a, f"{v:+.3f}" + ("" if P[a, b] < 0.05 else "\nn.s."), ha="center", va="center",
                            fontsize=7, color="white" if abs(v) > 0.6 * vmax else "black")
            ax.set_xticks(range(3), [str(x) for x in ss])
            ax.set_yticks(range(4), [str(x) for x in deltas])
            ax.set_xlabel("Label delay s (× promised days)")
            ax.set_ylabel("Slowdown δ")
            ax.set_title(titles[drift], loc="left")
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 1:
                cb = fig.colorbar(im, ax=axes[:, j], shrink=0.8)
                cb.set_label("ΔAUC (with − without in-transit)" if met == "auc" else "ΔBrier (lower error with in-transit)")
                cb.set_ticks([-vmax, 0, vmax])
    for ax, s in zip(axes.flat, "abcd"):
        letter(ax, s)
    fig.savefig(OUT / "rq1_phase_censoring.png")
    plt.close(fig)


def figure2():
    d = pd.read_csv(R / "boston311_rq1.csv", parse_dates=["tau"])
    A = d.pivot(index="tau", columns="model", values="auc")
    fig, ax = plt.subplots(figsize=(7.2, 3.0), layout="constrained")
    ax.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2020-06-15"), color="#E8E8E8", zorder=0)
    ax.text(pd.Timestamp("2020-03-05"), 0.955, "COVID-19 onset", fontsize=7, color="#6B6B6B", va="top")
    styles = {"censored": ("#1F3A5F", "-", "o", "AFT, in-progress cases censored"),
              "known": ("#8C8C8C", "--", "s", "Classifier, resolved cases only"),
              "arrived": ("#C0504D", ":", "^", "AFT, closed cases only")}
    for k, (c, ls, mk, lab) in styles.items():
        ax.plot(A.index, A[k], color=c, ls=ls, marker=mk, ms=3, lw=1.4 if k == "censored" else 1.0, label=lab)
    ax.set_ylabel("Test-week ROC-AUC")
    ax.set_xlabel("Monthly decision date")
    ax.set_ylim(0.58, 0.96)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_title("Boston 311: censoring in-progress cases raises ranking at every decision date", loc="left")
    fig.legend(loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(OUT / "fig_boston311_auc.png")
    plt.close(fig)


def _boot(x, st, rng, B=1000):
    idx = [np.flatnonzero(st == s) for s in np.unique(st)]
    bs = [x[np.concatenate([rng.choice(i, len(i)) for i in idx])].mean() for _ in range(B)]
    return x.mean(), *np.quantile(bs, [0.025, 0.975])


def curves(f, models):
    d = pd.read_csv(R / f)
    d = d[(d.phi == 0.5) & (d.policy == "threshold")]
    rng, out = np.random.default_rng(0), {}
    for m in models:
        out[m] = np.array([(c, *_boot(g.saving.to_numpy(), g.data.astype(str).to_numpy(), rng))
                           for c, g in d[d.model == m].groupby("c")])
    return out


def budget(f, models, c=0.05):
    d = pd.read_csv(R / f)
    d = d[(d.phi == 0.5) & (d.c == c) & d.policy.str.startswith("budget")]
    rng, out = np.random.default_rng(0), {}
    for m in models:
        out[m] = np.array([_boot(d[(d.model == m) & (d.policy == q)].saving.to_numpy(),
                                 d[(d.model == m) & (d.policy == q)].data.astype(str).to_numpy(), rng)
                           for q in ("budget2pct", "budget5pct", "budget10pct")])
    return out


SETS = [("cost_sim_dth_boston.csv", ["censored", "arrived", "known", "dth_dl"], "Boston 311 (54 dates)"),
        ("cost_sim_lade.csv.gz", ["censored", "arrived", "known", "dth", "hybrid"], "LaDe-P (285 dates)"),
        ("cost_sim_dth_meituan.csv", ["censored", "arrived", "known", "dth_dl"], "Meituan (84 dates)"),
        ("cost_sim_dth_olist_K.csv", ["censored", "arrived", "known", "dth_dl"], "Olist, scenario A (20 dates)")]


def legend(fig, axes):
    h, l = [], []
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    fig.legend(h, l, loc="outside lower center", ncols=3, frameon=False)


def figure3():
    fig, axes = plt.subplots(2, 2, figsize=(7.08, 5.4), layout="constrained")
    axes = axes.ravel()
    for ax, (f, models, title) in zip(axes, SETS):
        data = curves(f, models + ["oracle"])
        for m, v in data.items():
            if m == "oracle":
                ax.plot(v[:, 0], v[:, 1], color="k", ls=":", lw=1, label=LAB[m])
            else:
                ax.fill_between(v[:, 0], v[:, 2], v[:, 3], color=COLS[m], alpha=0.18, lw=0)
                ax.plot(v[:, 0], v[:, 1], color=COLS[m], marker=MK[m], ms=3, lw=1.1, label=LAB[m])
        ax.axhline(0, color="#6B6B6B", lw=0.6)
        ax.set_title(title, loc="left")
        ax.margins(0.04)
        if title.startswith("Olist"):
            ax.set_ylim(min(v[:, 2].min() for m, v in data.items() if m != "oracle") - 0.05, 0.55)
        if title.startswith("LaDe"):
            ax.set_ylim(-0.8, 0.55)
    for ax in axes[2:]:
        ax.set_xlabel("Intervention cost ÷ late cost (c)")
    for ax in axes[::2]:
        ax.set_ylabel("Cost saving vs no intervention")
    for ax, s in zip(axes, "abcd"):
        letter(ax, s)
    legend(fig, axes)
    fig.savefig(OUT / "fig_cost_saving.png")
    plt.close(fig)


def figure4():
    fig, axes = plt.subplots(1, 4, figsize=(7.08, 2.5), layout="constrained")
    for ax, (f, models, title) in zip(axes, SETS):
        data = budget(f, models)
        n, w = len(data), 0.8 / len(data)
        for i, (m, v) in enumerate(data.items()):
            xs = np.arange(3) + (i - (n - 1) / 2) * w
            ax.bar(xs, v[:, 0], width=w, color=COLS[m], label=LAB[m])
            ax.errorbar(xs, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor="k",
                        elinewidth=0.6, capsize=0)
        ax.axhline(0, color="#6B6B6B", lw=0.6)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["top 2%", "top 5%", "top 10%"])
        ax.set_title(title.split(" (")[0].replace(", scenario A", " (A)"), loc="left")
        if title.startswith("LaDe"):
            ax.set_ylim(top=0.05)
    axes[0].set_ylabel("Cost saving vs no intervention")
    for ax, s in zip(axes, "abcd"):
        letter(ax, s)
    legend(fig, axes)
    fig.savefig(OUT / "fig_budget_policy.png")
    plt.close(fig)


if __name__ == "__main__":
    for f in (figure1, figure2, figure3, figure4):
        f()
        print("saved", f.__name__)
    print("->", OUT)
