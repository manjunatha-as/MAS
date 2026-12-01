"""Journal figures (Discover Applied Sciences style): Arial-metric font, 8-10 pt lettering,
no titles inside figures, vector EPS + PDF. Usage: python make_figures.py <results_dir> <out_dir>"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#666666", "axes.linewidth": 0.6, "xtick.color": "#333333", "ytick.color": "#333333",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "grid.color": "#e3e3e3", "grid.linewidth": 0.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})
INK, MUTED, ACCENT = "#191919", "#8c8c8c", "#257de0"
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
W1, W2 = 84 / 25.4, 174 / 25.4          # single / double column width (inches)

NAMES = {"HCSE": "HCSE (proposed)", "LGBM": "LightGBM", "XGB": "XGBoost", "RF": "Random forest",
         "VOTE_PAPER": "Hard voting (earlier work)", "GXGBOOST": "GXGBoost (re-impl.)", "ET": "Extra Trees",
         "BAG_DT": "Bagging DT (earlier work)", "CAT": "CatBoost", "STACK_PAPER": "Stacking (earlier work)",
         "KNN": "k-NN", "DT": "Decision tree", "HGB": "HistGB", "CNN1D": "1D-CNN", "FTT": "FT-Transformer",
         "FLOWERSEC": "FlowerSec (re-impl.)", "MLP": "MLP", "LSTM": "LSTM", "LR": "Logistic regression",
         "ADA": "AdaBoost", "NB": "Naive Bayes"}
CLASSES = ["Normal", "Blackhole", "Grayhole", "Flooding", "TDMA"]


def save(fig, name):
    for ext in ("pdf", "eps"):
        fig.savefig(OUT / f"{name}.{ext}")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)


s = pd.read_csv(R / "E1_summary.csv", index_col=0).sort_values("macro_f1_mean")

# Fig 2: macro-F1 dot plot with s.d. whiskers ------------------------------------------
fig, (axL, axR) = plt.subplots(1, 2, figsize=(W2, 3.9), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.08},
                               sharey=True)
y = np.arange(len(s))
for ax, lo, hi in ((axL, 0.75, 0.99), (axR, 0.955, 0.977)):
    for i, (m, r) in enumerate(s.iterrows()):
        c = ACCENT if m == "HCSE" else MUTED
        if not (lo <= r.macro_f1_mean <= hi): continue
        ax.errorbar(r.macro_f1_mean, i, xerr=r.macro_f1_std, fmt="o", ms=4.2 if m == "HCSE" else 3.4,
                    color=c, ecolor=c, elinewidth=0.9, capsize=1.8, zorder=3)
    ax.set_xlim(lo, hi); ax.grid(axis="x"); ax.set_axisbelow(True)
axL.set_yticks(y, [NAMES[m] for m in s.index])
for t, m in zip(axL.get_yticklabels(), s.index):
    if m == "HCSE": t.set_color(ACCENT); t.set_fontweight("bold")
axL.set_xlabel("Macro-F1, all models"); axR.set_xlabel("Macro-F1, top models (zoomed)")
axL.text(0.0, 1.02, "a", transform=axL.transAxes, fontweight="bold", fontsize=10)
axR.text(0.0, 1.02, "b", transform=axR.transAxes, fontweight="bold", fontsize=10)
axR.tick_params(axis="y", length=0)
save(fig, "Fig2")

# Fig 3: per-class recall heatmap -----------------------------------------------------
rc = s.iloc[::-1][[f"recall_{c}_mean" for c in CLASSES]].values
fig, ax = plt.subplots(figsize=(W2 * 0.78, 4.6))
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list("blues", ["#f2f7fd", "#9cc3f0", "#257de0", "#0b3e7a"])
im = ax.imshow(rc, cmap=cmap, vmin=0.5, vmax=1.0, aspect="auto")
ax.set_xticks(range(5), CLASSES); ax.set_yticks(range(len(s)), [NAMES[m] for m in s.index[::-1]])
ax.tick_params(length=0); [sp.set_visible(False) for sp in ax.spines.values()]
for i in range(rc.shape[0]):
    for j in range(rc.shape[1]):
        v = rc[i, j]; ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7,
                              color="white" if v > 0.82 else INK)
for t, m in zip(ax.get_yticklabels(), s.index[::-1]):
    if m == "HCSE": t.set_color(ACCENT); t.set_fontweight("bold")
ax.xaxis.tick_top()
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.set_label("Recall"); cb.outline.set_linewidth(0.4)
cb.ax.tick_params(labelsize=7, width=0.5)
save(fig, "Fig3")

# Fig 4: average Friedman ranks with Nemenyi CD ---------------------------------------
rk = pd.read_csv(R / "E9_average_ranks.csv", index_col=0).iloc[:, 0].sort_values(ascending=False)
fr = pd.read_csv(R / "E9_friedman.csv", index_col=0).iloc[:, 0]
cd = float(fr["nemenyi_CD"]); best = rk.min()
fig, ax = plt.subplots(figsize=(W2 * 0.72, 4.2))
ax.axvspan(best, best + cd, color="#eef4fc", zorder=0)
ax.axvline(best + cd, color=ACCENT, lw=0.8, ls="--", zorder=1)
for i, (m, v) in enumerate(rk.items()):
    ax.plot([0, v], [i, i], color="#d6d6d6", lw=0.8, zorder=1)
    ax.plot(v, i, "o", ms=4.2, color=ACCENT if m == "HCSE" else MUTED, zorder=3)
ax.set_yticks(range(len(rk)), [NAMES[m] for m in rk.index]); ax.tick_params(axis="y", length=0)
for t, m in zip(ax.get_yticklabels(), rk.index):
    if m == "HCSE": t.set_color(ACCENT); t.set_fontweight("bold")
ax.set_xlim(0, len(rk) + 0.5); ax.set_xlabel("Average rank over five folds (lower is better)")
ax.text(best + cd + 0.2, len(rk) - 0.6, f"best rank + CD = {best + cd:.1f}", color=ACCENT, fontsize=7.5, va="top")
save(fig, "Fig4")

# Fig 5: forwarding rate vs macro-F1 (E4) ----------------------------------------------
e4 = R / "E4_summary.csv"
if e4.exists():
    a = pd.read_csv(e4, index_col=0)
    cfg = json.loads((R / "E2_best_params.json").read_text()).get("HCSE", {})
    pts = {}
    for k, r in a.iterrows():
        if k.startswith("target recall "): pts[float(k.split()[-1])] = r
    pts[float(cfg.get("target_recall", 0.995))] = a.loc["HCSE (full)"]
    rs = sorted(pts)
    fx = [100 * pts[r].forward_rate_mean for r in rs]; fy = [pts[r].macro_f1_mean for r in rs]
    fe = [pts[r].macro_f1_std for r in rs]
    stack = a.loc["w/o Tier-1 (stack only)"]
    fig, ax = plt.subplots(figsize=(W1 * 1.15, 2.8))
    ax.plot(fx, fy, color=ACCENT, lw=1.4, zorder=2)
    ax.errorbar(fx, fy, yerr=fe, fmt="o", ms=4.5, color=ACCENT, ecolor=ACCENT, elinewidth=0.8, capsize=2, zorder=3)
    offs = {0.98: (6, -3), 0.99: (6, -14), 0.995: (6, 5), 0.999: (6, 5)}
    for x_, y_, r in zip(fx, fy, rs):
        ax.annotate(f"r = {r}", (x_, y_), textcoords="offset points", xytext=offs.get(r, (6, 5)), fontsize=7.5,
                    color=INK)
    ax.errorbar([100], [stack.macro_f1_mean], yerr=[stack.macro_f1_std], fmt="s", ms=4.5, color=MUTED,
                ecolor=MUTED, elinewidth=0.8, capsize=2)
    ax.annotate("no Tier 1\n(stack only)", (100, stack.macro_f1_mean), textcoords="offset points",
                xytext=(-6, -22), ha="right", fontsize=7.5, color=INK)
    ax.set_xlabel("Records forwarded to the base station (%)"); ax.set_ylabel("Macro-F1")
    ax.set_xlim(0, 108); ax.grid(True); ax.set_axisbelow(True)
    save(fig, "Fig5")

# Fig 6: robustness ---------------------------------------------------------------------
rb = pd.read_csv(R / "E7_robustness.csv")
order = ["HCSE", "LGBM", "RF", "DT", "STACK_PAPER", "MLP"]
marks = ["o", "s", "^", "D", "v", "P"]
fig, axes = plt.subplots(1, 2, figsize=(W2, 2.7), sharey=True)
for ax, (pert, lab, scale) in zip(axes, [("gaussian_noise", "Noise level (training s.d.)", 1),
                                          ("missing_values", "Missing test values (%)", 100)]):
    d = rb[rb.perturbation == pert].groupby(["model", "level"]).macro_f1.mean()
    for c, m, mk in zip(CAT, order, marks):
        v = d[m]; lv = v.index.astype(float) * scale
        ax.plot(lv, v.values, marker=mk, ms=3.8, lw=1.3, color=c, label=NAMES[m])
    ax.set_xlabel(lab); ax.grid(True); ax.set_axisbelow(True)
axes[0].set_ylabel("Macro-F1"); axes[0].set_ylim(0.5, 1.0)
for ax, t in zip(axes, "ab"): ax.text(-0.02, 1.03, t, transform=ax.transAxes, fontweight="bold", fontsize=10)
axes[1].legend(frameon=False, loc="lower left", ncol=1, handlelength=1.8)
save(fig, "Fig6")

print("figures written to", OUT)
