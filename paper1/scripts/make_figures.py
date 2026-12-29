"""Publication figures 1, 3, 4, 5 for Paper 1.

Fig 1  protocol schematic (synthetic shape, no data)
Fig 3  mean clicks used by error type, 3 configurations x 3 datasets
Fig 4  share of cases ending below their starting IoU
Fig 5  RITM damage outside T: main run vs matched-click reference, by clicks used

Inputs: analysis cases.csv (from analyze_study.py) and the RITM replay CSVs.
Outputs: PDF (vector) + PNG (300 dpi) for each figure.

  python make_figures.py --cases analysis_final/cases.csv \
      --replay GrabCut=ritm_v2_replay/results.csv Berkeley=ritm_Berkeley_replay/results.csv \
               DAVIS=ritm_DAVIS_replay/results.csv --out figures
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import ndimage as ndi

ERR = ["FN", "B_IN", "FP", "B_OUT"]
ERR_LABEL = {"FN": "FN\n(hole)", "B_IN": "B_IN\n(boundary\ncut in)", "FP": "FP\n(blob)",
             "B_OUT": "B_OUT\n(boundary\nspill)"}
DS = ["GrabCut", "Berkeley", "DAVIS"]
CFG = ["RITM", "FocalClick-native", "FocalClick-local"]
CFG_LABEL = {"RITM": "RITM", "FocalClick-native": "FocalClick (as released)",
             "FocalClick-local": "FocalClick (local-only)"}
# validated categorical palette (CVD-safe); markers/hatches give a second cue for greyscale print
COL = {"RITM": "#2a78d6", "FocalClick-native": "#eb6834", "FocalClick-local": "#1baf7a"}
MRK = {"RITM": "o", "FocalClick-native": "s", "FocalClick-local": "^"}
HATCH = {"RITM": "", "FocalClick-native": "///", "FocalClick-local": ".."}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9,
    "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "pdf.fonttype": 42, "savefig.dpi": 300,
})
W2 = 7.0   # two-column width, inches


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("saved", name)


def cluster_boot(df, value, rng, n=1000):
    """95% CI of the mean, resampling clusters (images / photographs / sequences)."""
    g = df.groupby("cluster")[value].agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    idx = rng.integers(0, len(g), size=(n, len(g)))
    means = s[idx].sum(1) / c[idx].sum(1)
    return np.percentile(means, [2.5, 97.5])


# --------------------------------------------------------------------- Fig 1
def blob(H, W):
    yy, xx = np.mgrid[:H, :W]
    r = np.hypot((yy - H * .52) / (H * .34), (xx - W * .5) / (W * .40))
    ang = np.arctan2(yy - H * .52, xx - W * .5)
    return r < 1 + .10 * np.sin(3 * ang) + .05 * np.cos(5 * ang)


def fig1(out):
    H, W = 200, 240
    G = blob(H, W)
    yy, xx = np.mgrid[:H, :W]
    T = G & (np.hypot(yy - 95, xx - 160) < 26)            # FN hole = target region
    M0 = G & ~T
    # model output after one click: T mostly fixed, small damage elsewhere in N
    P = G.copy()
    P &= ~(np.hypot(yy - 95, xx - 160) < 26) | (np.hypot(yy - 95, xx - 160) < 23)
    P[(np.hypot(yy - 150, xx - 70) < 11)] = False          # damage: hole far from click
    edge = G ^ ndi.binary_erosion(G, iterations=2)
    P[(xx < 70) & (yy < 90) & ndi.binary_dilation(edge, iterations=4) & ~G] = True  # spill
    click = (95, 160)

    def show(ax, base, title, overlays, sub):
        img = np.ones((H, W, 3)) * .97
        img[base] = (.80, .80, .78)
        for m, c in overlays:
            img[m] = c
        ax.imshow(img, interpolation="nearest")
        ax.contour(G, levels=[.5], colors=INK, linewidths=.8)
        ax.set_title(title, fontsize=8.5, loc="left", pad=3)
        ax.text(0, 1.0, "", transform=ax.transAxes)
        ax.set_xlabel(sub, fontsize=7, color=MUTED, labelpad=3)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)

    miss, extra = (.84, .37, .0), (.0, .45, .70)        # Okabe-Ito vermilion / blue
    fixed, dmg = (.0, .62, .45), (.80, .47, .65)
    fig, axs = plt.subplots(1, 4, figsize=(W2, 2.15))
    show(axs[0], G, "(a) Ground truth G", [], "object outline shown in all panels")
    show(axs[1], M0, "(b) Start mask M$_0$ = G + one error",
         [(T, miss)], "T = injected error (here FN, 5–10% of object)\nN = everything else, correct by construction")
    show(axs[2], M0, "(c) Corrective clicks in T only",
         [(T, miss)], "click 1 at the deepest point of T;\nlater clicks on largest remaining error in T")
    axs[2].plot(click[1], click[0], "o", ms=7, mfc="#ffd400", mec=INK, mew=.8)
    fixedT = T & P
    damage = (M0 == G) & ~T & (P != G)
    show(axs[3], P, "(d) Scored after each click",
         [(fixedT, fixed), (T & ~P, miss), (damage, dmg)],
         "TF$_k$: share of T fixed\nD$_k$: pixels of N correct in M$_0$, now wrong")
    axs[3].plot(click[1], click[0], "o", ms=7, mfc="#ffd400", mec=INK, mew=.8)
    handles = [Patch(fc=miss, label="error in T"), Patch(fc=fixed, label="T fixed"),
               Patch(fc=dmg, label="damage in N"),
               Line2D([], [], marker="o", ls="", mfc="#ffd400", mec=INK, label="click (positive)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(.5, -.13))
    fig.subplots_adjust(wspace=.06)
    save(fig, out, "fig1_protocol")


# --------------------------------------------------------------------- Fig 3
def fig3(df, out, rng):
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.6), sharey=True)
    off = {"RITM": -.18, "FocalClick-native": 0, "FocalClick-local": .18}
    for ax, d in zip(axs, DS):
        for c in CFG:
            sub = df[(df.dataset == d) & (df.config == c)]
            xs, ms, lo, hi = [], [], [], []
            for i, e in enumerate(ERR):
                s = sub[sub.condition == e]
                if s.empty:
                    continue
                ci = cluster_boot(s, "clicks", rng)
                xs.append(i + off[c]); ms.append(s.clicks.mean()); lo.append(ci[0]); hi.append(ci[1])
            ms, lo, hi = map(np.array, (ms, lo, hi))
            ax.errorbar(xs, ms, yerr=[ms - lo, hi - ms], fmt=MRK[c], ms=5, color=COL[c],
                        mec="white", mew=.6, elinewidth=1.2, capsize=0, label=CFG_LABEL[c])
        ax.set_xticks(range(4), [ERR_LABEL[e] for e in ERR])
        ax.set_title(d, loc="left")
        ax.set_xlim(-.5, 3.5)
        ax.set_ylim(.8, 4.2)
    axs[0].set_ylabel("Mean clicks used (cap 5)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.06))
    fig.tight_layout(rect=(0, 0, 1, .95))
    save(fig, out, "fig3_clicks_by_error")


# --------------------------------------------------------------------- Fig 4
def fig4(df, out, rng):
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.5), sharey=True)
    w = .26
    for ax, mag in zip(axs, ["5%", "10%"]):
        for j, c in enumerate(CFG):
            for i, d in enumerate(DS):
                s = df[(df.dataset == d) & (df.config == c) & (df.mag == mag)]
                v = 100 * s.worse.mean()
                ci = 100 * cluster_boot(s, "worse", rng)
                x = i + (j - 1) * w
                ax.bar(x, v, w * .9, color=COL[c], hatch=HATCH[c], edgecolor="white",
                       linewidth=0, label=CFG_LABEL[c] if i == 0 else None)
                ax.errorbar(x, v, yerr=[[v - ci[0]], [ci[1] - v]], color=INK, lw=.8, capsize=0)
                ax.text(x, ci[1] + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=6.5, color=INK)
        ax.set_xticks(range(3), DS)
        ax.set_title(f"{mag} starting error", loc="left")
        ax.set_ylim(0, 60)
        ax.tick_params(axis="x", length=0)
    axs[0].set_ylabel("Cases ending below starting IoU (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.06))
    fig.tight_layout(rect=(0, 0, 1, .95))
    save(fig, out, "fig4_worse_than_start")


# --------------------------------------------------------------------- Fig 5
def fig5(replays, out):
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.4), sharex=True)
    for ax, d in zip(axs, DS):
        L = replays[d]
        g = L.groupby("click").agg(n=("click", "size"),
                                   main=("main_N_damage_rel", "mean"),
                                   ref=("ceil_N_damage_rel", "mean"),
                                   main_se=("main_N_damage_rel", "sem"))
        x = g.index.to_numpy()
        ax.plot(x, 100 * g.ref, "--", color=MUTED, lw=1.5, label="Reference: same clicks from G")
        ax.plot(x, 100 * g.main, "-", marker="o", ms=4.5, color=COL["RITM"], lw=2,
                mec="white", mew=.6, label="Main run: clicks from M$_0$")
        ax.fill_between(x, 100 * (g.main - 1.96 * g.main_se), 100 * (g.main + 1.96 * g.main_se),
                        color=COL["RITM"], alpha=.12, lw=0)
        ax.set_title(d, loc="left")
        ax.set_xticks(x, [f"{k}\nn={n}" for k, n in zip(x, g.n)])
        ax.set_ylim(0, None)
    axs[0].set_ylabel("Damage outside T (% of object)")
    axs[1].set_xlabel("Clicks used by the case")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(.5, 1.07))
    fig.tight_layout(rect=(0, 0, 1, .95))
    save(fig, out, "fig5_ritm_damage_reference")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--replay", nargs=3, required=True, metavar="DATASET=CSV")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    rng = np.random.default_rng(2026)
    df = pd.read_csv(a.cases, dtype={"image_id": str})
    replays = {}
    for item in a.replay:
        k, p = item.split("=", 1)
        replays[k] = pd.read_csv(p, dtype={"image_id": str})
    fig1(out)
    fig3(df, out, rng)
    fig4(df, out, rng)
    fig5(replays, out)


if __name__ == "__main__":
    main()
