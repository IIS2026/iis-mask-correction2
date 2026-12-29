#!/usr/bin/env python3
"""
analyze_study.py - Statistical analysis of the IIS local-correction vs global-preservation study.

Reads the results.csv files of the main and replay runs (run_ritm.py) and the images.csv of each
M0 folder (make_m0.py), listed in a manifest, and produces:
  cases.csv            one row per case x configuration (final-click outcomes + covariates)
  descriptives.csv     means by dataset x configuration x error type x magnitude
  image_level.csv      the same outcomes averaged per image first (each image counts once)
  models.csv           GEE estimates (effect, 95% CI, p, Holm-adjusted p) for the planned tests
  paired.csv           paired win rates between configurations with cluster-bootstrap 95% CI
  mixedlm.csv          sensitivity check: linear mixed model with a random intercept per cluster
  davis_sequences.csv  (if --davis-images) inferred DAVIS video sequences, for checking by eye
  fig_*.png            summary figures
  report.md            plain-language summary of all of the above

Outcomes (final click, up to 5 clicks):
  worse      final IoU below the starting mask's IoU (binary)
  d_iou      final IoU minus starting IoU
  dmg_pct    damage outside T: pixels correct in M0 and wrong at the end, % of object area
  clicks     clicks used, capped at 5 (NoC-style); corrected = T at least 95% fixed within 5
  excess_pct damage minus per-click ceiling (global-redraw configurations only)

Clustering: cases from the same image are not independent, and DAVIS frames come from video
sequences. All tests use GEE with an exchangeable working correlation and robust (sandwich)
standard errors, clustered by image (GrabCut, Berkeley) and by video sequence (DAVIS, inferred
from frame similarity when --davis-images is given; otherwise by image, with a warning).

Usage:
  python analyze_study.py --manifest manifest.csv --out analysis_out ^
      --davis-images D:\\IIS\\ritm-interactive-segmentation\\datasets\\DAVIS\\img

Manifest columns: dataset,config,main_csv,replay_csv,images_csv
  config is one of: RITM, FocalClick-native, FocalClick-local
Needs: pandas, numpy, scipy, statsmodels, matplotlib, pillow.
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
KEY = ["image_id", "condition", "target_mag"]
ERR_ORDER = ["FN", "B_IN", "FP", "B_OUT"]
CFG_ORDER = ["RITM", "FocalClick-native", "FocalClick-local"]
DS_ORDER = ["GrabCut", "Berkeley", "DAVIS"]
GLOBAL_REDRAW = {"RITM", "FocalClick-native"}


# ------------------------------------------------------------------ data

def read(p):
    return pd.read_csv(p, dtype={"image_id": str})


def case_table(row):
    m = read(row.main_csv)
    rp = read(row.replay_csv) if isinstance(row.replay_csv, str) and row.replay_csv else None
    last = m.sort_values("click").groupby(KEY).tail(1)
    out = last[KEY + ["m0_iou", "iou", "T_fixed_frac", "N_damage_rel", "click"]].copy()
    out = out.rename(columns={"iou": "final_iou", "click": "clicks"})
    out["corrected"] = (out.T_fixed_frac >= 0.95).astype(int)
    out["d_iou"] = out.final_iou - out.m0_iou
    out["worse"] = (out.final_iou < out.m0_iou).astype(int)
    out["dmg_pct"] = 100 * out.N_damage_rel
    first = m[m.click == 1][KEY + ["iou", "T_fixed_frac"]].rename(columns={"iou": "iou_k1", "T_fixed_frac": "tfix_k1"})
    out = out.merge(first, on=KEY, how="left")
    if rp is not None and row.config in GLOBAL_REDRAW:
        rl = rp.sort_values("click").groupby(KEY).tail(1)[KEY + ["excess_pct"]]
        out = out.merge(rl, on=KEY, how="left")
    else:
        out["excess_pct"] = np.nan
    out["dataset"], out["config"] = row.dataset, row.config
    return out


def covariates(images_csv):
    im = read(images_csv)
    im = im[im.status == "eligible"][["image_id", "boundary_complexity", "fg_bg_contrast_dE", "obj_ratio", "n_components"]]
    return im


def davis_sequences(img_dir, ids, thr):
    """Consecutive frames of one video look alike; a drop in thumbnail correlation starts a new
    sequence. Written to davis_sequences.csv so the split can be checked by eye."""
    from PIL import Image
    ids = sorted(ids)
    folder = Path(img_dir)
    thumbs = []
    for i in ids:
        f = next((p for p in folder.glob(f"{i}.*")), None)
        a = np.asarray(Image.open(f).convert("L").resize((64, 36)), dtype=float).ravel()
        thumbs.append((a - a.mean()) / (a.std() + 1e-6))
    seq, s, corr = [0], 0, [np.nan]
    for j in range(1, len(ids)):
        c = float(np.mean(thumbs[j] * thumbs[j - 1]))
        corr.append(c)
        if c < thr:
            s += 1
        seq.append(s)
    return pd.DataFrame({"image_id": ids, "sequence": seq, "corr_with_previous": np.round(corr, 3)})


# ------------------------------------------------------------------ models

def gee(formula, data, family, groups):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    fam = {"binomial": sm.families.Binomial(), "gaussian": sm.families.Gaussian(),
           "poisson": sm.families.Poisson()}[family]
    res = smf.gee(formula, groups, data, family=fam, cov_struct=sm.cov_struct.Exchangeable()).fit()
    if not np.all(np.isfinite(res.params)) or not np.all(np.isfinite(res.bse)):
        # exchangeable working correlation can fail with few, large clusters; the robust
        # (sandwich) standard errors stay valid under an independence working correlation
        res = smf.gee(formula, groups, data, family=fam, cov_struct=sm.cov_struct.Independence()).fit()
        res.working_corr = "independence"
    else:
        res.working_corr = "exchangeable"
    return res


def tidy(res, family, test, dataset, outcome, keep):
    rows = []
    ci = res.conf_int()
    for name in res.params.index:
        if not any(k in name for k in keep):
            continue
        b, lo, hi = res.params[name], ci.loc[name, 0], ci.loc[name, 1]
        scale = np.exp if family in ("binomial", "poisson") else (lambda v: v)
        rows.append(dict(test=test, dataset=dataset, outcome=outcome, term=name,
                         effect=round(float(scale(b)), 4), ci_low=round(float(scale(lo)), 4),
                         ci_high=round(float(scale(hi)), 4), p=float(res.pvalues[name]),
                         scale={"binomial": "odds ratio", "poisson": "rate ratio"}.get(family, "difference"),
                         n_cases=int(res.nobs), n_clusters=int(len(np.unique(res.model.groups))),
                         working_corr=getattr(res, "working_corr", "exchangeable")))
    return rows


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def cluster_boot_winrate(a, b, groups, n_boot, rng):
    """Share of cases where a > b, with a cluster bootstrap CI (resampling clusters)."""
    df = pd.DataFrame({"w": (a > b).astype(float), "g": groups})
    per = df.groupby("g").w.agg(["sum", "count"])
    est = per["sum"].sum() / per["count"].sum()
    idx = np.arange(len(per))
    boots = []
    for _ in range(n_boot):
        s = rng.choice(idx, len(idx), replace=True)
        boots.append(per["sum"].values[s].sum() / per["count"].values[s].sum())
    return est, np.percentile(boots, 2.5), np.percentile(boots, 97.5)


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="analysis_out")
    ap.add_argument("--davis-images", help="DAVIS image folder, to infer video sequences")
    ap.add_argument("--davis-sequences", help="CSV image_id,sequence (overrides inference)")
    ap.add_argument("--seq-threshold", type=float, default=0.6)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    notes = []

    man = pd.read_csv(args.manifest).fillna("")
    cases, covs = [], {}
    for r in man.itertuples():
        cases.append(case_table(r))
        if r.dataset not in covs and r.images_csv:
            covs[r.dataset] = covariates(r.images_csv)
    df = pd.concat(cases, ignore_index=True)
    cov = pd.concat([c.assign(dataset=d) for d, c in covs.items()], ignore_index=True)
    df = df.merge(cov, on=["dataset", "image_id"], how="left")

    # keep only cases present in every configuration of a dataset (paired design)
    n_cfg = df.groupby("dataset").config.nunique()
    cnt = df.groupby(["dataset"] + KEY).config.transform("nunique")
    before = len(df)
    df = df[cnt == df.dataset.map(n_cfg)]
    if len(df) < before:
        notes.append(f"{before - len(df)} case-rows dropped because they were missing in some configuration.")

    # clusters
    # several objects can come from one photograph (Berkeley: 189011, 189011a, 189011b);
    # they share a cluster: strip a single trailing letter that follows a digit
    df["base_image"] = df.image_id.str.replace(r"(?<=\d)[a-z]$", "", regex=True)
    df["cluster_unit"] = "image"
    df["cluster"] = df.dataset.astype(str) + ":" + df.base_image
    if "DAVIS" in set(df.dataset):
        seq = None
        if args.davis_sequences:
            seq = read(args.davis_sequences)
        elif args.davis_images:
            seq = davis_sequences(args.davis_images, df[df.dataset == "DAVIS"].image_id.unique(), args.seq_threshold)
            seq.to_csv(out / "davis_sequences.csv", index=False)
            notes.append(f"DAVIS: {seq.sequence.nunique()} video sequences inferred from frame similarity "
                         f"(threshold {args.seq_threshold}); check davis_sequences.csv.")
        if seq is not None:
            mp = dict(zip(seq.image_id.astype(str), seq.sequence))
            d = df.dataset == "DAVIS"
            df.loc[d, "cluster"] = "DAVIS:seq" + df.loc[d, "image_id"].map(mp).astype(str)
            df.loc[d, "cluster_unit"] = "sequence"
        else:
            notes.append("WARNING: DAVIS clustered by image, not by video sequence. Re-run with "
                         "--davis-images so frames of one video form one cluster.")

    # covariates, standardised
    df["log_complexity"] = np.log(df.boundary_complexity)
    df["log_obj_ratio"] = np.log(df.obj_ratio)
    for c in ["log_complexity", "fg_bg_contrast_dE", "log_obj_ratio"]:
        df["z_" + c] = (df[c] - df[c].mean()) / df[c].std()
    df["mag"] = (df.target_mag.astype(float) * 100).round().astype(int).astype(str) + "%"
    df["condition"] = pd.Categorical(df.condition, ERR_ORDER)
    df["config"] = pd.Categorical(df.config, [c for c in CFG_ORDER if c in set(df.config)])
    df["dataset"] = pd.Categorical(df.dataset, [d for d in DS_ORDER if d in set(df.dataset)])
    df = df.sort_values(["dataset", "config"] + KEY).reset_index(drop=True)
    df.to_csv(out / "cases.csv", index=False)

    # descriptives
    agg = dict(cases=("final_iou", "size"), m0_iou=("m0_iou", "mean"), final_iou=("final_iou", "mean"),
               d_iou=("d_iou", "mean"), worse=("worse", "mean"), dmg_pct=("dmg_pct", "mean"),
               clicks=("clicks", "mean"), corrected=("corrected", "mean"), excess_pct=("excess_pct", "mean"))
    desc = df.groupby(["dataset", "config", "condition", "mag"], observed=True).agg(**agg).round(4).reset_index()
    desc.to_csv(out / "descriptives.csv", index=False)
    img = (df.groupby(["dataset", "config", "image_id"], observed=True)[["d_iou", "worse", "dmg_pct", "clicks"]].mean()
           .groupby(["dataset", "config"], observed=True).agg(["mean", "median"]).round(4))
    img.columns = ["_".join(c) for c in img.columns]
    img = img.reset_index()
    img.to_csv(out / "image_level.csv", index=False)

    COV = "z_log_complexity + z_fg_bg_contrast_dE + z_log_obj_ratio"
    rows = []
    # Test family A: configuration effects on preservation, per dataset (vs RITM, and local vs native)
    for ds in df.dataset.cat.categories:
        d = df[df.dataset == ds].copy()
        if d.config.nunique() < 2:
            continue
        d["config"] = d.config.cat.remove_unused_categories()
        for ref in [c for c in ["RITM", "FocalClick-native"] if c in set(d.config)]:
            cfg = f"C(config, Treatment('{ref}'))"
            f_rhs = f"{cfg} + C(condition) + C(mag) + {COV}"
            for y, fam in [("worse", "binomial"), ("d_iou", "gaussian"), ("dmg_pct", "gaussian")]:
                try:
                    res = gee(f"{y} ~ {f_rhs}", d, fam, d.cluster)
                    keep = [f"T.{c}]" for c in d.config.cat.categories if c != ref
                            and not (ref == "FocalClick-native" and c == "RITM")]
                    rows += [dict(r, reference=ref) for r in tidy(res, fam, "A: configuration vs reference", ds, y, keep)]
                except Exception as e:
                    notes.append(f"A {ds} {y} ref {ref}: model failed ({e})")
    # Test family B: error type effects on correction effort, per dataset and configuration
    for ds in df.dataset.cat.categories:
        for cf in df.config.cat.categories:
            d = df[(df.dataset == ds) & (df.config == cf)]
            if d.empty:
                continue
            # 'corrected' is reported descriptively only: FN is corrected in ~100% of cases, which
            # makes a logistic model separate (infinite odds ratios), so it is not modelled.
            # clicks are capped at 5; B2 is a sensitivity check that scores uncorrected cases as 6
            d = d.assign(clicks_pen=np.where(d.corrected == 1, d.clicks, 6))
            for y, fam, test in [("clicks", "poisson", "B: error type vs FN"),
                                 ("clicks_pen", "poisson", "B2: error type vs FN, uncorrected = 6")]:
                try:
                    res = gee(f"{y} ~ C(condition, Treatment('FN')) + C(mag) + {COV}", d, fam, d.cluster)
                    rows += [dict(r, reference="FN", config=cf) for r in
                             tidy(res, fam, test, ds, y, ["condition"])]
                except Exception as e:
                    notes.append(f"{test} {ds} {cf} {y}: model failed ({e})")
    models = pd.DataFrame(rows)
    if not models.empty:
        models["p_holm"] = np.nan
        for t in models.test.unique():
            s = models.test == t
            models.loc[s, "p_holm"] = holm(models.loc[s, "p"].values)
        models["p"] = models.p.map(lambda v: float(f"{v:.3g}"))
        models["p_holm"] = models.p_holm.map(lambda v: float(f"{v:.3g}"))
        models["term"] = (models.term.str.replace(r"C\(config, Treatment\('[^']+'\)\)\[T\.", "", regex=True)
                          .str.replace(r"C\(condition, Treatment\('FN'\)\)\[T\.", "", regex=True).str.rstrip("]"))
    models.to_csv(out / "models.csv", index=False)

    # paired win rates
    prs = []
    for ds in df.dataset.cat.categories:
        w = df[df.dataset == ds].pivot_table(index=KEY + ["cluster"], columns="config", values="final_iou", observed=True)
        cols = [c for c in CFG_ORDER if c in w.columns]
        for i, a in enumerate(cols):
            for b in cols[i + 1:]:
                for x, y in [(b, a)]:
                    est, lo, hi = cluster_boot_winrate(w[x].values, w[y].values,
                                                       w.index.get_level_values("cluster"), args.n_boot, rng)
                    prs.append(dict(dataset=ds, comparison=f"{x} beats {y}", win_rate=round(est, 3),
                                    ci_low=round(lo, 3), ci_high=round(hi, 3), cases=len(w)))
    paired = pd.DataFrame(prs)
    paired.to_csv(out / "paired.csv", index=False)

    # sensitivity: linear mixed model on d_iou, random intercept per cluster
    mrows = []
    try:
        import statsmodels.formula.api as smf
        for ds in df.dataset.cat.categories:
            d = df[df.dataset == ds].copy()
            d["config"] = d.config.cat.remove_unused_categories()
            if d.config.nunique() < 2:
                continue
            res = smf.mixedlm(f"d_iou ~ C(config, Treatment('RITM')) + C(condition) + C(mag) + {COV}",
                              d, groups=d.cluster).fit(reml=True)
            ci = res.conf_int()
            for name in res.params.index:
                if "config" in name:
                    mrows.append(dict(dataset=ds, term=name.split("[T.")[1].rstrip("]"), vs="RITM",
                                      effect=round(res.params[name], 4), ci_low=round(ci.loc[name, 0], 4),
                                      ci_high=round(ci.loc[name, 1], 4), p=float(f"{res.pvalues[name]:.3g}")))
    except Exception as e:
        notes.append(f"MixedLM sensitivity failed ({e})")
    pd.DataFrame(mrows).to_csv(out / "mixedlm.csv", index=False)

    figures(df, out)
    report(df, desc, img, models, paired, pd.DataFrame(mrows), notes, out)
    print(f"Done. Outputs in {out}/ (start with report.md)")
    for n in notes:
        print("NOTE:", n)


# ------------------------------------------------------------------ figures and report

def figures(df, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    shades = {"RITM": "#b9b9b4", "FocalClick-native": "#7d7d78", "FocalClick-local": "#2f6fd6"}
    cfgs = list(df.config.cat.categories)
    dss = list(df.dataset.cat.categories)
    # worse than start, 5% errors
    s = df[df.mag == "5%"].groupby(["dataset", "config"], observed=True).worse.mean().unstack()
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.8 / len(cfgs)
    for j, c in enumerate(cfgs):
        xs = np.arange(len(dss)) + (j - (len(cfgs) - 1) / 2) * w
        vals = [100 * s.loc[d, c] if c in s.columns else np.nan for d in dss]
        ax.bar(xs, vals, w * 0.92, color=shades.get(c, "grey"), label=c)
        for x, v in zip(xs, vals):
            ax.text(x, v + 1.5, f"{v:.0f}%", ha="center", fontsize=8)
    ax.set_xticks(range(len(dss)), dss)
    ax.set_ylabel("5%-error cases ending below starting IoU (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "fig_worse_than_start.png", dpi=200)
    plt.close(fig)
    # clicks by error type
    fig, axes = plt.subplots(1, len(dss), figsize=(4 * len(dss), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, d in zip(axes, dss):
        t = df[df.dataset == d].groupby(["condition", "config"], observed=True).clicks.mean().unstack()
        for c in cfgs:
            if c in t.columns:
                ax.plot(range(len(ERR_ORDER)), t[c].reindex(ERR_ORDER).values, marker="o",
                        color=shades.get(c, "grey"), label=c, lw=2)
        ax.set_xticks(range(len(ERR_ORDER)), ERR_ORDER)
        ax.set_title(d)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mean clicks used (max 5)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_clicks_by_error.png", dpi=200)
    plt.close(fig)


def md(t, index=True):
    """Markdown table without extra dependencies."""
    t = t.reset_index() if index else t
    cols = [str(c) for c in t.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for row in t.itertuples(index=False):
        lines.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in row) + " |")
    return "\n".join(lines)


def report(df, desc, img, models, paired, mixed, notes, out):
    L = ["# Analysis report", ""]
    L.append(f"Cases: {df.groupby(['dataset','config'], observed=True).size().to_dict()}")
    L.append(f"Clusters: {df.groupby('dataset', observed=True).cluster.nunique().to_dict()} "
             f"(unit: {df.groupby('dataset', observed=True).cluster_unit.first().to_dict()})")
    L += ["", "## Preservation by configuration (final click, all cases)", ""]
    t = df.groupby(["dataset", "config"], observed=True).agg(
        worse_5pct=("worse", lambda s: s[df.loc[s.index, "mag"] == "5%"].mean()),
        worse_10pct=("worse", lambda s: s[df.loc[s.index, "mag"] == "10%"].mean()),
        d_iou=("d_iou", "mean"), dmg_pct=("dmg_pct", "mean"), clicks=("clicks", "mean"),
        corrected=("corrected", "mean")).round(3)
    L += [md(t), ""]
    if not models.empty:
        L += ["## Planned tests (GEE, robust SE, Holm-adjusted within each family)", ""]
        cols = ["test", "dataset", "outcome", "reference", "term", "effect", "ci_low", "ci_high", "scale", "p", "p_holm", "n_clusters", "working_corr"]
        A = models[models.test.str.startswith("A")]
        L += ["### A. Configuration vs reference (worse: odds ratio; d_iou and dmg_pct: difference)", "",
              md(A[cols], index=False), ""]
        B = models[models.test.str.startswith("B")]
        cols_b = ["test"] + ["dataset", "config", "outcome", "term", "effect", "ci_low", "ci_high", "scale", "p_holm"]
        L += ["### B. Error type vs FN (clicks used, rate ratio; clicks are capped at 5, see 'corrected' in descriptives)", "",
              md(B[cols_b], index=False), ""]
    if not paired.empty:
        L += ["## Paired comparisons of final IoU (share of cases, cluster-bootstrap 95% CI)", "",
              md(paired, index=False), ""]
    if not mixed.empty:
        L += ["## Sensitivity: linear mixed model, d_iou, random intercept per cluster", "",
              md(mixed, index=False), ""]
    L += ["## Image-level means (each image counts once)", "", md(img, index=False), ""]
    if notes:
        L += ["## Notes", ""] + [f"- {n}" for n in notes]
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
