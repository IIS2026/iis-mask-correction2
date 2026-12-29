#!/usr/bin/env python3
"""
analyze_damage.py - Split damage outside T into two kinds, for the main run and the ceiling.

  boundary damage : wrong pixels within --band px of the ground-truth outline
                    (the whole outline drifting outwards or inwards, e.g. person8)
  region damage   : wrong pixels further than --band px from the outline
                    (filled gaps, extra blobs, holes, e.g. the car's rear wing)

Damage = pixels in N (outside T, not ignore) that were correct in M0 and are wrong now.
Excess = main-run damage minus ceiling damage for the same case, per kind.
No model is run: it only reads masks already saved by make_m0.py and run_ritm.py.

Needs:
  --m0       output folder of make_m0.py                       (base.png, ignore.png, M0, T)
  --main     output folder of run_ritm.py --mode main           (results.csv + masks/)
  --ceiling  output folder of run_ritm.py --mode respect, run WITHOUT --no-masks

Example (Windows):
  python analyze_damage.py --m0 m0_out --main ritm_main_zoomoff --ceiling ritm_respect_masks --out damage_split.csv

Output CSV: one row per case x click, plus a printed summary by error type.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def load(p):
    return np.array(Image.open(p).convert("L")) > 127


def split_damage(pred, gt, M0, T, ignore, band, min_blob):
    N = ~ignore & ~T
    dmg = (M0 == gt) & N & (pred != gt)
    b = dmg & band
    r = dmg & ~band
    lab, n = ndi.label(r, structure=np.ones((3, 3)))
    sizes = np.bincount(lab.ravel())[1:] if n else np.array([], int)
    big = sizes[sizes >= min_blob]
    return dict(
        dmg_px=int(dmg.sum()),
        band_px=int(b.sum()), band_out_px=int((b & ~gt).sum()), band_in_px=int((b & gt).sum()),
        region_px=int(r.sum()), region_fp_px=int((r & ~gt).sum()), region_fn_px=int((r & gt).sum()),
        region_blobs=int(len(big)), region_largest_px=int(big.max()) if len(big) else 0,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--m0", required=True)
    ap.add_argument("--main", required=True)
    ap.add_argument("--ceiling", required=True)
    ap.add_argument("--band", type=int, default=3, help="px either side of the GT outline counted as boundary")
    ap.add_argument("--min-blob", type=int, default=20, help="smallest region counted as a blob (px)")
    ap.add_argument("--out", default="damage_split.csv")
    args = ap.parse_args()

    m0, mainp, ceilp = Path(args.m0), Path(args.main), Path(args.ceiling)
    with open(mainp / "results.csv", newline="") as f:
        rows = list(csv.DictReader(f))

    out, cache = [], {}
    for r in rows:
        iid, cond = r["image_id"], r["condition"]
        tag = f"{cond}_{int(round(float(r['target_mag']) * 100)):02d}"
        key = (iid, tag)
        if key not in cache:
            gt = load(m0 / iid / "base.png")
            ign = load(m0 / iid / "ignore.png")
            M0 = load(m0 / iid / f"M0_{tag}.png")
            T = load(m0 / iid / f"T_{tag}.png")
            edge = gt ^ ndi.binary_erosion(gt, border_value=1)
            band = ndi.distance_transform_edt(~edge) <= args.band
            A = int((gt & ~ign).sum())
            cp = ceilp / "masks" / iid / f"{tag}_ceiling.png"
            if not cp.exists():
                raise SystemExit(f"Missing ceiling mask {cp}. Re-run the respect mode without --no-masks.")
            ceil = split_damage(load(cp), gt, M0, T, ign, band, args.min_blob)
            cache = {key: (gt, ign, M0, T, band, A, ceil)}   # keep one case in memory
        gt, ign, M0, T, band, A, ceil = cache[key]
        mp = mainp / "masks" / iid / f"{tag}_k{r['click']}.png"
        if not mp.exists():
            print(f"missing {mp}, skipped")
            continue
        d = split_damage(load(mp), gt, M0, T, ign, band, args.min_blob)
        row = dict(image_id=iid, condition=cond, target_mag=r["target_mag"], click=int(r["click"]),
                   iou=float(r["iou"]), T_fixed_frac=float(r["T_fixed_frac"]), obj_area_px=A)
        for k, v in d.items():
            row[k] = v
            row[f"ceil_{k}"] = ceil[k]
        for k in ("dmg", "band", "region"):
            row[f"{k}_pct"] = round(100 * d[f"{k}_px"] / A, 4)
            row[f"excess_{k}_pct"] = round(100 * (d[f"{k}_px"] - ceil[f"{k}_px"]) / A, 4)
        out.append(row)

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print(f"Saved {len(out)} rows to {args.out}  (band = {args.band} px)\n")

    # summary at each case's last click
    last = {}
    for r in out:
        k = (r["image_id"], r["condition"], r["target_mag"])
        if k not in last or r["click"] > last[k]["click"]:
            last[k] = r
    print("At each case's final click (means; excess = main - ceiling, % of object area)")
    print(f"{'cond':<6}{'mag':>5}{'n':>4}{'excess':>9}{'boundary':>10}{'region':>9}"
          f"{'>0.5 bnd':>10}{'>0.5 reg':>10}{'blobs':>7}")
    for cond in ("FN", "B_IN", "FP", "B_OUT"):
        for mag in sorted({r["target_mag"] for r in last.values()}):
            s = [r for r in last.values() if r["condition"] == cond and r["target_mag"] == mag]
            if not s:
                continue
            m = lambda k: np.mean([x[k] for x in s])
            c = lambda k: sum(x[k] > 0.5 for x in s)
            print(f"{cond:<6}{mag:>5}{len(s):>4}{m('excess_dmg_pct'):>9.3f}{m('excess_band_pct'):>10.3f}"
                  f"{m('excess_region_pct'):>9.3f}{c('excess_band_pct'):>10}{c('excess_region_pct'):>10}"
                  f"{m('region_blobs'):>7.2f}")
    top = sorted(last.values(), key=lambda x: -x["excess_dmg_pct"])[:10]
    print("\nLargest excess damage (final click):")
    for r in top:
        kind = "region" if r["excess_region_pct"] > r["excess_band_pct"] else "boundary"
        print(f"  {r['image_id']:<10} {r['condition']:<6}{r['target_mag']:>5}  excess {r['excess_dmg_pct']:.2f}"
              f"  (boundary {r['excess_band_pct']:.2f}, region {r['excess_region_pct']:.2f})  -> mostly {kind}")


if __name__ == "__main__":
    main()
