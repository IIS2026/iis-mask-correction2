#!/usr/bin/env python3
"""
make_m0.py - Controlled synthetic-error starting masks (M0) for the study
"IIS Local Correction vs Global Preservation" (Version 1, GrabCut first).

For each eligible image it creates, from the ground truth:
    FN     : remove a compact superpixel region from the object
    FP     : add a compact superpixel region in the background, touching the object
    B_IN   : shift one boundary section inward  (band snapped to fine superpixels)
    B_OUT  : shift one boundary section outward (band snapped to fine superpixels)
at each magnitude (default 5% and 10% of the scored object area).

Only the ground truth is used here. Models later receive only image, M0 and clicks.

GrabCut layout (as used by RITM):
    data_GT/      images (.jpg / .bmp)
    boundary_GT/  masks  (.bmp)  0 = background, 255 = object, 128 = unknown band
The 128 band is treated as IGNORE: excluded from magnitudes, T, N and all metrics.

Usage:
    python make_m0.py --images data_GT --masks boundary_GT --out m0_out
    python make_m0.py --images data_GT --masks boundary_GT --out m0_out --only banana1
    python make_m0.py --images data_GT --masks boundary_GT --out m0_out --limit 10

Outputs (in --out):
    params.json                 frozen generator settings + version
    images.csv                  one row per image: input checks, eligibility, covariates
    cases.csv                   one row per (image, condition, magnitude): result, magnitude,
                                seed, first-click position/sign, rejection reason if any
    <image_id>/base.png         GT-based binary mask used as the M0 base (0/255)
    <image_id>/ignore.png       ignore pixels (255 = ignore)
    <image_id>/M0_<cond>_<mag>.png   starting mask (0/255)
    <image_id>/T_<cond>_<mag>.png    target region T = edited pixels (0/255)
    qa/<image_id>.png           contact sheet for visual inspection
N is not saved: N = everything that is not T and not ignore.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage.color import rgb2lab
from skimage.measure import find_contours, perimeter
from skimage.segmentation import slic

GENERATOR_VERSION = "m0gen-0.2"
CONDITIONS = ["FN", "FP", "B_IN", "B_OUT"]
CLICK_SIGN = {"FN": "positive", "B_IN": "positive", "FP": "negative", "B_OUT": "negative"}

DEFAULTS = dict(
    magnitudes=[0.05, 0.10],      # edit area as fraction of scored object area
    tolerance=0.01,               # absolute tolerance on that fraction (0.05 -> 0.04-0.06)
    min_obj_ratio=0.01,           # eligibility: object area / image area
    max_obj_ratio=0.80,
    sp_per_object=150,            # coarse superpixels (FN/FP): approx. count covering the object
    boundary_sp_factor=4,         # fine superpixels (boundary) = factor x coarse density
    sp_compactness=10.0,
    boundary_arc_fracs=[0.15, 0.10, 0.07, 0.05],  # arc length tried in this order (shorter arcs give deeper bands)
    boundary_max_depth_frac=0.6,  # band depth limit = this x arc length (px)
    sp_snap_overlap=0.5,          # superpixel kept if >= this fraction lies in the band
    max_attempts=60,              # random seeds tried per case before giving up
    min_click_depth=5.0,          # px; a radius-5 click disc must fit inside T (v0.1 used 3)
    min_island_px=20,             # stray fragments smaller than this are dropped
    ignore_value=128,
    base_seed=2026,
)


# ----------------------------------------------------------------------------- I/O

def load_pair(img_path, mask_path, p):
    img = np.array(Image.open(img_path).convert("RGB"))
    raw = np.array(Image.open(mask_path).convert("L"))
    check = {"img_h": img.shape[0], "img_w": img.shape[1],
             "mask_h": raw.shape[0], "mask_w": raw.shape[1]}
    vals = np.unique(raw)
    check["mask_values"] = " ".join(str(v) for v in vals[:10]) + (" ..." if len(vals) > 10 else "")
    if img.shape[:2] != raw.shape:
        return img, None, None, check, "size_mismatch"
    if p.get("binarize"):
        # any non-zero value = object, no ignore band (same rule as RITM's DAVIS loader)
        fg, ignore = raw > 0, np.zeros_like(raw, bool)
    elif set(vals.tolist()) <= {0, 1}:
        fg, ignore = raw == 1, np.zeros_like(raw, bool)
    elif set(vals.tolist()) <= {0, p["ignore_value"], 255}:
        fg, ignore = raw == 255, raw == p["ignore_value"]
    else:
        # other values (e.g. a few Berkeley masks with 105 or 197/243): follow RITM's own loader,
        # 128 = ignore, > 128 = object, everything else = background
        fg, ignore = raw > 128, raw == p["ignore_value"]
        check["mask_note"] = "ritm_rule_gt128"
    return img, fg, ignore, check, ""


def save_mask(path, m):
    Image.fromarray((m.astype(np.uint8) * 255)).save(path)


def case_seed(base, image_id, cond, mag):
    key = f"{base}|{image_id}|{cond}|{mag}".encode()
    return int(hashlib.sha256(key).hexdigest()[:8], 16)


# ------------------------------------------------------------------- base mask

def make_base(fg, ignore):
    """Binary GT used as the M0 base. Ignore pixels are split at the midline of the
    unknown band (nearer to object -> object), so the base mask has no gap."""
    if not ignore.any():
        return fg.copy()
    d_fg = ndi.distance_transform_edt(~fg)
    d_bg = ndi.distance_transform_edt(fg | ignore)
    return fg | (ignore & (d_fg <= d_bg))


def n_components(m):
    return ndi.label(m, structure=np.ones((3, 3)))[1]


# ------------------------------------------------------------------- superpixels

class SP:
    """Superpixel map with pixel counts and shared-border lengths."""

    def __init__(self, img, n_segments, compactness):
        self.labels = slic(img, n_segments=int(n_segments), compactness=compactness,
                           start_label=0, channel_axis=-1)
        self.n = int(self.labels.max()) + 1
        L = self.labels
        a = np.concatenate([L[:, :-1].ravel(), L[:-1, :].ravel()])
        b = np.concatenate([L[:, 1:].ravel(), L[1:, :].ravel()])
        keep = a != b
        a, b = a[keep], b[keep]
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        pairs, counts = np.unique(lo.astype(np.int64) * self.n + hi, return_counts=True)
        self.nbrs = [dict() for _ in range(self.n)]
        for code, c in zip(pairs, counts):
            i, j = divmod(int(code), self.n)
            self.nbrs[i][j] = int(c)
            self.nbrs[j][i] = int(c)

    def counts_in(self, mask):
        return np.bincount(self.labels[mask], minlength=self.n)


def grow_region(sp, seed, allowed_cnt, scored_cnt, target, tol, rng):
    """Grow a compact connected set of superpixels from `seed` until the scored
    area is within target +- tol. Each step adds the frontier superpixel sharing
    the longest border with the region (random tie-break). Returns a set or None."""
    region, area = {seed}, scored_cnt[seed]
    while True:
        border = {}
        for s in region:
            for nb, blen in sp.nbrs[s].items():
                if nb not in region and allowed_cnt[nb] > 0:
                    border[nb] = border.get(nb, 0) + blen
        cands = sorted(border, key=lambda k: (-border[k], rng.random()))[:5]  # compact growth
        # add the most compact candidate that brings the area closer to target
        best = None
        for c in cands:
            if abs(area + scored_cnt[c] - target) < abs(area - target) and \
                    (area >= target - tol or area + scored_cnt[c] <= target + tol):
                best = c
                break
        if best is None:
            break
        region.add(best)
        area += scored_cnt[best]
    return region if abs(area - target) <= tol else None


# ------------------------------------------------------------------- error makers

def make_blob_error(cond, base, ignore, sp, A, mag, p, rng):
    allowed = base if cond == "FN" else ~base
    allowed_cnt = sp.counts_in(allowed)
    scored_cnt = sp.counts_in(allowed & ~ignore)
    size = np.bincount(sp.labels.ravel(), minlength=sp.n)
    target, tol = mag * A, p["tolerance"] * A
    if cond == "FN":
        seeds = np.where(allowed_cnt >= 0.5 * size)[0]
    else:  # FP: seed must touch the object
        ring = ndi.binary_dilation(base, iterations=2) & ~base
        ring_cnt = sp.counts_in(ring)
        seeds = np.where((ring_cnt > 0) & (allowed_cnt >= 0.5 * size))[0]
    if len(seeds) == 0:
        return None, "no_seed_superpixel"
    reason = "no_region_within_tolerance"
    for _ in range(p["max_attempts"]):
        region = grow_region(sp, int(rng.choice(seeds)), allowed_cnt, scored_cnt, target, tol, rng)
        if region is None:
            continue
        E = np.isin(sp.labels, list(region)) & allowed
        E, r = clean_and_check(E, cond, base, ignore, A, mag, p)
        if E is not None:
            return E, ""
        reason = r
    return None, reason


def make_boundary_error(cond, base, ignore, sp_fine, A, mag, p, rng):
    H, W = base.shape
    allowed = base if cond == "B_IN" else ~base
    target, tol = mag * A, p["tolerance"] * A
    contours = find_contours(base.astype(float), 0.5)
    if not contours:
        return None, "no_contour", {}
    c = max(contours, key=len)
    # drop contour points lying on the image edge (no real boundary there)
    on_edge = (c[:, 0] < 1) | (c[:, 0] > H - 2) | (c[:, 1] < 1) | (c[:, 1] > W - 2)
    seg_len = np.r_[0, np.hypot(*np.diff(c, axis=0).T)]
    total = seg_len[~on_edge].sum()
    # runs of consecutive non-edge points
    runs, start = [], None
    for i, e in enumerate(on_edge):
        if not e and start is None:
            start = i
        if (e or i == len(c) - 1) and start is not None:
            runs.append((start, i if e else i + 1))
            start = None
    size = np.bincount(sp_fine.labels.ravel(), minlength=sp_fine.n)
    allowed_cnt = sp_fine.counts_in(allowed)
    reason = "no_band_within_tolerance"
    for frac in p["boundary_arc_fracs"]:
        L = frac * total
        dmax = max(3, int(p["boundary_max_depth_frac"] * L))
        starts = [(a, b) for a, b in runs if seg_len[a + 1:b].sum() >= L]
        if not starts:
            reason = "contour_run_too_short"
            continue
        for _ in range(p["max_attempts"] // len(p["boundary_arc_fracs"])):
            a, b = starts[rng.integers(len(starts))]
            cum = np.cumsum(seg_len[a:b]) - seg_len[a]
            room = np.where(cum[-1] - cum >= L)[0]
            if len(room) == 0:
                continue
            s0 = room[rng.integers(len(room))]
            arc = c[a + s0: a + s0 + np.searchsorted(cum[s0:] - cum[s0], L) + 1]
            S = np.zeros_like(base)
            rr = np.clip(np.round(arc[:, 0]).astype(int), 0, H - 1)
            cc = np.clip(np.round(arc[:, 1]).astype(int), 0, W - 1)
            S[rr, cc] = True
            dS = ndi.distance_transform_edt(~S)
            best = None  # (distance to target, cleaned E, d) among VALID bands only
            for d in range(2, dmax + 1):
                band = (dS <= d) & allowed
                in_band = sp_fine.counts_in(band)
                keep = np.where((allowed_cnt > 0) & (in_band >= p["sp_snap_overlap"] * allowed_cnt))[0]
                # thin continuous core along the arc + superpixels for an image-following inner edge
                E = ((dS <= d / 2) | np.isin(sp_fine.labels, keep)) & allowed
                # keep only the part attached to the chosen arc
                lab, _ = ndi.label(E, structure=np.ones((3, 3)))
                touch = np.unique(lab[ndi.binary_dilation(S, iterations=2) & E])
                E = np.isin(lab, touch[touch > 0])
                area = (E & ~ignore).sum()
                if abs(area - target) <= tol and (best is None or abs(area - target) < best[0]):
                    E2, r = clean_and_check(E, cond, base, ignore, A, mag, p)
                    if E2 is not None:
                        best = (abs(area - target), E2, d)
                    else:
                        reason = r
                if area > target + tol:
                    break
            if best is not None:
                return best[1], "", {"arc_frac": frac, "band_depth_px": best[2],
                                     "arc_len_px": round(float(L), 1)}
    return None, reason, {}


def clean_and_check(E, cond, base, ignore, A, mag, p):
    """Validity rules shared by all error types."""
    lab, n = ndi.label(E, structure=np.ones((3, 3)))
    if n > 1:
        sizes = np.bincount(lab.ravel())[1:]
        if np.sort(sizes)[-2] >= p["min_island_px"]:
            return None, "edit_not_single_region"
        E = lab == (np.argmax(sizes) + 1)
    area = (E & ~ignore).sum()
    if abs(area - mag * A) > p["tolerance"] * A:
        return None, "magnitude_out_of_tolerance"
    M0 = (base & ~E) if cond in ("FN", "B_IN") else (base | E)
    if n_components(M0) > n_components(base):
        return None, "edit_splits_object"
    depth = ndi.distance_transform_edt(np.pad(E, 1))[1:-1, 1:-1].max()
    if depth < p["min_click_depth"]:
        return None, "edit_too_thin_for_click"
    return E, ""


def first_click(E):
    dt = ndi.distance_transform_edt(np.pad(E, 1))[1:-1, 1:-1]
    y, x = np.unravel_index(np.argmax(dt), dt.shape)
    return int(y), int(x), float(dt[y, x])


# ------------------------------------------------------------------- covariates

def covariates(img, base, ignore):
    H, W = base.shape
    A = int((base & ~ignore).sum())
    lab = rgb2lab(img)
    ring = ndi.binary_dilation(base, iterations=15) & ~base & ~ignore
    fg_mean = lab[base & ~ignore].mean(0)
    bg_mean = lab[ring].mean(0) if ring.any() else fg_mean
    per = perimeter(base)
    return {
        "obj_area_px": A,
        "obj_ratio": round(A / (H * W), 4),
        "n_components": n_components(base),
        "touches_border": bool(base[0].any() or base[-1].any() or base[:, 0].any() or base[:, -1].any()),
        "boundary_complexity": round(float(per ** 2 / (4 * np.pi * max(base.sum(), 1))), 3),
        "fg_bg_contrast_dE": round(float(np.linalg.norm(fg_mean - bg_mean)), 2),
        "ignore_px": int(ignore.sum()),
    }


# ------------------------------------------------------------------- QA sheet

def qa_sheet(img, base, results, mags, out_path, panel_w=300):
    H, W = base.shape
    scale = panel_w / W
    ph = int(H * scale)
    pad, title_h = 6, 30
    cols, rows = len(CONDITIONS), len(mags)
    sheet = Image.new("RGB", (cols * (panel_w + pad) + pad, rows * (ph + title_h + pad) + pad), "white")
    edge = base ^ ndi.binary_erosion(base, border_value=1)
    for r, mag in enumerate(mags):
        for ci, cond in enumerate(CONDITIONS):
            res = results.get((cond, mag))
            x0 = pad + ci * (panel_w + pad)
            y0 = pad + r * (ph + title_h + pad)
            canvas = (img * 0.6).astype(np.uint8)
            draw_txt = f"{cond} {int(mag*100)}%"
            if res and res["E"] is not None:
                E = res["E"]
                color = np.array([230, 40, 40]) if cond in ("FN", "B_IN") else np.array([40, 120, 255])
                canvas[E] = (0.35 * canvas[E] + 0.65 * color).astype(np.uint8)
                canvas[ndi.binary_dilation(edge, iterations=max(1, int(1 / scale)))] = [60, 220, 60]
                draw_txt += f"  actual {res['actual']*100:.1f}%"
            else:
                canvas[:] = (canvas * 0.4).astype(np.uint8)
                draw_txt += f"  FAILED: {res['reason'] if res else '?'}"
            pil = Image.fromarray(canvas).resize((panel_w, ph), Image.BILINEAR)
            d = ImageDraw.Draw(pil)
            if res and res["E"] is not None:
                cy, cx = res["click"][0] * scale, res["click"][1] * scale
                fill = (255, 255, 0) if CLICK_SIGN[cond] == "positive" else (255, 0, 255)
                d.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=fill, outline=(0, 0, 0))
            sheet.paste(pil, (x0, y0 + title_h))
            ImageDraw.Draw(sheet).text((x0, y0 + 8), draw_txt, fill=(0, 0, 0))
    sheet.save(out_path)


# ------------------------------------------------------------------- main

def process_image(image_id, img_path, mask_path, out, p, writer_img, writer_case):
    img, fg, ignore, check, err = load_pair(img_path, mask_path, p)
    row = {"image_id": image_id, **check, "status": "", "reason": ""}
    if err:
        row.update(status="skipped", reason=err)
        writer_img.writerow(row)
        return 0, 0
    base = make_base(fg, ignore)
    cov = covariates(img, base, ignore)
    row.update(cov)
    if not (p["min_obj_ratio"] <= cov["obj_ratio"] <= p["max_obj_ratio"]):
        row.update(status="ineligible", reason="object_size_out_of_range")
        writer_img.writerow(row)
        return 0, 0
    row["status"] = "eligible"
    writer_img.writerow(row)

    A = cov["obj_area_px"]
    n_coarse = p["sp_per_object"] * base.size / max(base.sum(), 1)
    sp = SP(img, min(n_coarse, 6000), p["sp_compactness"])
    sp_fine = SP(img, min(n_coarse * p["boundary_sp_factor"], 20000), p["sp_compactness"])

    d = out / image_id
    d.mkdir(parents=True, exist_ok=True)
    save_mask(d / "base.png", base)
    save_mask(d / "ignore.png", ignore)

    results, ok, total = {}, 0, 0
    for mag in p["magnitudes"]:
        for cond in CONDITIONS:
            total += 1
            seed = case_seed(p["base_seed"], image_id, cond, mag)
            rng = np.random.default_rng(seed)
            extra = {}
            if cond in ("FN", "FP"):
                E, reason = make_blob_error(cond, base, ignore, sp, A, mag, p, rng)
            else:
                E, reason, extra = make_boundary_error(cond, base, ignore, sp_fine, A, mag, p, rng)
            case = {"image_id": image_id, "condition": cond, "target_mag": mag, "seed": seed}
            if E is None:
                results[(cond, mag)] = {"E": None, "reason": reason}
                case.update(status="failed", reason=reason)
                writer_case.writerow(case)
                continue
            M0 = (base & ~E) if cond in ("FN", "B_IN") else (base | E)
            tag = f"{cond}_{int(round(mag * 100)):02d}"
            save_mask(d / f"M0_{tag}.png", M0)
            save_mask(d / f"T_{tag}.png", E)
            actual = (E & ~ignore).sum() / A
            cy, cx, depth = first_click(E)
            touches_obj_edge = bool((E & (ndi.binary_dilation(base, iterations=1) ^ ndi.binary_erosion(base, iterations=1))).any())
            gt_iou = (base & M0 & ~ignore).sum() / max(((base | M0) & ~ignore).sum(), 1)
            case.update(status="ok", reason="", actual_mag=round(float(actual), 4),
                        T_px=int(E.sum()), T_scored_px=int((E & ~ignore).sum()),
                        m0_iou=round(float(gt_iou), 4),
                        click1_y=cy, click1_x=cx, click1_sign=CLICK_SIGN[cond],
                        click1_depth_px=round(depth, 1), touches_object_edge=touches_obj_edge,
                        m0_file=f"{image_id}/M0_{tag}.png", t_file=f"{image_id}/T_{tag}.png", **extra)
            writer_case.writerow(case)
            results[(cond, mag)] = {"E": E, "actual": actual, "click": (cy, cx)}
            ok += 1
    (out / "qa").mkdir(exist_ok=True)
    qa_sheet(img, base, results, p["magnitudes"], out / "qa" / f"{image_id}.png")
    return ok, total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="folder of images (GrabCut: data_GT)")
    ap.add_argument("--masks", required=True, help="folder of GT masks (GrabCut: boundary_GT)")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--only", nargs="*", help="process only these image ids (file stems)")
    ap.add_argument("--limit", type=int, help="process at most N images (sorted order)")
    ap.add_argument("--params", help="JSON file overriding default parameters")
    ap.add_argument("--binarize", action="store_true",
                    help="treat any non-zero mask value as object (for masks that are not 0/255 or 0/128/255)")
    args = ap.parse_args()

    p = dict(DEFAULTS)
    if args.params:
        p.update(json.loads(Path(args.params).read_text()))
    p["binarize"] = bool(args.binarize)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "params.json").write_text(json.dumps({"generator_version": GENERATOR_VERSION, **p}, indent=2))

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    masks = {f.stem: f for f in Path(args.masks).iterdir() if f.suffix.lower() in exts}
    images = sorted(f for f in Path(args.images).iterdir() if f.suffix.lower() in exts)
    if args.only:
        images = [f for f in images if f.stem in set(args.only)]
    if args.limit:
        images = images[: args.limit]

    img_fields = ["image_id", "status", "reason", "img_h", "img_w", "mask_h", "mask_w", "mask_values", "mask_note",
                  "obj_area_px", "obj_ratio", "n_components", "touches_border",
                  "boundary_complexity", "fg_bg_contrast_dE", "ignore_px"]
    case_fields = ["image_id", "condition", "target_mag", "status", "reason", "actual_mag", "m0_iou",
                   "T_px", "T_scored_px", "click1_y", "click1_x", "click1_sign", "click1_depth_px",
                   "touches_object_edge", "arc_frac", "arc_len_px", "band_depth_px", "seed",
                   "m0_file", "t_file"]
    with open(out / "images.csv", "w", newline="") as fi, open(out / "cases.csv", "w", newline="") as fc:
        wi = csv.DictWriter(fi, img_fields, extrasaction="ignore")
        wc = csv.DictWriter(fc, case_fields, extrasaction="ignore")
        wi.writeheader()
        wc.writeheader()
        n_ok = n_tot = 0
        for f in images:
            if f.stem not in masks:
                wi.writerow({"image_id": f.stem, "status": "skipped", "reason": "no_mask_found"})
                continue
            ok, tot = process_image(f.stem, f, masks[f.stem], out, p, wi, wc)
            n_ok += ok
            n_tot += tot
            print(f"{f.stem}: {ok}/{tot} cases generated")
    print(f"\nDone: {n_ok}/{n_tot} cases. See {out/'cases.csv'} and {out/'qa'}/")


if __name__ == "__main__":
    main()
