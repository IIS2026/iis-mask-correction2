"""Full-resolution case figures (Figs 2, 6, 7) from saved masks.

Colours: vermilion = object pixels missing from the mask; blue = background
pixels wrongly in the mask; yellow dot = positive click; magenta dot = negative click.
The image is cropped to the object (plus a margin) so errors are visible in print.

Fig 2  (all 8 starting masks of one image)
  python render_cases.py errors --image-dir datasets\\GrabCut\\data_GT --m0 m0_v2 --id banana1 --out figures\\fig2_error_types

Fig 6 / Fig 7  (one row per case: M0, click 1, ..., last click)
  python render_cases.py strips --image-dir DIR --m0 M0DIR --out figures\\fig6 ^
      --case "RITM, GrabCut|ritm_v2_main|person8|FN_10" ^
      --case "RITM, Berkeley|ritm_Berkeley_main|21077|B_OUT_05"
  Each --case is "row label|run folder|image id|tag". --image-dir/--m0 can be given per case
  as extra fields: "label|run|id|tag|image_dir|m0_dir".
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MISS = np.array([213, 94, 0]) / 255     # Okabe-Ito vermilion
EXTRA = np.array([0, 114, 178]) / 255   # Okabe-Ito blue
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 8,
                     "pdf.fonttype": 42})
W = 6.75   # JEI maximum figure width (inches)
LETTERS = "abcdefghijklmnop"


def anonymise(img, boxes=()):
    """Blur the given pixel boxes "X,Y,W,H" (last resort for identifiable faces; JEI needs consent
    to publish identifiable faces, so prefer cases without people)."""
    if not boxes:
        return img
    from PIL import ImageFilter
    pil = Image.fromarray((img * 255).astype(np.uint8))
    for b in boxes:
        x, y, w, h = (int(v) for v in b.split(","))
        region = pil.crop((x, y, x + w, y + h)).filter(ImageFilter.GaussianBlur(max(w, h) / 6))
        pil.paste(region, (x, y))
    return np.asarray(pil) / 255.0


def load_img(folder, image_id):
    for ext in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".JPG", ".BMP", ".PNG"):
        p = Path(folder) / f"{image_id}{ext}"
        if p.exists():
            return np.asarray(Image.open(p).convert("RGB")) / 255.0
    raise FileNotFoundError(f"{image_id} not found in {folder}")


def mask(p):
    return np.asarray(Image.open(p).convert("L")) > 127


def crop_box(G, others, margin=0.12):
    m = G.copy()
    for o in others:
        m |= o
    ys, xs = np.nonzero(m)
    H, W = G.shape
    my, mx = int((ys.max() - ys.min()) * margin) + 10, int((xs.max() - xs.min()) * margin) + 10
    return max(0, ys.min() - my), min(H, ys.max() + my + 1), max(0, xs.min() - mx), min(W, xs.max() + mx + 1)


def overlay(img, G, M, ignore):
    out = img * 0.6
    miss, extra = G & ~M & ~ignore, ~G & M & ~ignore
    out[miss] = 0.25 * out[miss] + 0.75 * MISS
    out[extra] = 0.25 * out[extra] + 0.75 * EXTRA
    return out


def panel(ax, rgb, G, box, clicks=(), title=None):
    y0, y1, x0, x1 = box
    ax.imshow(rgb[y0:y1, x0:x1], interpolation="lanczos")
    ax.contour(G[y0:y1, x0:x1], levels=[.5], colors="white", linewidths=.5, alpha=.8)
    for y, x, pos in clicks:
        ax.plot(x - x0, y - y0, "o", ms=4.5, mfc="#ffd400" if pos else "#e0218a", mec="black", mew=.7)
    if title:
        ax.set_title(title, fontsize=8, loc="left", pad=2)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def save(fig, out):
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".pdf", ".png"):
        fig.savefig(out.with_suffix(ext), dpi=300, bbox_inches="tight", pad_inches=.02, facecolor="white")
    im = Image.open(out.with_suffix(".png")).convert("RGB")      # JEI: no alpha channel
    im.save(out.with_suffix(".png"), dpi=(300, 300))
    im.save(out.with_suffix(".tif"), compression="tiff_lzw", dpi=(300, 300))
    print("saved", out.with_suffix(".png"), f"({im.size[0] / 300:.2f} in wide)")


def cmd_errors(a):
    d = Path(a.m0) / a.id
    img = anonymise(load_img(a.image_dir, a.id), a.blur_box)
    G, ign = mask(d / "base.png"), mask(d / "ignore.png")
    conds, mags = ["FN", "B_IN", "FP", "B_OUT"], ["05", "10"]
    M0s = {(c, m): mask(d / f"M0_{c}_{m}.png") for c in conds for m in mags}
    box = crop_box(G, M0s.values())
    cases = {}
    with open(Path(a.m0) / "cases.csv") as f:
        for r in csv.DictReader(f):
            if r["image_id"] == a.id:
                cases[(r["condition"], f"{int(round(float(r['target_mag']) * 100)):02d}")] = r
    h, w = box[1] - box[0], box[3] - box[2]
    fig, axs = plt.subplots(2, 4, figsize=(W, W / 4 * h / w * 2 + .6))
    for j, c in enumerate(conds):
        for i, m in enumerate(mags):
            r = cases.get((c, m))
            cl = [(int(r["click1_y"]), int(r["click1_x"]), r["click1_sign"] == "positive")] if r else []
            act = f"actual {100 * float(r['actual_mag']):.1f}% of object" if r and r.get("actual_mag") else ""
            panel(axs[i, j], overlay(img, G, M0s[(c, m)], ign), G, box, cl,
                  f"({LETTERS[i * 4 + j]}) {c}, {int(m)}%")
            axs[i, j].set_xlabel(act.replace(" of object", ""), fontsize=8, labelpad=2, color="#6b6a64")
    fig.subplots_adjust(wspace=.03, hspace=.25)
    save(fig, a.out)


def cmd_strips(a):
    rows = []
    for spec in a.case:
        f = spec.split("|")
        label, run, iid, tag = f[:4]
        img_dir = f[4] if len(f) > 4 else a.image_dir
        m0 = Path(f[5] if len(f) > 5 else a.m0)
        run = Path(run)
        cond, mag = tag.rsplit("_", 1)
        res = []
        with open(run / "results.csv") as fh:
            for r in csv.DictReader(fh):
                if r["image_id"] == iid and r["condition"] == cond and \
                        f"{int(round(float(r['target_mag']) * 100)):02d}" == mag:
                    res.append(r)
        if not res:
            raise SystemExit(f"no rows for {iid} {tag} in {run}")
        res.sort(key=lambda r: int(r["click"]))
        img = anonymise(load_img(img_dir, iid), a.blur_box)
        G, ign = mask(m0 / iid / "base.png"), mask(m0 / iid / "ignore.png")
        M0 = mask(m0 / iid / f"M0_{tag}.png")
        preds = [mask(run / "masks" / iid / f"{tag}_k{r['click']}.png") for r in res]
        clicks = [(int(r["click_y"]), int(r["click_x"]), r["click_sign"] == "positive") for r in res]
        show = list(range(len(res))) if a.all_clicks else sorted({0, len(res) - 1})
        panels = [("M$_0$", M0, [], f"IoU {float(res[0]['m0_iou']):.3f}")]
        for k in show:
            r = res[k]
            sub = f"IoU {float(r['iou']):.3f} · damage {100 * float(r['N_damage_rel']):.1f}%"
            panels.append((f"after click {k + 1}", preds[k], clicks[:k + 1], sub))
        last = res[-1]
        tf = float(last.get("T_fixed_frac") or 0)
        note = (f"Stopped after click {len(res)}:\nT corrected (TF = {tf:.2f})" if tf >= 0.95
                else f"Not corrected after {len(res)} click{'s' if len(res) > 1 else ''}\n(TF = {tf:.2f})")
        if a.compare:
            panels = panels[:1] if not rows else []
            r = res[-1]
            panels.append((label, preds[-1], clicks,
                           f"IoU {float(r['iou']):.3f} · damage {100 * float(r['N_damage_rel']):.1f}%"))
        rows.append((label, img, G, ign, panels, crop_box(G, [M0] + preds), note))
    if a.compare:
        _, img, G, ign, _, box, _ = rows[0]
        panels = [p for r in rows for p in r[4]]
        h, w = box[1] - box[0], box[3] - box[2]
        fig, axs = plt.subplots(1, len(panels), figsize=(W, W / len(panels) * h / w + .6))
        for n, (ax, (name, M, cl, sub)) in enumerate(zip(axs, panels)):
            panel(ax, overlay(img, G, M, ign), G, box, cl, f"({LETTERS[n]}) {name}")
            ax.set_xlabel(sub.replace(" · ", "\n"), fontsize=8, labelpad=2)
        fig.subplots_adjust(wspace=.03)
        save(fig, a.out)
        return
    ncol = max(len(r[4]) for r in rows)
    h, w = rows[0][5][1] - rows[0][5][0], rows[0][5][3] - rows[0][5][2]
    fig, axs = plt.subplots(len(rows), ncol, figsize=(W, len(rows) * (W / ncol * h / w + .6)),
                            squeeze=False)
    n = 0
    for i, (label, img, G, ign, panels, box, note) in enumerate(rows):
        for j in range(ncol):
            ax = axs[i, j]
            if j >= len(panels):
                ax.axis("off")
                if j == len(panels):
                    ax.text(.08, .5, note, transform=ax.transAxes, fontsize=8,
                            color="#6b6a64", va="center")
                continue
            name, M, cl, sub = panels[j]
            panel(ax, overlay(img, G, M, ign), G, box, cl, f"({LETTERS[n]}) {name}")
            n += 1
            ax.set_xlabel(sub.replace(" · ", "\n"), fontsize=8, labelpad=2)
        axs[i, 0].set_ylabel(label, fontsize=8)
    fig.subplots_adjust(wspace=.03, hspace=.3)
    save(fig, a.out)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("errors")
    e.add_argument("--image-dir", required=True); e.add_argument("--m0", required=True)
    e.add_argument("--id", required=True); e.add_argument("--out", required=True)
    s = sp.add_parser("strips")
    s.add_argument("--image-dir"); s.add_argument("--m0")
    s.add_argument("--case", action="append", required=True)
    s.add_argument("--all-clicks", action="store_true", help="show every click, not just first and last")
    s.add_argument("--compare", action="store_true",
                   help="one row: M0 of the first case, then the final mask of each case (same image)")
    s.add_argument("--out", required=True)
    for sp_ in (e, s):
        sp_.add_argument("--blur-box", action="append", default=[], metavar="X,Y,W,H",
                         help="blur this pixel box in the original image (repeatable)")
    a = ap.parse_args()
    cmd_errors(a) if a.cmd == "errors" else cmd_strips(a)


if __name__ == "__main__":
    main()
