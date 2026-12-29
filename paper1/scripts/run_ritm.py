#!/usr/bin/env python3
"""
run_ritm.py - Run RITM or FocalClick on the synthetic-error M0 cases made by make_m0.py.

--model ritm        run from the RITM repository folder (default)
--model focalclick  run from the ClickSEG repository folder, with --checkpoint pointing at the
                    FocalClick weights; --focal-merge native|always (see the FocalClick class)

Three modes:

  respect : mask-respect + anchor check (click 1 only). For every case, runs
              main     M0            + corrective click
              blank    empty mask    + corrective click
              ceiling  ground truth  + corrective click
              passive  M0            + no corrective click (anchor only, if any)
            Repeat with --anchor none and --anchor pos to compare anchor rules.

  main    : correction run. M0 + corrective click 1, then up to --max-clicks
            clicks. Each later click goes to the largest remaining error INSIDE T
            (distance-transform maximum; positive if that pixel is object in GT,
            negative if background). The previous mask is updated to RITM's latest
            prediction each time. Stops early when the remaining error in T is
            below --stop-frac of T (disable with --stop-frac 0).

  replay  : per-click ceiling. Starts from the ground truth and replays the exact
            click sequence of an earlier main run (--main-run), so every click k
            has its own ceiling. Writes main, ceiling and excess damage per click.
            Use the same --zoom/--flip/--checkpoint as the main run.

The model receives only the image, the previous mask and the click history.
Ground truth (base.png) is used only by the click simulator and the metrics.

Run from the RITM repo folder (so `isegm` can be imported), e.g. on Windows:
  python run_ritm.py --mode respect --anchor none --m0 m0_out ^
      --images datasets\\GrabCut\\data_GT --checkpoint weights\\coco_lvis_h18_itermask.pth ^
      --out ritm_respect_none --limit 10
  python run_ritm.py --mode main --anchor none --m0 m0_out ^
      --images datasets\\GrabCut\\data_GT --checkpoint weights\\coco_lvis_h18_itermask.pth ^
      --out ritm_main --only banana1

  python run_ritm.py --mode replay --zoom off --m0 m0_out ^
      --images datasets\\GrabCut\\data_GT --main-run ritm_main_zoomoff --out ritm_ceiling_replay

Outputs (in --out):
  settings.json   all run settings (model, zoom, flip, anchor, thresholds, ...)
  results.csv     one row per case x variant (respect) or case x click (main)
  masks/<image_id>/<case>_<variant or kN>.png   predicted masks
  qa/<image_id>_<case>.png  (main mode, with --qa) M0 / click 1 / last click

Metrics (ignore pixels excluded everywhere):
  iou                IoU with ground truth
  T_err_px/T_px      pixels in T still wrong;  T_fixed_frac = 1 - T_err_px / T_px
  N_damage_px        pixels in N (outside T) that were correct in M0 and are now wrong
  N_damage_far_px    same, but only N pixels more than --margin px from T
  N_damage_rel       N_damage_px / object area     (also N_damage_far_rel)
  N_fn_px / N_fp_px  N damage split into lost object / added background
  changed_vs_prev_px pixels that changed compared with the mask given to the model
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

PROB_THRESH = 0.49


# ----------------------------------------------------------------------- model

class RITM:
    """Thin wrapper around the RITM predictor, using the same calls as simulate_one.py."""

    def __init__(self, checkpoint, device_name, zoom, flip):
        import torch
        from isegm.inference import utils
        from isegm.inference.clicker import Click, Clicker
        from isegm.inference.predictors import get_predictor
        self.torch, self.Click, self.Clicker = torch, Click, Clicker
        if device_name == "auto":
            device_name = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device_name)
        torch.backends.cudnn.deterministic = True
        net = utils.load_is_model(checkpoint, device=self.device, cpu_dist_maps=True)
        self.predictor = get_predictor(net, "NoBRS", device=self.device, prob_thresh=PROB_THRESH,
                                       with_flip=flip,
                                       zoom_in_params=(dict() if zoom else None))
        self.with_prev_mask = bool(getattr(net, "with_prev_mask", False))
        self.device_name = device_name

    def new_case(self, image_rgb):
        # resets the predictor's internal state (incl. zoom-in) for every case
        self.predictor.set_input_image(image_rgb)
        self.clicker = self.Clicker()

    def add_click(self, y, x, positive):
        self.clicker.add_click(self.Click(is_positive=bool(positive), coords=(int(y), int(x))))

    def predict(self, prev_mask):
        """prev_mask: float array HxW in [0,1]. Returns probability map HxW."""
        t = self.torch.from_numpy(prev_mask.astype(np.float32))[None, None].to(self.device)
        # keep RITM's stored previous mask consistent (it is reused if zoom-in recomputes)
        self.predictor.prev_prediction = t
        return self.predictor.get_prediction(self.clicker, prev_mask=t)


class FocalClick:
    """Wrapper around ClickSEG's FocalPredictor (run from the ClickSEG folder).

    merge='native' : FocalClick as released. Each click: a coarse prediction of the whole
                     (zoomed) object region, then a refined focus crop around the click pasted
                     into it. Outside the focus crop the mask is REDRAWN by the coarse pass
                     (ClickSEG keeps the previous mask there only after 10 clicks).
    merge='always' : the same model, but the previous mask is kept everywhere outside the focus
                     crop from the first click (FocalClick's own >10-click rule applied from
                     click 1, i.e. local-only update). Code mirrors FocalPredictor.get_prediction."""

    def __init__(self, checkpoint, device_name, zoom, flip, merge):
        import torch
        from isegm.inference import utils
        from isegm.inference.clicker import Click, Clicker
        from isegm.inference.predictors import get_predictor
        self.torch, self.Click, self.Clicker = torch, Click, Clicker
        if device_name == "auto":
            device_name = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device_name)
        torch.backends.cudnn.deterministic = True
        net = utils.load_is_model(checkpoint, device=self.device, cpu_dist_maps=True)
        self.predictor = get_predictor(net, "FocalClick", device=self.device, prob_thresh=PROB_THRESH,
                                       with_flip=flip, zoom_in_params=(dict() if zoom else None))
        self.with_prev_mask = bool(getattr(net, "with_prev_mask", False))
        self.device_name = device_name
        self.merge = merge

    def new_case(self, image_rgb):
        self.predictor.set_input_image(image_rgb)
        self.clicker = self.Clicker()

    def add_click(self, y, x, positive):
        self.clicker.add_click(self.Click(is_positive=bool(positive), coords=(int(y), int(x))))

    def predict(self, prev_mask):
        torch = self.torch
        # clamp: FocalClick converts probabilities to logits, log(0) would give infinities
        pm = np.clip(prev_mask.astype(np.float32), 1e-4, 1 - 1e-4)
        t = torch.from_numpy(pm)[None, None].to(self.device)
        self.predictor.prev_prediction = t
        with torch.no_grad():
            return self._predict(t, keep_prev=(self.merge == "always"))

    n_crop_fixes = 0

    def _safe_crop(self, y1, y2, x1, x2, cy, cx, H, W, minsz=16):
        """ClickSEG crashes when its focus crop has zero height or width (e.g. an empty
        coarse mask). Only in that case, widen the crop to minsz px around its centre."""
        fixed = False
        if y2 - y1 < minsz:
            c = (y1 + y2) // 2 if y2 > y1 else cy
            y1 = max(0, min(H - minsz, c - minsz // 2)); y2 = min(H, y1 + minsz); fixed = True
        if x2 - x1 < minsz:
            c = (x1 + x2) // 2 if x2 > x1 else cx
            x1 = max(0, min(W - minsz, c - minsz // 2)); x2 = min(W, x1 + minsz); fixed = True
        if fixed:
            FocalClick.n_crop_fixes += 1
        return int(y1), int(y2), int(x1), int(x2)

    def _predict(self, t, keep_prev):
        """Mirrors FocalPredictor.get_prediction. keep_prev=False: as released (outside the
        focus crop the coarse prediction is used; ClickSEG keeps the previous mask there only
        after 10 clicks, never reached with 5). keep_prev=True: previous mask kept outside the
        focus crop from click 1. Only change besides that: the empty-crop guard above."""
        import torch.nn.functional as F
        from isegm.utils.crop_local import get_focus_cropv1
        torch, p = self.torch, self.predictor
        clicks_list = self.clicker.get_clicks()
        last_y, last_x = clicks_list[-1].coords[0], clicks_list[-1].coords[1]
        input_image = p.original_image
        if getattr(p.net, "with_prev_mask", False):
            input_image = torch.cat((input_image, t), dim=1)
        image_nd, clicks_lists, is_image_changed = p.apply_transforms(input_image, [clicks_list])
        try:
            y1, y2, x1, x2 = p.transforms[0]._object_roi
            global_roi = (y1, y2 + 1, x1, x2 + 1)
        except Exception:
            h, w = t.shape[-2], t.shape[-1]
            global_roi = (0, h, 0, w)
        p.global_roi = global_roi
        pred_logits, feature = p._get_prediction(image_nd, clicks_lists, is_image_changed)
        prediction = F.interpolate(pred_logits, mode="bilinear", align_corners=True, size=image_nd.size()[2:])
        for tr in reversed(p.transforms):
            prediction = tr.inv_transform(prediction)
        prediction = torch.log(prediction / (1 - prediction))
        y1, y2, x1, x2 = get_focus_cropv1(prediction.cpu().numpy()[0, 0], t.cpu().numpy()[0, 0],
                                          global_roi, last_y, last_x, p.focus_crop_r)
        H, W = t.shape[-2], t.shape[-1]
        y1, y2, x1, x2 = self._safe_crop(y1, y2, x1, x2, int(last_y), int(last_x), H, W)
        focus_roi = (y1, y2, x1, x2)
        p.focus_roi = focus_roi
        focus_in_global = p.mapp_roi(focus_roi, global_roi)
        focus_pred = p._get_refine(pred_logits, p.original_image, clicks_list, feature, focus_roi, focus_in_global)
        focus_pred = F.interpolate(focus_pred, (y2 - y1, x2 - x1), mode="bilinear", align_corners=True)
        base = torch.log(t / (1 - t)).clone() if keep_prev else prediction
        base[:, :, y1:y2, x1:x2] = focus_pred
        merged = torch.sigmoid(base)
        p.prev_prediction = merged
        p.transforms[0]._prev_probs = merged.cpu().numpy()
        return merged.cpu().numpy()[0, 0]


class MockModel:
    """Stand-in used only to test this script without RITM (--mock)."""

    def __init__(self, *a, **k):
        self.with_prev_mask, self.device_name = True, "mock"

    def new_case(self, image_rgb):
        self.clicks = []

    def add_click(self, y, x, positive):
        self.clicks.append((y, x, positive))

    def predict(self, prev_mask):
        m = prev_mask.copy()
        H, W = m.shape
        yy, xx = np.ogrid[:H, :W]
        for y, x, pos in self.clicks:
            m[(yy - y) ** 2 + (xx - x) ** 2 <= 15 ** 2] = 1.0 if pos else 0.0
        return m


# ----------------------------------------------------------------------- helpers

def load_mask(path):
    return np.array(Image.open(path).convert("L")) > 127


def save_mask(path, m):
    Image.fromarray(m.astype(np.uint8) * 255).save(path)


def find_image(folder, image_id):
    for ext in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".JPG", ".BMP", ".PNG"):
        p = folder / f"{image_id}{ext}"
        if p.exists():
            return p
    return None


def dt_max(region):
    dt = ndi.distance_transform_edt(np.pad(region, 1))[1:-1, 1:-1]
    y, x = np.unravel_index(np.argmax(dt), dt.shape)
    return int(y), int(x), float(dt[y, x])


def anchor_click(base, T):
    """Positive anchor deep inside the correct object, as far as possible from T."""
    region = base & ~ndi.binary_dilation(T, iterations=3)
    if not region.any():
        return None
    return dt_max(region)[:2]


def next_click(pred, gt, T, ignore):
    """Largest remaining error component inside T -> click at its DT maximum."""
    err = (pred != gt) & T & ~ignore
    if not err.any():
        return None
    lab, n = ndi.label(err, structure=np.ones((3, 3)))
    sizes = np.bincount(lab.ravel())[1:]
    comp = lab == (np.argmax(sizes) + 1)
    y, x, _ = dt_max(comp)
    return y, x, bool(gt[y, x])


def metrics(pred, gt, M0, T, ignore, near_T, A, prev_given):
    valid = ~ignore
    inter = (pred & gt & valid).sum()
    union = ((pred | gt) & valid).sum()
    N = valid & ~T
    correct0 = (M0 == gt) & N
    damage = correct0 & (pred != gt)
    damage_far = damage & ~near_T
    T_px = int((T & valid).sum())
    T_err = int(((pred != gt) & T & valid).sum())
    return dict(
        iou=round(float(inter / union), 5) if union else 1.0,
        T_px=T_px, T_err_px=T_err,
        T_fixed_frac=round(1 - T_err / T_px, 5) if T_px else None,
        N_damage_px=int(damage.sum()),
        N_damage_far_px=int(damage_far.sum()),
        N_damage_rel=round(float(damage.sum() / A), 5),
        N_damage_far_rel=round(float(damage_far.sum() / A), 5),
        N_fn_px=int((damage & gt).sum()),
        N_fp_px=int((damage & ~gt).sum()),
        changed_vs_prev_px=int(((pred != prev_given) & valid).sum()),
    )


def qa_strip(img, gt, M0, preds, clicks, path, w=260):
    """M0, click 1, last click; red = missing object, blue = extra background."""
    H, W = gt.shape
    s = w / W
    panels = []
    for name, m, cl in [("M0", M0, [])] + [(f"k{k}", p, clicks[:k]) for k, p in preds]:
        c = (img * 0.55).astype(np.uint8)
        c[gt & ~m] = (0.3 * c[gt & ~m] + 0.7 * np.array([230, 40, 40])).astype(np.uint8)
        c[~gt & m] = (0.3 * c[~gt & m] + 0.7 * np.array([40, 120, 255])).astype(np.uint8)
        pil = Image.fromarray(c).resize((w, int(H * s)))
        from PIL import ImageDraw
        d = ImageDraw.Draw(pil)
        for (y, x, pos) in cl:
            d.ellipse([x * s - 4, y * s - 4, x * s + 4, y * s + 4],
                      fill=(255, 255, 0) if pos else (255, 0, 255), outline=(0, 0, 0))
        d.text((4, 4), name, fill=(255, 255, 255))
        panels.append(pil)
    sheet = Image.new("RGB", (len(panels) * (w + 4), int(H * s)), "white")
    for i, p in enumerate(panels):
        sheet.paste(p, (i * (w + 4), 0))
    sheet.save(path)


# ----------------------------------------------------------------------- runs

def run_case_respect(model, img, gt, ignore, M0, T, A, case, anchor, near_T):
    rows, preds = [], {}
    c1 = (case["click1_y"], case["click1_x"], case["click1_sign"] == "positive")
    variants = [("main", M0, True), ("blank", np.zeros_like(M0), True),
                ("ceiling", gt.copy(), True)]
    if anchor is not None:
        variants.append(("passive", M0, False))
    for name, prev, with_click in variants:
        model.new_case(img)
        n_clicks = 0
        if anchor is not None:
            model.add_click(anchor[0], anchor[1], True)
            n_clicks += 1
        if with_click:
            model.add_click(*c1)
            n_clicks += 1
        if n_clicks == 0:
            continue
        prob = model.predict(prev.astype(np.float32))
        pred = prob > PROB_THRESH
        preds[name] = pred
        rows.append(dict(variant=name, n_clicks=n_clicks,
                         **metrics(pred, gt, M0, T, ignore, near_T, A, prev)))
    return rows, preds


def run_case_main(model, img, gt, ignore, M0, T, A, case, anchor, near_T, args):
    rows, preds, clicks = [], [], []
    model.new_case(img)
    if anchor is not None:
        model.add_click(anchor[0], anchor[1], True)
    click = (case["click1_y"], case["click1_x"], case["click1_sign"] == "positive")
    prev = M0.astype(np.float32)
    T_scored = (T & ~ignore).sum()
    for k in range(1, args.max_clicks + 1):
        model.add_click(*click)
        clicks.append(click)
        prob = model.predict(prev)
        pred = prob > PROB_THRESH
        m = metrics(pred, gt, M0, T, ignore, near_T, A, prev > PROB_THRESH)
        rows.append(dict(click=k, click_y=click[0], click_x=click[1],
                         click_sign="positive" if click[2] else "negative", **m))
        preds.append((k, pred))
        prev = np.asarray(prob, dtype=np.float32)   # RITM's own probability map, as in its native loop
        if args.stop_frac > 0 and m["T_err_px"] <= args.stop_frac * T_scored:
            break
        click = next_click(pred, gt, T, ignore)
        if click is None:
            break
    return rows, preds, clicks


def run_case_replay(model, img, gt, ignore, M0, T, A, main_rows, near_T):
    """Per-click ceiling: start from the ground truth and replay the main run's exact
    click sequence (same coordinates, signs and anchor), feeding back RITM's own output
    as in the main run. Returns one row per click with main, ceiling and excess metrics."""
    rows, preds = [], []
    model.new_case(img)
    a = main_rows[0].get("anchor_yx") or ""
    if a.strip():
        ay, ax = (int(v) for v in a.split())
        model.add_click(ay, ax, True)
    prev = gt.astype(np.float32)
    for r in main_rows:
        model.add_click(int(r["click_y"]), int(r["click_x"]), r["click_sign"] == "positive")
        prob = model.predict(prev)
        pred = prob > PROB_THRESH
        c = metrics(pred, gt, M0, T, ignore, near_T, A, prev > PROB_THRESH)
        prev = np.asarray(prob, dtype=np.float32)
        out = dict(click=int(r["click"]), main_iou=float(r["iou"]), ceil_iou=c["iou"],
                   main_N_damage_rel=float(r["N_damage_rel"]), ceil_N_damage_rel=c["N_damage_rel"],
                   main_N_damage_far_rel=float(r["N_damage_far_rel"]), ceil_N_damage_far_rel=c["N_damage_far_rel"],
                   ceil_N_fn_px=c["N_fn_px"], ceil_N_fp_px=c["N_fp_px"])
        out["excess_pct"] = round(100 * (out["main_N_damage_rel"] - out["ceil_N_damage_rel"]), 4)
        out["excess_far_pct"] = round(100 * (out["main_N_damage_far_rel"] - out["ceil_N_damage_far_rel"]), 4)
        rows.append(out)
        preds.append((int(r["click"]), pred))
    return rows, preds


def summarise_replay(rows):
    print("\nPer-click ceiling: mean excess damage (main - ceiling at the SAME click), % of object area")
    conds = [c for c in ("FN", "B_IN", "FP", "B_OUT") if any(r["condition"] == c for r in rows)]
    print(f"{'cond':<7}" + "".join(f"{'k' + str(k):>9}" for k in range(1, 6)) + f"{'ceilIoU k1':>12}{'ceilIoU kmax':>13}")
    for c in conds:
        line = f"{c:<7}"
        for k in range(1, 6):
            v = [r["excess_pct"] for r in rows if r["condition"] == c and r["click"] == k]
            line += f"{np.mean(v):>9.3f}" if v else f"{'-':>9}"
        k1 = [r["ceil_iou"] for r in rows if r["condition"] == c and r["click"] == 1]
        last = {}
        for r in rows:
            if r["condition"] == c:
                key = (r["image_id"], r["target_mag"])
                if key not in last or r["click"] > last[key]["click"]:
                    last[key] = r
        print(line + f"{np.mean(k1):>12.4f}{np.mean([r['ceil_iou'] for r in last.values()]):>13.4f}")
    print("(cases that stopped early contribute only to the clicks they used)")


# ----------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["respect", "main", "replay"], required=True)
    ap.add_argument("--model", choices=["ritm", "focalclick"], default="ritm",
                    help="ritm (run from the RITM folder) or focalclick (run from the ClickSEG folder)")
    ap.add_argument("--focal-merge", choices=["native", "always"], default="native",
                    help="FocalClick only: native = as released; always = keep previous mask outside the focus crop")
    ap.add_argument("--main-run", help="replay mode: output folder of a main run whose clicks are replayed")
    ap.add_argument("--m0", required=True, help="output folder of make_m0.py")
    ap.add_argument("--images", required=True, help="image folder (GrabCut: data_GT)")
    ap.add_argument("--checkpoint", default=r"weights\coco_lvis_h18_itermask.pth")
    ap.add_argument("--out", required=True)
    ap.add_argument("--anchor", choices=["none", "pos"], default="none",
                    help="none: corrective clicks only; pos: one positive anchor click deep in the correct object")
    ap.add_argument("--zoom", choices=["on", "off"], default="on", help="RITM zoom-in (on = RITM default)")
    ap.add_argument("--flip", choices=["on", "off"], default="on", help="horizontal-flip averaging (on = RITM default)")
    ap.add_argument("--max-clicks", type=int, default=5)
    ap.add_argument("--stop-frac", type=float, default=0.05,
                    help="stop when remaining error in T <= this fraction of T (0 = always run all clicks)")
    ap.add_argument("--margin", type=int, default=5, help="px around T excluded in N_damage_far")
    ap.add_argument("--device", default="auto", help="auto, cpu, or cuda:0")
    ap.add_argument("--only", nargs="*", help="only these image ids")
    ap.add_argument("--conditions", nargs="*", help="only these conditions, e.g. FN FP")
    ap.add_argument("--limit", type=int, help="first N images only")
    ap.add_argument("--qa", action="store_true", help="save QA strips (main mode)")
    ap.add_argument("--no-masks", action="store_true", help="do not save predicted masks")
    ap.add_argument("--mock", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    m0_dir, img_dir, out = Path(args.m0), Path(args.images), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    main_by_case = {}
    if args.mode == "replay":
        if not args.main_run:
            raise SystemExit("--mode replay needs --main-run <folder of the main run>")
        mr = Path(args.main_run)
        ms = json.loads((mr / "settings.json").read_text()) if (mr / "settings.json").exists() else {}
        for key in ("model", "focal_merge", "zoom", "flip", "checkpoint"):
            if key in ms and str(ms[key]) != str(getattr(args, key)):
                raise SystemExit(f"Setting mismatch: main run used {key}={ms[key]}, this run has "
                                 f"{key}={getattr(args, key)}. Use the same settings.")
        with open(mr / "results.csv", newline="") as f:
            for r in csv.DictReader(f):
                main_by_case.setdefault((r["image_id"], r["condition"], r["target_mag"]), []).append(r)
        for v in main_by_case.values():
            v.sort(key=lambda r: int(r["click"]))
    if args.mock:
        model = MockModel()
    else:
        if args.model == "focalclick":
            model = FocalClick(args.checkpoint, args.device, args.zoom == "on", args.flip == "on", args.focal_merge)
        else:
            model = RITM(args.checkpoint, args.device, args.zoom == "on", args.flip == "on")
        if not model.with_prev_mask:
            print("WARNING: this checkpoint has no previous-mask input; M0 will be ignored. "
                  "Use an *_itermask checkpoint.")

    zoom_params = None
    if not args.mock and getattr(model.predictor, "zoom_in", None) is not None:
        z = model.predictor.zoom_in
        zoom_params = dict(skip_clicks=z.skip_clicks, target_size=z.target_size,
                           expansion_ratio=z.expansion_ratio, min_crop_size=z.min_crop_size)
    settings = dict(vars(args), prob_thresh=PROB_THRESH, model_uses_prev_mask=model.with_prev_mask,
                    zoom_params=zoom_params,
                    device_used=model.device_name, started=time.strftime("%Y-%m-%d %H:%M:%S"))
    gen_params = m0_dir / "params.json"
    if gen_params.exists():
        settings["m0_generator"] = json.loads(gen_params.read_text())
    (out / "settings.json").write_text(json.dumps(settings, indent=2, default=str))

    with open(m0_dir / "cases.csv", newline="") as f:
        cases = [r for r in csv.DictReader(f) if r["status"] == "ok"]
    ids = sorted({c["image_id"] for c in cases})
    if args.only:
        ids = [i for i in ids if i in set(args.only)]
    if args.limit:
        ids = ids[: args.limit]
    if args.conditions:
        cases = [c for c in cases if c["condition"] in set(args.conditions)]

    rows_out, t0, n_done = [], time.time(), 0
    for image_id in ids:
        ip = find_image(img_dir, image_id)
        if ip is None:
            print(f"{image_id}: image not found in {img_dir}, skipped")
            continue
        img = np.array(Image.open(ip).convert("RGB"))
        gt = load_mask(m0_dir / image_id / "base.png")
        ignore = load_mask(m0_dir / image_id / "ignore.png")
        A = int((gt & ~ignore).sum())
        (out / "masks" / image_id).mkdir(parents=True, exist_ok=True)
        for case in [c for c in cases if c["image_id"] == image_id]:
            for k in ("click1_y", "click1_x"):
                case[k] = int(case[k])
            tag = f"{case['condition']}_{int(round(float(case['target_mag']) * 100)):02d}"
            M0 = load_mask(m0_dir / case["m0_file"])
            T = load_mask(m0_dir / case["t_file"])
            near_T = ndi.binary_dilation(T, iterations=args.margin) & ~T
            anchor = anchor_click(gt & M0, T) if args.anchor == "pos" else None
            base_row = dict(image_id=image_id, condition=case["condition"],
                            target_mag=case["target_mag"], m0_iou=case["m0_iou"],
                            anchor=args.anchor, anchor_yx=None if anchor is None else f"{anchor[0]} {anchor[1]}",
                            zoom=args.zoom, flip=args.flip, model=args.model,
                            focal_merge=args.focal_merge if args.model == "focalclick" else "")
            if args.mode == "replay":
                mrows = main_by_case.get((image_id, case["condition"], case["target_mag"]))
                if not mrows:
                    continue
                rows, preds = run_case_replay(model, img, gt, ignore, M0, T, A, mrows, near_T)
                base_row["anchor"] = mrows[0].get("anchor")
                for r in rows:
                    rows_out.append({**base_row, "condition": case["condition"], **r})
                if not args.no_masks:
                    for k, p in preds:
                        save_mask(out / "masks" / image_id / f"{tag}_ceil_k{k}.png", p)
            elif args.mode == "respect":
                rows, preds = run_case_respect(model, img, gt, ignore, M0, T, A, case, anchor, near_T)
                for r in rows:
                    rows_out.append({**base_row, **r})
                if not args.no_masks:
                    for name, p in preds.items():
                        save_mask(out / "masks" / image_id / f"{tag}_{name}.png", p)
            else:
                rows, preds, clicks = run_case_main(model, img, gt, ignore, M0, T, A, case,
                                                    anchor, near_T, args)
                for r in rows:
                    rows_out.append({**base_row, "n_clicks_used": len(rows), **r})
                if not args.no_masks:
                    for k, p in preds:
                        save_mask(out / "masks" / image_id / f"{tag}_k{k}.png", p)
                if args.qa:
                    (out / "qa").mkdir(exist_ok=True)
                    shown = [preds[0]] + ([preds[-1]] if len(preds) > 1 else [])
                    qa_strip(img, gt, M0, shown, clicks, out / "qa" / f"{image_id}_{tag}.png")
            n_done += 1
        print(f"{image_id}: done ({n_done} cases, {time.time() - t0:.0f}s)")

    if rows_out:
        fields = list(dict.fromkeys(k for r in rows_out for k in r))
        with open(out / "results.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fields)
            w.writeheader()
            w.writerows(rows_out)
    print(f"\nSaved {len(rows_out)} rows to {out / 'results.csv'}")
    if args.model == "focalclick" and not args.mock:
        settings["focus_crop_fixes"] = FocalClick.n_crop_fixes
        (out / "settings.json").write_text(json.dumps(settings, indent=2, default=str))
        print(f"FocalClick empty focus crops widened: {FocalClick.n_crop_fixes}")
    if args.mode == "replay" and rows_out:
        summarise_replay(rows_out)
    if args.mode == "respect" and rows_out:
        summarise_respect(rows_out)


def summarise_respect(rows):
    print("\nMask-respect summary (means over cases)")
    print(f"{'variant':<9}{'IoU':>8}{'T fixed':>9}{'N dmg %':>9}{'N far %':>9}")
    for v in ("main", "blank", "ceiling", "passive"):
        r = [x for x in rows if x["variant"] == v]
        if not r:
            continue
        mean = lambda k: np.mean([float(x[k]) for x in r if x[k] is not None])
        print(f"{v:<9}{mean('iou'):>8.4f}{mean('T_fixed_frac'):>9.3f}"
              f"{100 * mean('N_damage_rel'):>9.2f}{100 * mean('N_damage_far_rel'):>9.2f}")
    print("Read: main should beat blank (M0 is used); ceiling shows the best preservation "
          "possible; passive shows what RITM changes with no corrective click.")


if __name__ == "__main__":
    main()
