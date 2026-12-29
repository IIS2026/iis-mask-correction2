#!/usr/bin/env python3
"""
run_ritm.py - Run RITM or FocalClick on the synthetic-error M0 cases made by make_m0.py.

--model ritm        run from the RITM repository folder (default)
--model segnext     run from any folder, with --segnext-root SegNext\\segnext and --checkpoint pointing at
                    a SegNext .pth (e.g. weights\\vitb_sa2_cocolvis_hq44k_epoch_0.pth); --fp16 on a GPU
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

def safe_dist_maps(points, rows, cols, norm_delimeter):
    """Same output as RITM's Cython get_dist_maps: squared distance to the nearest click divided
    by norm_delimeter^2, 1e6 where there is no click; first half of the rows are positive clicks.
    The Cython version writes the seed pixel without a bounds check and keeps its search queue in
    a fixed buffer of 4 x H x W entries, so a click outside the (zoom-in) crop or a long chain of
    dense clicks from a scribble can write past the end of memory (Windows: 'access violation').
    This version computes the same distances exactly and cannot overrun."""
    pts = np.asarray(points, np.float32)
    n = pts.shape[0] // 2
    out = np.full((2, rows, cols), 1e6, np.float32)
    rr = np.arange(rows, dtype=np.float32)[:, None]
    cc = np.arange(cols, dtype=np.float32)[None, :]
    for layer, block in ((0, pts[:n]), (1, pts[n:])):
        for x, y, _ in block:
            if x < 0:
                continue
            x, y = float(round(float(x))), float(round(float(y)))
            d = ((rr - x) / norm_delimeter) ** 2 + ((cc - y) / norm_delimeter) ** 2
            np.minimum(out[layer], d, out=out[layer])
    return out


def guard_dist_maps(net):
    """Use the original Cython click maps when they are safe (at most 5 clicks per sign, all inside
    the crop: every click-mode case, so Paper 1 results are unchanged) and safe_dist_maps otherwise
    (scribbles given as dense clicks). Returns how many DistMaps layers were guarded."""
    n = 0
    for m in net.modules():
        if type(m).__name__ == "DistMaps" and getattr(m, "cpu_mode", False):
            fast = m._get_dist_maps

            def pick(points, rows, cols, nd, fast=fast):
                pts = np.asarray(points)
                half = pts.shape[0] // 2
                valid = pts[:, 0] >= 0
                inside = ((np.round(pts[:, 0]) < rows) & (np.round(pts[:, 1]) < cols)
                          & (np.round(pts[:, 1]) >= 0))
                ok = (valid[:half].sum() <= 5 and valid[half:].sum() <= 5
                      and bool(np.all(inside[valid])))
                return fast(points, rows, cols, nd) if ok else safe_dist_maps(points, rows, cols, nd)

            m._get_dist_maps = pick
            n += 1
    return n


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
        guard_dist_maps(net)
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


class ScribblePromptModel:
    """ScribblePrompt-UNet (Wong et al., ECCV 2024): accepts clicks, scribbles and the previous
    prediction's logits natively. Trained on biomedical images only; works on a grayscale image
    resized to 128x128 (a known limit on natural images, which the feasibility check measures).
    predict() crops a square around the mask and prompts first, then resizes the crop to 128.
    Weights: put ScribblePrompt_unet_v1_nf192_res128.pt in ScribblePrompt\\checkpoints (Dropbox
    link in that folder's download.sh).
    Install: pip install "scribbleprompt @ git+https://github.com/halleewong/ScribblePrompt.git"
    UNTESTED until the first run on the real machine."""

    native_scribbles = True

    def __init__(self, device_name):
        import torch
        from scribbleprompt import ScribblePromptUNet
        self.torch = torch
        if device_name == "auto":
            device_name = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device_name = device_name
        try:
            self.net = ScribblePromptUNet(device=device_name)
        except TypeError:
            self.net = ScribblePromptUNet()
        self.with_prev_mask = True

    def new_case(self, image_rgb):
        g = np.asarray(image_rgb, dtype=np.float32).mean(axis=2)
        g = (g - g.min()) / max(float(g.max() - g.min()), 1e-6)       # min-max to [0, 1]
        self.img = g
        self.clicks = []
        self.scrib = np.zeros((2,) + g.shape, np.float32)             # ch0 positive, ch1 negative

    def add_click(self, y, x, positive):
        self.clicks.append((int(y), int(x), bool(positive)))

    def add_scribble(self, m, positive):
        self.scrib[0 if positive else 1][m] = 1.0

    def _roi(self, prev_mask):
        """Square crop around the current mask and all prompts, 40% margin (like RITM's zoom-in).
        ScribblePrompt works at 128x128, so without a crop thin errors would vanish."""
        m = prev_mask > 0.5
        m = m | self.scrib.any(axis=0)
        for y, x, _ in self.clicks:
            m[y, x] = True
        H, W = m.shape
        if not m.any():
            return 0, H, 0, W
        ys, xs = np.nonzero(m)
        cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
        half = max(ys.max() - ys.min(), xs.max() - xs.min(), 32) * 0.7
        y0, y1 = int(max(0, cy - half)), int(min(H, cy + half + 1))
        x0, x1 = int(max(0, cx - half)), int(min(W, cx + half + 1))
        return y0, y1, x0, x1

    def predict(self, prev_mask):
        import torch.nn.functional as F
        torch = self.torch
        dev = torch.device(self.device_name)
        S = 128
        y0, y1, x0, x1 = self._roi(prev_mask)
        h, w = y1 - y0, x1 - x0
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(dev)
        rs = lambda a, mode: F.interpolate(t(a)[None] if a.ndim == 3 else t(a)[None, None],
                                           size=(S, S), mode=mode)
        img = rs(self.img[y0:y1, x0:x1], "bilinear").clamp(0, 1)
        scr = (rs(self.scrib[:, y0:y1, x0:x1], "bilinear") > 0.2).float()   # keep thin strokes alive
        inside = [(y, x, p) for y, x, p in self.clicks if y0 <= y < y1 and x0 <= x < x1]
        if inside:
            pc = torch.tensor([[min(S - 1, int((x - x0) * S / w)), min(S - 1, int((y - y0) * S / h))]
                               for y, x, _ in inside], dtype=torch.long, device=dev)[None]   # xy, int
            pl = t([1.0 if p else 0.0 for _, _, p in inside])[None]
        else:
            pc = pl = None
        pm = np.clip(prev_mask[y0:y1, x0:x1].astype(np.float32), 1e-4, 1 - 1e-4)
        logits = rs(np.log(pm / (1 - pm)), "bilinear")
        with torch.no_grad():
            out = self.net.predict(img, pc, pl, scr, None, logits, return_logits=True)
            out = torch.sigmoid(F.interpolate(out, size=(h, w), mode="bilinear"))
        full = np.clip(prev_mask.astype(np.float32), 0, 1).copy()      # outside the crop: unchanged
        full[y0:y1, x0:x1] = out.float().cpu().numpy()[0, 0]
        return full


class SegNext:
    """SegNext (Liu et al., CVPR 2024), ViT-B at 1024x1024. Takes the image, the previous mask and
    a dense prompt map: channel 1 = positive clicks and positive scribbles, channel 2 = negative
    clicks and negative scribbles (the paper's own encoding; the model was trained on clicks only).
    The released code builds the click channels from points only, so predict() draws each scribble
    into the same channel, dilated to the click-disk radius (--scribble-radius, default 5 px at 1024).
    Run with --segnext-root pointing at SegNext\\segnext (the folder that holds its isegm package).
    If mmcv is not installed, its ConvModule (1x1 conv + ReLU) is replaced by a plain-PyTorch copy
    with the same weight names, so the checkpoint still loads with strict=True."""

    native_scribbles = True

    def __init__(self, checkpoint, device_name, root, fp16=False, scribble_radius=5):
        import sys, types
        import torch
        self.torch = torch
        root = str(Path(root).resolve())
        if not (Path(root) / "isegm").is_dir():
            raise SystemExit(f"--segnext-root {root} has no isegm folder; point it at SegNext\\segnext")
        for k in [k for k in sys.modules if k == "isegm" or k.startswith("isegm.")]:
            del sys.modules[k]                       # never mix with RITM's isegm package
        sys.path.insert(0, root)
        try:
            from mmcv.cnn import ConvModule          # noqa: F401
            self.mmcv = "mmcv"
        except Exception:
            nn = torch.nn

            class ConvModule(nn.Module):
                def __init__(self, in_channels, out_channels, kernel_size, **kw):
                    super().__init__()
                    self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, bias=True)
                    self.activate = nn.ReLU(inplace=True)

                def forward(self, x):
                    return self.activate(self.conv(x))

            cnn = types.ModuleType("mmcv.cnn")
            cnn.ConvModule = ConvModule
            mm = types.ModuleType("mmcv")
            mm.cnn = cnn
            sys.modules["mmcv"], sys.modules["mmcv.cnn"] = mm, cnn
            self.mmcv = "fallback"
        from isegm.utils.serialization import load_model
        from isegm.inference.clicker import Click
        from isegm.inference.predictor import BasePredictor
        self.Click = Click
        if device_name == "auto":
            device_name = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device_name = device_name
        dev = torch.device(device_name)
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        net = load_model(state["config"])
        net.load_state_dict(state["state_dict"], strict=True)
        for p in net.parameters():
            p.requires_grad = False
        self.net = net.to(dev).eval()
        self.predictor = BasePredictor(self.net)
        self.fp16 = bool(fp16) and dev.type == "cuda"
        self.r = int(scribble_radius)
        self.with_prev_mask = True
        self.use_disks = bool(getattr(self.net.dist_maps, "use_disks", False))

    def _ac(self):
        import contextlib
        if self.fp16:
            return self.torch.autocast("cuda", dtype=self.torch.float16)
        return contextlib.nullcontext()

    def new_case(self, image_rgb):
        with self.torch.no_grad(), self._ac():
            self.predictor.set_image(np.ascontiguousarray(image_rgb))
        self.clicks = []
        self.scrib = np.zeros((2,) + image_rgb.shape[:2], np.float32)   # ch0 positive, ch1 negative

    def add_click(self, y, x, positive):
        self.clicks.append(self.Click(is_positive=bool(positive), coords=(int(y), int(x)),
                                      indx=len(self.clicks)))

    def add_scribble(self, m, positive):
        # keep the centre line only; _prompt_feats gives it the click-disk width at 1024x1024
        from skimage.morphology import skeletonize
        self.scrib[0 if positive else 1][skeletonize(np.asarray(m, bool))] = 1.0

    def _prompt_feats(self, prev):
        """Same steps as PlainVitModel.get_prompt_feats, plus the scribble strokes."""
        torch, F, net = self.torch, self.torch.nn.functional, self.net
        L = net.target_length
        H, W = prev.shape[-2:]
        pm = F.interpolate(prev, L, mode="bilinear", align_corners=False)
        pts = self.predictor.get_points_nd([self.clicks]).clone()
        for b in range(pts.shape[0]):
            for i in range(pts.shape[1]):
                if pts[b, i, 2] > -1:
                    pts[b, i, 0] = int(pts[b, i, 0] * (L / H) + 0.5)
                    pts[b, i, 1] = int(pts[b, i, 1] * (L / W) + 0.5)
        point_mask = net.dist_maps(pm.shape, pts)
        if self.scrib.any():
            s = torch.from_numpy(self.scrib)[None].to(pm.device)
            s = (F.interpolate(s, L, mode="bilinear", align_corners=False) > 0.2).float()
            k = torch.arange(-self.r, self.r + 1, device=pm.device, dtype=torch.float32)
            disk = ((k[:, None] ** 2 + k[None, :] ** 2) <= self.r ** 2).float()[None, None]
            s = (F.conv2d(s.view(2, 1, L, L), disk, padding=self.r) > 0).float().view(1, 2, L, L)
            point_mask = torch.maximum(point_mask, s) if self.use_disks else torch.minimum(point_mask, 1 - s)
        prompt = torch.cat((pm, point_mask.to(pm.dtype)), dim=1)
        f = net.visual_prompts_encoder(prompt)
        B, N, C = f.shape
        p = net.visual_prompts_encoder.patch_size
        return f.transpose(1, 2).contiguous().reshape(B, C, L // p[0], L // p[1])

    def predict(self, prev_mask):
        torch = self.torch
        dev = torch.device(self.device_name)
        prev = torch.from_numpy(np.clip(prev_mask, 0, 1).astype(np.float32))[None, None].to(dev)
        self.predictor.prev_mask = prev
        with torch.no_grad(), self._ac():
            pf = self._prompt_feats(prev)
            out = self.net(self.predictor.orig_img_shape, self.predictor.image_feats, pf)
            prob = torch.sigmoid(out["instances"].float())
        return prob.cpu().numpy()[0, 0]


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


CLICK_POLICIES = ("deepest", "centroid", "edge", "random", "uncertain")
MIN_DEPTH = 2.0        # px: every policy clicks at least this far inside the error (not on its rim)


def choose_click(policy, pred, gt, T, ignore, prob, rng):
    """Click on the largest remaining error component inside T, placed by `policy`:
      deepest   : distance-transform maximum (the usual simulated user; Papers 1-2)
      centroid  : the component pixel nearest its centre of mass (a user aiming at 'the middle')
      edge      : the pixel nearest the true object outline (a user clicking where the outline is wrong)
      random    : a random pixel of the component (an imprecise user), seeded by case and click
      uncertain : the pixel where the model's last probability is nearest 0.5 (model-suggested click)
    All policies use pixels at least MIN_DEPTH px inside the component when it has any.
    Returns ((y, x, positive), features) or (None, None)."""
    err = (pred != gt) & T & ~ignore
    if not err.any():
        return None, None
    lab, n = ndi.label(err, structure=np.ones((3, 3)))
    sizes = np.bincount(lab.ravel())[1:]
    comp = lab == (np.argmax(sizes) + 1)
    dt = ndi.distance_transform_edt(np.pad(comp, 1))[1:-1, 1:-1]
    ok = comp & (dt >= min(MIN_DEPTH, dt.max()))
    ys, xs = np.nonzero(ok)
    if policy == "deepest":
        y, x, _ = dt_max(comp)
    elif policy == "centroid":
        cy, cx = np.argwhere(comp).mean(0)
        i = int(np.argmin((ys - cy) ** 2 + (xs - cx) ** 2)); y, x = int(ys[i]), int(xs[i])
    elif policy == "edge":
        edge = gt ^ ndi.binary_erosion(gt)
        d_edge = ndi.distance_transform_edt(~edge) if edge.any() else np.zeros_like(dt)
        i = int(np.argmin(d_edge[ys, xs])); y, x = int(ys[i]), int(xs[i])
    elif policy == "random":
        i = int(rng.integers(len(ys))); y, x = int(ys[i]), int(xs[i])
    elif policy == "uncertain":
        u = np.abs(np.asarray(prob, np.float32)[ys, xs] - 0.5)
        if np.ptp(u) == 0:            # no graded map yet (click 1 on a binary M0): fall back to deepest
            y, x, _ = dt_max(comp)
        else:
            i = int(np.argmin(u)); y, x = int(ys[i]), int(xs[i])
    else:
        raise ValueError(policy)
    return (y, x, bool(gt[y, x])), click_features(y, x, comp, dt, gt, prob)


def click_features(y, x, comp, dt, gt, prob):
    """Per-click descriptors for the risk-prediction study: how deep inside the error the click is,
    how far from the true outline, how big the error is, and how sure the model was there."""
    edge = gt ^ ndi.binary_erosion(gt)
    d_edge = float(ndi.distance_transform_edt(~edge)[y, x]) if edge.any() else -1.0
    p = float(np.asarray(prob, np.float32)[y, x])
    return dict(click_depth_px=round(float(dt[y, x]), 2), click_depth_max_px=round(float(dt.max()), 2),
                click_edge_dist_px=round(d_edge, 2), err_comp_px=int(comp.sum()),
                prev_prob_at_click=round(p, 4))


def observable_features(y, x, mask, prob, img, prev_click):
    """Per-click descriptors a real tool could compute (no ground truth): where the click is relative
    to the current mask, how unsure the model is around it, how busy the image is there, and how far
    it is from the previous click."""
    H, W = mask.shape
    edge = mask ^ ndi.binary_erosion(mask) if mask.any() else np.zeros_like(mask)
    d_edge = float(ndi.distance_transform_edt(~edge)[y, x]) if edge.any() else float(max(H, W))
    p = np.asarray(prob, np.float32)
    r = 7
    y0, y1, x0, x1 = max(0, y - r), min(H, y + r + 1), max(0, x - r), min(W, x + r + 1)
    pw = p[y0:y1, x0:x1]
    R = 15
    Y0, Y1, X0, X1 = max(0, y - R), min(H, y + R + 1), max(0, x - R), min(W, x + R + 1)
    g = np.asarray(img[Y0:Y1, X0:X1], np.float32).mean(axis=2) if img.ndim == 3 else np.asarray(img[Y0:Y1, X0:X1], np.float32)
    gy, gx = np.gradient(g)
    mw = mask[Y0:Y1, X0:X1]
    iw = np.asarray(img[Y0:Y1, X0:X1], np.float32).reshape(-1, 3) if img.ndim == 3 else g.reshape(-1, 1)
    contrast = (float(np.linalg.norm(iw[mw.ravel()].mean(0) - iw[~mw.ravel()].mean(0)))
                if 0 < mw.sum() < mw.size else -1.0)
    return dict(obs_inside_mask=int(mask[y, x]), obs_dist_mask_edge_px=round(d_edge, 2),
                obs_unc_local=round(float((0.5 - np.abs(pw - 0.5)).mean()), 4),
                obs_unc_frac_local=round(float(((pw > 0.1) & (pw < 0.9)).mean()), 4),
                obs_mask_frac=round(float(mask.mean()), 5),
                obs_grad_local=round(float(np.hypot(gy, gx).mean()), 3),
                obs_contrast_local=round(contrast, 3),
                obs_dist_prev_click_px=(round(float(np.hypot(y - prev_click[0], x - prev_click[1])), 2)
                                        if prev_click is not None else -1.0))


def error_box(pred, gt, T, ignore, margin):
    """Box a user would drag around the largest remaining error in T: its bounding box plus
    `margin` px on each side (y0, y1, x0, x1; end-exclusive)."""
    err = (pred != gt) & T & ~ignore
    if not err.any():
        err = T
    lab, _ = ndi.label(err, structure=np.ones((3, 3)))
    comp = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    ys, xs = np.nonzero(comp)
    H, W = gt.shape
    return (max(0, ys.min() - margin), min(H, ys.max() + margin + 1),
            max(0, xs.min() - margin), min(W, xs.max() + margin + 1))


_HUMAN = {}


def human_margins(path, device):
    """Per-side margins of real user boxes (BREPS user study, CC BY 4.0), relative to the tight
    box: columns top, bottom, left, right (+ = looser, - = cuts in). Boxes with IoU < 0.3 against
    the tight box (boxes around a different object) are left out."""
    key = (path, device)
    if key not in _HUMAN:
        import pandas as pd
        d = pd.read_csv(path)
        d = d[(d.device == device) & (d.iou >= 0.3)]
        _HUMAN[key] = d[["top", "bottom", "left", "right"]].to_numpy(float)
    return _HUMAN[key]


def case_rng(case, k, salt=""):
    import zlib
    key = f"{case.get('image_id')}|{case.get('condition')}|{case.get('target_mag')}|{k}|{salt}"
    return np.random.default_rng(zlib.crc32(key.encode()))


def make_box(args, pred_prev, gt, T, ignore, s, click, A, case, k):
    """Box for one action (y0, y1, x0, x1; end-exclusive) and how it was made.
    box-source error : around the largest remaining error, as in Paper 2; with --box-noise pc or
                       mobile each side gets a margin drawn from real users' boxes instead of the
                       fixed --box-margin (relative to the box size, so it can cut into the error).
    box-source stroke: drawn automatically from the user's own action, no extra gesture: the
                       stroke's bounding box (scribble), or a square around the click, grown by
                       --box-rel-margin x the longer side."""
    H, W = gt.shape
    src = getattr(args, "box_source", "error")
    if src == "stroke":
        if s is not None:
            ys, xs = np.nonzero(s["mask"])
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        else:
            half = max(5, int(round(args.click_box * np.sqrt(A))))
            y0, y1, x0, x1 = click[0] - half, click[0] + half + 1, click[1] - half, click[1] + half + 1
        g = int(round(args.box_rel_margin * max(y1 - y0, x1 - x0)))
        y0, y1, x0, x1 = y0 - g, y1 + g, x0 - g, x1 + g
    else:
        noise = getattr(args, "box_noise", "none")
        if noise == "none":
            y0, y1, x0, x1 = error_box(pred_prev, gt, T, ignore, args.box_margin)
        else:
            y0, y1, x0, x1 = error_box(pred_prev, gt, T, ignore, 0)
            m = human_margins(args.human_boxes, "pc" if noise == "pc" else "mobile")
            t, b, l, r = m[case_rng(case, k, "box").integers(len(m))]
            h, w = y1 - y0, x1 - x0
            y0, y1 = int(round(y0 - t * h)), int(round(y1 + b * h))
            x0, x1 = int(round(x0 - l * w)), int(round(x1 + r * w))
            if y1 - y0 < 2:
                y1 = y0 + 2
            if x1 - x0 < 2:
                x1 = x0 + 2
    return max(0, int(y0)), min(H, int(y1)), max(0, int(x0)), min(W, int(x1))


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
    inter = getattr(args, "interaction", "click")
    scrib = inter in ("scribble", "boxscribble")
    boxed = inter in ("boxclick", "boxscribble")
    pred_prev = M0.copy()
    if scrib:
        from scribble_sim import scribble, scribble_to_clicks, sloppy
        s = scribble(M0, gt, T, ignore)
        if args.stroke_noise > 0:
            s = sloppy(s, args.stroke_noise, case_rng(case, 1, "stroke"))
    click = (case["click1_y"], case["click1_x"], case["click1_sign"] == "positive")
    prev = M0.astype(np.float32)
    policy = getattr(args, "click_policy", "deepest")
    feats = {}
    if not scrib:
        if policy != "deepest":       # deepest keeps the generator's click 1, so Papers 1-2 are reproduced exactly
            click, feats = choose_click(policy, M0, gt, T, ignore, prev, case_rng(case, 1, "click"))
        else:
            _, feats = choose_click("deepest", M0, gt, T, ignore, prev, None)
            if feats is not None:
                dtc = ndi.distance_transform_edt(np.pad(T & (M0 != gt) & ~ignore, 1))[1:-1, 1:-1]
                feats = {**feats, "click_depth_px": round(float(dtc[click[0], click[1]]), 2)}
        feats = feats or {}
    T_scored = (T & ~ignore).sum()
    for k in range(1, args.max_clicks + 1):
        extra = {}
        if scrib:
            # one action = one scribble, given to the model as a chain of clicks along its path
            pts = scribble_to_clicks(s, spacing=args.scribble_spacing, max_clicks=args.scribble_max_points)
            if getattr(model, "native_scribbles", False):
                model.add_scribble(s["mask"], s["positive"])     # the model reads the stroke itself
            else:
                for c in pts:
                    model.add_click(*c)
            clicks.extend(pts)
            click = pts[len(pts) // 2]
            extra = dict(scribble_len_px=s["length"], scribble_points=len(pts),
                         scribble_px=int(s["mask"].sum()))
        else:
            extra = observable_features(int(click[0]), int(click[1]), pred_prev > 0.5 if pred_prev.dtype != bool else pred_prev,
                                        prev, img, clicks[-1] if clicks else None)
            model.add_click(*click)
            clicks.append(click)
        prob = model.predict(prev)
        if boxed:
            # box + click: the user drags a box around the error first; nothing outside it may change
            by0, by1, bx0, bx1 = make_box(args, pred_prev, gt, T, ignore, s if scrib else None, click, A, case, k)
            err_now = (pred_prev != gt) & T & ~ignore
            inbox = np.zeros_like(err_now); inbox[by0:by1, bx0:bx1] = True
            extra["err_outside_box"] = round(float((err_now & ~inbox).sum() / max(1, err_now.sum())), 4)
            kept = np.asarray(prev, dtype=np.float32).copy()
            kept[by0:by1, bx0:bx1] = np.asarray(prob, dtype=np.float32)[by0:by1, bx0:bx1]
            prob = kept
            extra.update(box_y0=by0, box_y1=by1, box_x0=bx0, box_x1=bx1,
                         box_area_rel=round((by1 - by0) * (bx1 - bx0) / A, 5))
        pred = prob > PROB_THRESH
        m = metrics(pred, gt, M0, T, ignore, near_T, A, prev > PROB_THRESH)
        rows.append(dict(click=k, click_y=click[0], click_x=click[1],
                         click_sign="positive" if click[2] else "negative",
                         click_policy=policy if not scrib else "", **feats, **extra, **m))
        preds.append((k, pred))
        pred_prev = pred
        prev = np.asarray(prob, dtype=np.float32)   # RITM's own probability map, as in its native loop
        if args.stop_frac > 0 and m["T_err_px"] <= args.stop_frac * T_scored:
            break
        if scrib:
            s = scribble(pred, gt, T, ignore)
            if s is None:
                break
            if args.stroke_noise > 0:
                s = sloppy(s, args.stroke_noise, case_rng(case, k + 1, "stroke"))
            continue
        click, feats = choose_click(policy, pred, gt, T, ignore, prev, case_rng(case, k + 1, "click"))
        if click is None:
            break
        feats = feats or {}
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
    ap.add_argument("--model", choices=["ritm", "focalclick", "scribbleprompt", "segnext"], default="ritm",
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
    ap.add_argument("--max-clicks", type=int, default=5, help="maximum actions (clicks or scribbles)")
    ap.add_argument("--interaction", choices=["click", "scribble", "boxclick", "boxscribble"], default="click",
                    help="main mode: click (Paper 1); scribble (Paper 2; needs scribble_sim.py next to "
                         "this script; not FocalClick); boxclick (Paper 2: a box around the error, then "
                         "the same click as click mode; pixels outside the box are kept); boxscribble (box, then a "
                         "scribble inside it)")
    ap.add_argument("--segnext-root", default=r"D:\IIS\SegNext\segnext",
                    help="segnext: folder that holds SegNext's isegm package")
    ap.add_argument("--fp16", action="store_true", help="segnext: half precision on the GPU (faster, less memory)")
    ap.add_argument("--scribble-radius", type=int, default=5,
                    help="segnext: stroke half-width in px at 1024x1024 (= its click-disk radius)")
    ap.add_argument("--box-margin", type=int, default=10, help="boxclick: px added around the error's bounding box")
    ap.add_argument("--box-source", choices=["error", "stroke"], default="error",
                    help="box around the true error (Paper 2) or drawn automatically from the stroke / click (Paper 4)")
    ap.add_argument("--box-noise", choices=["none", "pc", "mobile"], default="none",
                    help="error boxes: per-side margins drawn from real users' boxes (BREPS user study)")
    ap.add_argument("--human-boxes", default="breps_box_stats.csv", help="per-side margins of real boxes")
    ap.add_argument("--box-rel-margin", type=float, default=0.25,
                    help="stroke boxes: margin as a share of the box's longer side")
    ap.add_argument("--click-box", type=float, default=0.15,
                    help="stroke boxes for clicks: half-side as a share of sqrt(object area)")
    ap.add_argument("--stroke-noise", type=float, default=0.0,
                    help="sloppy strokes: 0 = careful (Paper 2), 0.5 = moderate, 1 = strong")
    ap.add_argument("--scribble-spacing", type=int, default=10, help="px between dense clicks along a scribble")
    ap.add_argument("--scribble-max-points", type=int, default=40, help="max dense clicks per scribble (40 x 10 px covers the longest GrabCut scribble, 352 px)")
    ap.add_argument("--stop-frac", type=float, default=0.05,
                    help="stop when remaining error in T <= this fraction of T (0 = always run all clicks)")
    ap.add_argument("--margin", type=int, default=5, help="px around T excluded in N_damage_far")
    ap.add_argument("--device", default="auto", help="auto, cpu, or cuda:0")
    ap.add_argument("--only", nargs="*", help="only these image ids")
    ap.add_argument("--conditions", nargs="*", help="only these conditions, e.g. FN FP")
    ap.add_argument("--limit", type=int, help="first N images only")
    ap.add_argument("--qa", action="store_true", help="save QA strips (main mode)")
    ap.add_argument("--no-masks", action="store_true", help="do not save predicted masks")
    ap.add_argument("--click-policy", choices=CLICK_POLICIES, default="deepest",
                    help="where the simulated user clicks inside the largest remaining error (click mode); "
                         "deepest = Papers 1-2")
    ap.add_argument("--no-cython", action="store_true",
                    help="ritm: use the exact numpy click maps instead of RITM's Cython ones (no compiler needed, e.g. Kaggle)")
    ap.add_argument("--resume", action="store_true",
                    help="skip images already in <out>/results_partial.csv (for runs that may be cut off, e.g. Kaggle)")
    ap.add_argument("--mock", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.interaction in ("scribble", "boxscribble") and args.model == "focalclick":
        raise SystemExit("Scribbles with FocalClick are not supported yet: its focus crop follows the "
                         "last click only, so a scribble would be refined around one end of it.")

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
        if args.model == "scribbleprompt":
            model = ScribblePromptModel(args.device)
        elif args.model == "segnext":
            model = SegNext(args.checkpoint, args.device, args.segnext_root, args.fp16, args.scribble_radius)
            print(f"SegNext loaded on {model.device_name} (mmcv: {model.mmcv}, fp16: {model.fp16}, "
                  f"disk prompts: {model.use_disks})")
        elif args.model == "focalclick":
            model = FocalClick(args.checkpoint, args.device, args.zoom == "on", args.flip == "on", args.focal_merge)
        else:
            if args.no_cython:
                import sys, types
                stub = types.ModuleType("isegm.utils.cython")
                stub.get_dist_maps = safe_dist_maps          # same distances, computed in numpy
                sys.modules["isegm.utils.cython"] = stub
            model = RITM(args.checkpoint, args.device, args.zoom == "on", args.flip == "on")
        if not model.with_prev_mask:
            print("WARNING: this checkpoint has no previous-mask input; M0 will be ignored. "
                  "Use an *_itermask checkpoint.")

    zoom_params = None
    if not args.mock and getattr(getattr(model, "predictor", None), "zoom_in", None) is not None:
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
    partial = out / "results_partial.csv"
    done_ids, part_fields = set(), None
    if args.resume and partial.exists():
        with open(partial, newline="") as f:
            rd = csv.DictReader(f)
            part_fields = rd.fieldnames
            done_ids = {r["image_id"] for r in rd}
        print(f"resume: {len(done_ids)} images already done, skipped")
    elif partial.exists():
        partial.unlink()
    for image_id in ids:
        if image_id in done_ids:
            continue
        n_before = len(rows_out)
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
                            zoom=args.zoom, flip=args.flip, model=args.model, interaction=args.interaction,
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
        new_rows = rows_out[n_before:]
        if new_rows:                               # save after every image, so a cut-off run loses at most one image
            if part_fields is None:
                part_fields = list(dict.fromkeys(k for r in new_rows for k in r))
            first = not partial.exists()
            with open(partial, "a", newline="") as f:
                w = csv.DictWriter(f, part_fields, extrasaction="ignore")
                if first:
                    w.writeheader()
                w.writerows(new_rows)
        print(f"{image_id}: done ({n_done} cases, {time.time() - t0:.0f}s)", flush=True)

    if partial.exists():
        with open(partial, newline="") as f:
            all_rows = list(csv.DictReader(f))
        with open(out / "results.csv", "w", newline="") as f:
            w = csv.DictWriter(f, part_fields)
            w.writeheader()
            w.writerows(all_rows)
        print(f"\nSaved {len(all_rows)} rows ({len(rows_out)} new in this session) to {out / 'results.csv'}")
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
