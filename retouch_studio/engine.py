"""Retouch Studio engine - parameterized local AI retouching pipeline.

Stages (all local, ONNX Runtime on CPU):
  Pass A: face detection (RetinaFace ONNX) + blemish heal (ABPN local nets)
  Pass B: skin smoothing (ABPN blend-layer UNet) + micro dodge & burn
          + skin-tone shift (masked by the ABPN skin mask)

Models are loaded per pass and released between passes, so peak RAM stays
around one pass (~1.5-2 GB) instead of all five models at once.

Whitening is intentionally NOT exposed (it lightens skin).
"""

from __future__ import annotations

import gc
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from .onnx_skin_retouching.runtime import ModelLoadError, OrtModel, choose_providers
import retouch_studio.onnx_skin_retouching.runtime as rt
from .onnx_skin_retouching.utils import (
    get_crop_bbox,
    get_roi_without_padding,
    hwc_uint8_to_nchw_normalized,
    resize_on_long_side,
)

# No resolution cap: every model resizes its own input internally, and face
# retouching runs on per-face ROIs, so full-resolution files are processed
# natively. Untouched pixels are copied through bit-identical.

# Skin-tone swatches (OpenCV 8-bit LAB targets), deep -> fair.
SKIN_TONE_SWATCHES = [
    ("غامق", (105, 142, 145)),
    ("قمحي غامق", (130, 141, 148)),
    ("قمحي", (150, 139, 149)),
    ("متوسط", (168, 137, 149)),
    ("فاتح", (188, 135, 148)),
    ("فاتح جدا", (205, 133, 146)),
]


@dataclass
class Settings:
    smoothing: float = 0.7      # 0..1 retouch blend strength
    heal: float = 0.5           # 0..1 blemish heal blend (0 = off)
    dnb: float = 0.35           # 0..1 micro dodge & burn strength (0 = off)
    skin_tone: float = 0.0      # 0..1 skin-tone shift strength (0 = off)
    skin_tone_index: int = 2    # index into SKIN_TONE_SWATCHES
    skin_texture: float = 0.30  # 0..1 pore/texture restoration (0 = off)



# MediaPipe face-oval contour (Apache-2.0 model, already shipped for reshape).
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365,
             379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93,
             234, 127, 162, 21, 54, 103, 67, 109]

class Engine:
    def __init__(self, model_dir: os.PathLike | str, providers=None):
        self.model_dir = Path(model_dir)
        self.providers = choose_providers(providers)
        self.face_detector_model: Optional[OrtModel] = None
        self.local_detection_model: Optional[OrtModel] = None
        self.local_inpainting_model: Optional[OrtModel] = None
        self.generator_model: Optional[OrtModel] = None
        self.skin_mask_model: Optional[OrtModel] = None
        self.skipped: list[str] = []  # stages skipped because a model would not load
        self._helper = self._make_helper()
        self._landmarker = None

    # ---- model lifecycle ---------------------------------------------------

    def _make_helper(self):
        h = rt.SkinRetoucher.__new__(rt.SkinRetoucher)
        h.model_dir = self.model_dir
        h.providers = self.providers
        h.retouch_degree = 0.7
        h.whitening_degree = 0.0
        h.enable_local = True
        h.min_face_score = 0.5
        h.input_size = 512
        h.patch_size = 512
        h.skin_mask_long_side = 800
        h.face_detector_long_side = 1024
        h.face_nms_threshold = 0.4
        h.diffuse_mask = rt.gen_diffuse_mask()
        return h

    def _load(self, attr: str, filename: str) -> OrtModel:
        model = getattr(self, attr)
        if model is None:
            model = OrtModel(self.model_dir / filename, self.providers)
            setattr(self, attr, model)
        return model

    def _release(self, *attrs: str):
        for attr in attrs:
            model = getattr(self, attr, None)
            if model is not None and hasattr(model, "close"):
                try:
                    model.close()
                except Exception:
                    pass
            setattr(self, attr, None)
        # The helper holds its own references to the sessions; without this the
        # released models stay alive and the next load runs out of memory.
        self._sync_helper()
        gc.collect()

    def release_all(self):
        """Drop every loaded model. Batch calls keep sessions alive across
        photos with keep_loaded=True and release them here once at the end."""
        self._release("face_detector_model", "local_detection_model",
                      "local_inpainting_model", "generator_model", "skin_mask_model")

    def _sync_helper(self):
        h = self._helper
        h.face_detector_model = self.face_detector_model
        h.local_detection_model = self.local_detection_model
        h.local_inpainting_model = self.local_inpainting_model
        h.generator_model = self.generator_model
        h.skin_mask_model = self.skin_mask_model

    # ---- stage helpers -----------------------------------------------------

    # The detector crop is a square around the face centre. On a real portrait
    # that square stops above the chin and never reaches the jaw, the neck or a
    # beard, so the smoothing pass simply never sees them. Grow the box, mostly
    # downwards, before anything is processed.
    PAD_TOP = 0.04
    PAD_SIDE = 0.06
    PAD_BOTTOM = 0.22

    def _pad_boxes(self, boxes, rgb: np.ndarray):
        h, w = rgb.shape[:2]
        out = []
        for left, top, right, bottom in boxes:
            bw, bh = right - left, bottom - top
            out.append((
                max(0, int(left - bw * self.PAD_SIDE)),
                max(0, int(top - bh * self.PAD_TOP)),
                min(w, int(right + bw * self.PAD_SIDE)),
                min(h, int(bottom + bh * self.PAD_BOTTOM)),
            ))
        return out

    def _detect(self, rgb: np.ndarray):
        self._load("face_detector_model", "face_detector.onnx")
        self._sync_helper()
        faces = [d.as_dict() for d in self._helper._detect_faces(rgb)]
        return self._pad_boxes(get_crop_bbox(faces, min_score=0.5), rgb)

    def _landmarks(self, rgb: np.ndarray):
        """Face landmarks from the model the app already ships for reshape."""
        if self._landmarker is None:
            from .reshape import FaceWarper
            self._landmarker = FaceWarper(self.model_dir / "face_landmarker.task")
        return self._landmarker.landmarks(rgb)

    @staticmethod
    def _face_region(shape, pts) -> np.ndarray:
        """Skin area of one face: the oval minus lips and eyes.

        Landmarks are a parsing layer we already have, under a permissive
        licence, instead of a segmentation net trained on a research-only
        dataset. The oval reaches the chin, jaw and the top of the neck, which
        the detector crop does not.
        """
        h, w = shape[:2]
        m = np.zeros((h, w), dtype=np.float32)
        cv2.fillPoly(m, [np.round(pts[FACE_OVAL]).astype(np.int32)], 1.0)
        def cut(cx, cy, ax, ay):
            cv2.ellipse(m, (int(cx), int(cy)), (max(2, int(ax)), max(2, int(ay))), 0, 0, 360, 0.0, -1)
        lips_c = (pts[13] + pts[14]) * 0.5
        cut(lips_c[0], lips_c[1],
            float(np.linalg.norm(pts[61] - pts[291])) * 0.60,
            float(np.linalg.norm(pts[13] - pts[14])) * 2.0 + 4)
        for a, b in ((33, 133), (362, 263)):
            c = (pts[a] + pts[b]) * 0.5
            r = float(np.linalg.norm(pts[a] - pts[b])) * 0.45
            cut(c[0], c[1], r, r * 0.80)
        return cv2.GaussianBlur(m, (0, 0), 3)

    def _skin_mask_with_landmarks(self, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        try:
            sets = self._landmarks(rgb)
        except Exception:
            return mask
        if not sets:
            return mask
        bgr = rgb[:, :, ::-1]
        ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).astype(np.int16)
        cr, cb = ycc[..., 1], ycc[..., 2]
        skin = ((cr > 133) & (cr < 180) & (cb > 77) & (cb < 127)).astype(np.float32)
        grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hair = np.clip(np.abs(grey - cv2.GaussianBlur(grey, (0, 0), 2.0)) / 16.0, 0.0, 1.0)
        soft = cv2.GaussianBlur(skin * (1.0 - hair), (0, 0), 2.0)
        out = mask.copy()
        for pts in sets:
            region = self._face_region(mask.shape, pts)
            out = np.maximum(out, region * soft * 0.95)
        return out

    @staticmethod
    def _widen_lower_face(mask: np.ndarray, bgr: np.ndarray, boxes) -> np.ndarray:
        """Let the skin mask reach the chin and the skin under a beard.

        The colour mask scores beard and shadowed chin near zero, so dodge &
        burn, tone and texture skipped that whole area. Inside the lower part of
        each face box, add pixels that look like skin in YCrCb, and keep them out
        where the image has hair-like high frequency, so beard strands and
        stubble are never smoothed.
        """
        if not boxes:
            return mask
        ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).astype(np.int16)
        cr, cb = ycc[..., 1], ycc[..., 2]
        skin = ((cr > 133) & (cr < 180) & (cb > 77) & (cb < 127)).astype(np.float32)
        grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hair = np.clip(np.abs(grey - cv2.GaussianBlur(grey, (0, 0), 2.0)) / 16.0, 0.0, 1.0)
        soft_skin = cv2.GaussianBlur(skin * (1.0 - hair), (0, 0), 2.0)
        h, w = mask.shape[:2]
        band = np.zeros_like(mask)
        for left, top, right, bottom in boxes:
            y0 = max(0, int(top + 0.55 * (bottom - top)))
            band[y0:min(h, bottom), max(0, left):min(w, right)] = 1.0
        return np.maximum(mask, band * soft_skin * 0.85)

    def _heal_roi(self, roi_rgb: np.ndarray) -> np.ndarray:
        self._load("local_detection_model", "local_detection.onnx")
        self._load("local_inpainting_model", "local_inpainting.onnx")
        self._sync_helper()
        roi_nchw = hwc_uint8_to_nchw_normalized(roi_rgb)
        fixed = self._helper._retouch_local(roi_nchw)
        return np.clip(((fixed[0].transpose(1, 2, 0) + 1.0) / 2.0) * 255.0, 0, 255).astype(np.uint8)

    def _skin_mask(self, rgb: np.ndarray) -> np.ndarray:
        self._load("skin_mask_model", "model.onnx")
        small, _ = resize_on_long_side(rgb, 800)
        mask = self.skin_mask_model.run(small.astype(np.float32))[0]
        mask = np.squeeze(mask)
        if mask.ndim == 3:
            mask = mask[0] if mask.shape[0] < mask.shape[-1] else mask[..., 0]
        mask = cv2.resize(mask, (rgb.shape[1], rgb.shape[0]))
        mask = np.clip(mask, 0, 1).astype(np.float32)
        return cv2.GaussianBlur(mask, (0, 0), 3)

    @staticmethod
    def _dnb(bgr: np.ndarray, mask: np.ndarray, strength: float) -> np.ndarray:
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        L = lab[..., 0]
        h, w = L.shape
        # the band is low-frequency: compute it at reduced size for speed
        scale = min(1.0, 512.0 / max(h, w))
        if scale < 1.0:
            Ls = cv2.resize(L, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
            ms = cv2.resize(mask, (Ls.shape[1], Ls.shape[0]), interpolation=cv2.INTER_AREA)
        else:
            Ls, ms = L, mask
        b1 = cv2.GaussianBlur(Ls, (0, 0), 6)
        # edge-aware wide base: dark hair/background must not bleed into the
        # skin average, otherwise the band forms dark halos at the hairline
        b2 = cv2.bilateralFilter(Ls, 0, 12, 24)
        band = (b1 - b2) * ms
        # center the correction on the skin: facial skin is brighter than its
        # wider surround, so the raw band has a positive mean on the mask and
        # subtracting it would darken the whole face
        m_sum = float(ms.sum())
        if m_sum > 0:
            band = band - (float(band.sum()) / m_sum) * ms
        band = np.clip(band, -8.0, 8.0)
        if scale < 1.0:
            band = cv2.resize(band, (w, h), interpolation=cv2.INTER_LINEAR)
        lab[..., 0] = np.clip(L - strength * band, 0, 255)
        return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    @staticmethod
    def _restore_texture(bgr_out: np.ndarray, bgr_orig: np.ndarray,
                         mask: np.ndarray, amount: float) -> np.ndarray:
        """Put skin texture back where smoothing (or a soft source) left it out.

        Two sources of texture:
        1. Real detail. Fine L detail the original still has and the processed
           image lost is added back, so a sharp photo keeps its own pores
           instead of gaining invented ones. At amount 1 nothing the processing
           removed is left removed.
        2. Synthesised pores, only where the original itself has almost no fine
           detail (soft focus, low light, low quality). Sparse dark specks plus
           fine grain at pore scale, luminance weighted (pores read strongest in
           midtones, vanish in deep shadow and specular), broken up by a low
           frequency density map so it never looks like uniform film grain, and
           suppressed on edges so eyes, lips, nostrils and the hairline stay
           untouched.
        Colour (a/b) is never touched: colour noise is the tell that makes
        restored skin look fake.
        """
        if amount <= 0.01:
            return bgr_out
        lab_o = cv2.cvtColor(bgr_orig, cv2.COLOR_BGR2LAB)
        lab_n = cv2.cvtColor(bgr_out, cv2.COLOR_BGR2LAB)
        L_o = lab_o[..., 0].astype(np.float32)
        L_n = lab_n[..., 0].astype(np.float32)
        h, w = L_n.shape

        # 1. real fine detail the processing removed
        hf_o = L_o - cv2.GaussianBlur(L_o, (0, 0), 1.6)
        hf_n = L_n - cv2.GaussianBlur(L_n, (0, 0), 1.6)
        missing = np.clip(hf_o - hf_n, -12.0, 12.0)

        # 2. pores of our own, only where the source has no detail to keep
        energy = cv2.GaussianBlur(np.abs(hf_o), (0, 0), 6.0)
        deficit = np.clip(1.0 - energy / 3.0, 0.0, 1.0)

        # noise is generated at a workable size, then scaled back up: keeps peak
        # memory low on 24 MP files without changing the pore size much
        ws = min(1.0, 2200.0 / max(h, w))
        nh, nw = max(8, int(h * ws)), max(8, int(w * ws))
        rng = np.random.RandomState(7)
        specks = rng.randint(0, 256, (nh, nw), dtype=np.uint8).astype(np.float32) - 128.0
        specks = cv2.GaussianBlur(specks, (0, 0), 1.1)
        specks = np.clip(specks, 0, None)
        specks /= (float(specks.std()) or 1.0)
        specks = specks ** 1.25
        grain = rng.randint(0, 256, (nh, nw), dtype=np.uint8).astype(np.float32) - 128.0
        grain = cv2.GaussianBlur(grain, (0, 0), 0.6)
        grain /= (float(grain.std()) or 1.0)
        density = rng.randint(0, 256, (nh, nw), dtype=np.uint8).astype(np.float32) - 128.0
        density = cv2.GaussianBlur(density, (0, 0), 30.0)
        density /= (float(np.abs(density).mean()) + 1e-6)
        pores = (specks + grain * 0.45) * (0.7 + 0.3 * np.clip(density, 0.0, 2.0) / 2.0) * 2.0
        if (nh, nw) != (h, w):
            pores = cv2.resize(pores, (w, h), interpolation=cv2.INTER_CUBIC)
        pores = np.clip(pores, -10.0, 10.0)

        # midtones show pores; deep shadow and specular highlights do not
        mid = np.clip(1.0 - ((L_n - 140.0) / 150.0) ** 2, 0.15, 1.0)
        # keep off feature edges (eyes, lips, nostrils, hairline)
        gx = cv2.Sobel(L_n, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(L_n, cv2.CV_32F, 0, 1, ksize=3)
        edge = np.clip(np.sqrt(gx * gx + gy * gy) / 60.0, 0.0, 1.0)
        guard = (1.0 - edge) ** 2

        m = np.clip((mask - 0.35) / 0.40, 0.0, 1.0) * guard * mid
        delta = amount * (missing + pores * deficit) * m
        # applied as an equal shift on B, G and R, so a pixel outside the skin
        # mask comes back byte-identical and the colour never drifts
        out = bgr_out.astype(np.float32) + delta[..., None]
        return np.clip(out, 0, 255).astype(np.uint8)

    @staticmethod
    def _skin_tone(bgr: np.ndarray, mask: np.ndarray, target_lab, strength: float) -> np.ndarray:
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        m = mask > 0.35
        if not np.any(m):
            return bgr
        cur_L = float(np.median(lab[..., 0][m]))
        cur_a = float(np.median(lab[..., 1][m]))
        cur_b = float(np.median(lab[..., 2][m]))
        tL, ta, tb = [float(v) for v in target_lab]
        dL = np.clip(tL - cur_L, -18.0, 18.0)
        da = np.clip(ta - cur_a, -10.0, 10.0)
        db = np.clip(tb - cur_b, -10.0, 10.0)
        k = strength * 0.6
        lab[..., 0] += dL * k * mask
        lab[..., 1] += da * k * mask
        lab[..., 2] += db * k * mask
        lab = np.clip(lab, 0, 255)
        return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    # ---- main entries ------------------------------------------------------

    def process(self, bgr: np.ndarray, s: Settings,
                progress: Optional[Callable[[str], None]] = None,
                keep_loaded: bool = False) -> np.ndarray:
        return self.process_batch([bgr], s, progress=progress, keep_loaded=keep_loaded)[0]

    def process_batch(self, images, s: Settings,
                      progress: Optional[Callable[[str], None]] = None,
                      keep_loaded: bool = False) -> list:
        def note(msg):
            if progress:
                progress(msg)

        rgbs = [im[:, :, ::-1].copy() for im in images]
        self.skipped = []

        note("كشف الوجوه")
        rois_per_image: list = [[] for _ in rgbs]
        try:
            for rgb, rois in zip(rgbs, rois_per_image):
                for bbox in self._detect(rgb):
                    try:
                        roi, _, tblr = get_roi_without_padding(rgb, bbox)
                    except ValueError:
                        continue
                    rois.append((roi, tblr))
        except ModelLoadError:
            self.skipped.append("كشف الوجوه")
            rois_per_image = [[] for _ in rgbs]
        if not keep_loaded:
            self._release("face_detector_model")

        if s.heal > 0.01 and any(rois_per_image):
            note("إزالة الحبوب")
            try:
                for rois in rois_per_image:
                    for i, (roi, tblr) in enumerate(rois):
                        healed = self._heal_roi(roi)
                        rois[i] = (cv2.addWeighted(roi, 1.0 - s.heal, healed, s.heal, 0), tblr)
            except ModelLoadError:
                self.skipped.append("إزالة الحبوب")
            if not keep_loaded:
                self._release("local_detection_model", "local_inpainting_model")

        if s.smoothing > 0.01 and any(rois_per_image):
            note("تنعيم البشرة")
            try:
                self._load("generator_model", "retouch_generator.onnx")
                self._sync_helper()
                for rois in rois_per_image:
                    for i, (roi, tblr) in enumerate(rois):
                        rois[i] = (self._smooth_with_loaded(roi, s.smoothing), tblr)
            except ModelLoadError:
                self.skipped.append("تنعيم البشرة")
            if not keep_loaded:
                self._release("generator_model")

        outs = []
        for rgb, rois in zip(rgbs, rois_per_image):
            out = rgb.copy()
            for roi, (t, b, l, r) in rois:
                out[t:b, l:r] = roi
            outs.append(out[:, :, ::-1].copy())

        if s.dnb > 0.01 or s.skin_tone > 0.01 or s.skin_texture > 0.01:
            note("اللمسات الأخيرة")
            idx = max(0, min(s.skin_tone_index, len(SKIN_TONE_SWATCHES) - 1))
            try:
                for i, (rgb, bgr_out) in enumerate(zip(rgbs, outs)):
                    mask = self._skin_mask(rgb)
                    mask = self._skin_mask_with_landmarks(rgb, mask)
                    face_boxes = [tblr for _, tblr in rois_per_image[i]]
                    mask = self._widen_lower_face(
                        mask, rgb[:, :, ::-1],
                        [(l, t, r, b) for (t, b, l, r) in face_boxes])
                    if s.dnb > 0.01:
                        bgr_out = self._dnb(bgr_out, mask, s.dnb)
                    if s.skin_tone > 0.01:
                        bgr_out = self._skin_tone(bgr_out, mask, SKIN_TONE_SWATCHES[idx][1], s.skin_tone)
                    if s.skin_texture > 0.01:
                        bgr_out = self._restore_texture(bgr_out, rgb[:, :, ::-1], mask, s.skin_texture)
                    outs[i] = bgr_out
            except ModelLoadError:
                self.skipped.append("اللمسات الأخيرة")
        if not keep_loaded:
            self._release("skin_mask_model", "face_detector_model")
        return outs

    def _smooth_with_loaded(self, roi_rgb: np.ndarray, degree: float) -> np.ndarray:
        h = self._helper
        roi_nchw = hwc_uint8_to_nchw_normalized(roi_rgb)
        _, _, roi_h, roi_w = roi_nchw.shape
        image = rt.resize_nchw(roi_nchw, (512, 512), interpolation=cv2.INTER_LINEAR)
        pred_mg = self.generator_model.run(image)[0]
        pred_mg = (pred_mg - 0.5) * degree + 0.5
        pred_mg = np.clip(pred_mg, 0.0, 1.0)
        pred_mg = rt.resize_nchw(pred_mg, (roi_h, roi_w), interpolation=cv2.INTER_LINEAR)
        pred_mg_hwc = pred_mg[0].transpose(1, 2, 0)
        if pred_mg_hwc.ndim == 2:
            pred_mg_hwc = pred_mg_hwc[..., None]
        pred_mg_hwc = rt.smooth_border_mg(h.diffuse_mask, pred_mg_hwc)
        image_hwc = rt.nchw_normalized_to_hwc01(roi_nchw)
        pred = (1.0 - 2.0 * pred_mg_hwc) * image_hwc * image_hwc + 2.0 * pred_mg_hwc * image_hwc
        pred_u8 = np.clip(pred * 255.0, 0, 255).astype(np.uint8)
        return self._preserve_tone_and_texture(roi_rgb, pred_u8)

    @staticmethod
    def _preserve_tone_and_texture(orig_rgb: np.ndarray, pred_rgb: np.ndarray) -> np.ndarray:
        """Keep the model's smoothing but restore the original tone and half the
        pore texture. The ABPN blend formula darkens wherever its blend map sits
        below 0.5, which reads as a dull mask on natural skin; and the raw model
        output removes all texture. Fix in LAB: force the low-frequency L to the
        original, blend the fine L detail halfway back, and take color (a/b)
        entirely from the original."""
        orig_lab = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        pred_lab = cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        oL, pL = orig_lab[..., 0], pred_lab[..., 0]
        sigma = max(orig_rgb.shape[0], orig_rgb.shape[1]) / 16.0
        low_o = cv2.GaussianBlur(oL, (0, 0), sigma)
        low_p = cv2.GaussianBlur(pL, (0, 0), sigma)
        new_L = pL + (low_o - low_p)
        hf_o = oL - cv2.GaussianBlur(oL, (0, 0), 2.0)
        hf_p = pL - cv2.GaussianBlur(pL, (0, 0), 2.0)
        new_L = new_L + np.clip(hf_o - hf_p, -8.0, 8.0) * 0.5
        out_lab = np.stack([np.clip(new_L, 0, 255), orig_lab[..., 1], orig_lab[..., 2]], axis=-1)
        return cv2.cvtColor(out_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)


def find_models_dir() -> Path:
    """models/ in the frozen bundle or next to the package (dev).

    PyInstaller 6 puts bundled data under ``_internal`` (``sys._MEIPASS``), not
    next to the exe, so check that first and fall back to the exe folder.
    """
    if getattr(sys, "frozen", False):
        bases = [Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)),
                 Path(sys.executable).parent]
        for base in bases:
            candidate = base / "models"
            if candidate.is_dir():
                return candidate
        return bases[0] / "models"
    return Path(__file__).resolve().parent.parent / "models"
