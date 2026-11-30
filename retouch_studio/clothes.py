"""Clothes smoothing: take the fine wrinkles and creases out of fabric.

The mask is the part of the frame that is below the chin, outside the face and
not skin, feathered at its edges. Inside it the image is smoothed on the L
channel only, with a bilateral filter that leaves real edges (seams, stripes,
buttons, lapels) alone and only flattens the small high-frequency shading that
reads as a wrinkle. Colour is untouched, so fabric dye and patterns survive.

This is a smoothing, not a redraw: it cannot remove a fold that has its own
shadow structure, and it will not touch the face or the skin.
"""

from __future__ import annotations

import cv2
import numpy as np

CHIN = 152
FACE_TOP = 10
LEFT_CHEEK = 234
RIGHT_CHEEK = 454

_SEGMENTERS: dict[str, object] = {}
CLOTHES_CLASS = 4          # selfie_multiclass: 0 bg, 1 hair, 2 body-skin, 3 face-skin, 4 clothes, 5 other


def _segmenter(model_dir):
    """MediaPipe selfie-multiclass segmenter, or None when its model is absent.

    It labels clothes directly, which is far more reliable than guessing from
    skin colour and darkness: the guess also caught the background below the
    chin and a beard. The model is Apache-2.0, runs on the CPU in about 0.07 s
    at 2.5k pixels, and is only 16 MB.
    """
    if model_dir is None:
        return None
    from pathlib import Path as _P
    path = _P(model_dir) / "selfie_multiclass_256x256.tflite"
    key = str(path)
    if key in _SEGMENTERS:
        return _SEGMENTERS[key]
    seg = None
    if path.exists():
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import vision
            from mediapipe.tasks.python.core.base_options import BaseOptions
            seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
                base_options=BaseOptions(model_asset_path=str(path)),
                output_category_mask=False, output_confidence_masks=True,
                running_mode=vision.RunningMode.IMAGE))
            seg._mp = mp  # keep the module alive with the object
        except Exception:
            seg = None
    _SEGMENTERS[key] = seg
    return seg


def skin_confidence(bgr, model_dir):
    """Face-skin + body-skin confidence from the segmenter, or None."""
    seg = _segmenter(model_dir)
    if seg is None:
        return None
    import mediapipe as mp
    img = mp.Image(image_format=mp.ImageFormat.SRGB,
                   data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    res = seg.segment(img)
    if not res.confidence_masks or len(res.confidence_masks) < 4:
        return None
    out = None
    for idx in (2, 3):          # body-skin, face-skin
        conf = np.asarray(res.confidence_masks[idx].numpy_view())
        if conf.ndim == 3:
            conf = conf[..., 0]
        out = conf.astype(np.float32) if out is None else np.maximum(out, conf.astype(np.float32))
    return np.clip(out, 0, 1)


def clothes_confidence(bgr, model_dir):
    """Per-pixel clothes confidence from the segmenter, or None."""
    seg = _segmenter(model_dir)
    if seg is None:
        return None
    import mediapipe as mp
    img = mp.Image(image_format=mp.ImageFormat.SRGB,
                   data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    res = seg.segment(img)
    if not res.confidence_masks or len(res.confidence_masks) <= CLOTHES_CLASS:
        return None
    conf = np.asarray(res.confidence_masks[CLOTHES_CLASS].numpy_view())
    if conf.ndim == 3:
        conf = conf[..., 0]
    return np.clip(conf.astype(np.float32), 0, 1)


def _face_hull(pts, shape, grow: float = 0.12):
    hull = cv2.convexHull(np.round(pts).astype(np.int32))
    h, w = shape[:2]
    m = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(m, hull, 255)
    k = max(3, int(round(grow * float(np.linalg.norm(pts[FACE_TOP] - pts[CHIN])))))
    m = cv2.dilate(m, np.ones((k, k), np.uint8))
    return m.astype(np.float32) / 255.0


def clothing_mask(bgr, pts, feather: float = 0.02, model_dir=None):
    """1 where fabric is likely, 0 on skin, hair and the face.

    Uses the selfie-multiclass segmenter when its model is present (clothes are
    a labelled class), and falls back to the colour/darkness heuristic when it
    is not.
    """
    conf = clothes_confidence(bgr, model_dir)
    if conf is not None:
        face_h0 = float(np.linalg.norm(pts[FACE_TOP] - pts[CHIN])) + 1e-6
        m = conf.astype(np.float32)
        # never smooth the face, even if the segmenter puts a scarf or a collar
        # class there, and keep a small safety margin around it
        m = m * (1.0 - _face_hull(pts, bgr.shape, grow=0.06))
        m = cv2.GaussianBlur(m, (0, 0), max(2.0, feather * face_h0))
        return np.clip(m, 0, 1).astype(np.float32)

    h, w = bgr.shape[:2]
    # skin is judged against this face's own cheek colour, not a fixed range:
    # a warm scarf or a wooden wall falls inside the usual YCrCb box and would
    # otherwise be treated as skin and skipped
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    face_h0 = float(np.linalg.norm(pts[FACE_TOP] - pts[CHIN])) + 1e-6
    r = max(3, int(0.012 * face_h0))
    samples = []
    for idx in (50, 280, 116, 345, 205, 425):
        x, y = int(pts[idx][0]), int(pts[idx][1])
        patch = lab[max(0, y - r):y + r, max(0, x - r):x + r]
        if patch.size:
            samples.append(patch.reshape(-1, 3))
    if samples:
        ref = np.concatenate(samples).mean(axis=0)
        d = np.linalg.norm(lab - ref[None, None, :], axis=2)
        skin = np.clip((30.0 - d) / 12.0, 0, 1)
    else:
        skin = np.zeros(bgr.shape[:2], np.float32)
    skin = cv2.GaussianBlur(skin, (0, 0), 3.0)

    face = _face_hull(pts, bgr.shape)

    face_h = float(np.linalg.norm(pts[FACE_TOP] - pts[CHIN])) + 1e-6
    chin_y = float(pts[CHIN][1])
    ys = np.arange(h, dtype=np.float32)[:, None]
    below = np.clip((ys - (chin_y - 0.02 * face_h)) / (0.08 * face_h), 0, 1)

    # very dark pixels are hair or black fabric: smoothing hair looks wrong, so
    # they are left alone (this does mean black clothing is not smoothed)
    dark = (lab[..., 0] < 25).astype(np.float32)
    dark = cv2.GaussianBlur(dark, (0, 0), 3.0)

    # A beard sits below the chin, is often the same brightness as a shirt and
    # is not skin-coloured, so the tests above happily smoothed it (that is how
    # a beard close-up got reported as "clothes smoothing"). Two guards: a soft
    # band under the jaw that is never treated as fabric, and a hair-colour
    # model sampled from the scalp, which also catches long hair on the chest.
    face_w = float(np.linalg.norm(pts[LEFT_CHEEK] - pts[RIGHT_CHEEK])) + 1e-6
    cx = float(pts[CHIN][0])
    xs = np.arange(w, dtype=np.float32)[None, :]
    ys_f = np.arange(h, dtype=np.float32)[:, None]
    band_h = 0.17 * face_h
    under = np.clip(1.0 - (ys_f - (chin_y - 0.02 * face_h)) / band_h, 0, 1)
    across = np.exp(-((xs - cx) / (0.62 * face_w)) ** 2)
    beard_band = np.clip(under * across, 0, 1).astype(np.float32)
    beard_band = cv2.GaussianBlur(beard_band, (0, 0), 2.0)

    hair = np.zeros((h, w), np.float32)
    top = float(pts[FACE_TOP][1])
    refs = []
    for fx in (-0.28, -0.12, 0.12, 0.28):
        for fy in (0.06, 0.14, 0.22):
            x = int(cx + fx * face_w)
            y = int(top - fy * face_h)
            patch = lab[max(0, y - r):y + r, max(0, x - r):x + r]
            if patch.size and patch.shape[0] > 1 and patch.shape[1] > 1:
                refs.append(patch.reshape(-1, 3).mean(axis=0))
    if refs:
        for ref in refs:
            d = np.linalg.norm(lab - ref[None, None, :], axis=2)
            hair = np.maximum(hair, np.clip((26.0 - d) / 10.0, 0, 1))
        hair = cv2.GaussianBlur(hair, (0, 0), 2.5)

    m = below * (1.0 - skin) * (1.0 - face) * (1.0 - dark)
    m = m * (1.0 - 0.97 * beard_band) * (1.0 - 0.9 * hair)
    m = cv2.GaussianBlur(m, (0, 0), max(2.0, feather * face_h))
    return np.clip(m, 0, 1).astype(np.float32)


def smooth_clothes(bgr, pts, amount: float, mask=None, model_dir=None):
    """amount 0..1: flatten the fine shading of fabric, keep the edges."""
    if amount <= 0:
        return bgr
    m = clothing_mask(bgr, pts, model_dir=model_dir) if mask is None else mask
    if m.max() <= 0:
        return bgr
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0]
    face_h = float(np.linalg.norm(pts[FACE_TOP] - pts[CHIN])) + 1e-6
    radius = max(7, int(round(0.045 * face_h)) | 1)
    smooth = cv2.bilateralFilter(L, radius, 115.0 * amount, radius * 1.6)
    # a strong edge is a seam, a stripe or a button: leave those pixels alone
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.clip(np.sqrt(gx * gx + gy * gy) / 210.0, 0, 1)
    keep = (1.0 - edge) * m * amount
    lab[..., 0] = L + (smooth - L) * keep
    fixed = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
    # composite through keep so every pixel outside the mask stays byte-identical
    return np.clip(bgr.astype(np.float32) + (fixed - bgr.astype(np.float32)) * keep[..., None],
                   0, 255).astype(np.uint8)


def candidate_amounts(n: int = 5, top: float = 1.0):
    return [round(top * (i + 1) / n, 3) for i in range(n)]
