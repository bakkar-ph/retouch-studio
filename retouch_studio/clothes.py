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


def _face_hull(pts, shape, grow: float = 0.12):
    hull = cv2.convexHull(np.round(pts).astype(np.int32))
    h, w = shape[:2]
    m = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(m, hull, 255)
    k = max(3, int(round(grow * float(np.linalg.norm(pts[FACE_TOP] - pts[CHIN])))))
    m = cv2.dilate(m, np.ones((k, k), np.uint8))
    return m.astype(np.float32) / 255.0


def clothing_mask(bgr, pts, feather: float = 0.02):
    """1 where fabric is likely, 0 on skin, hair and the face."""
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
    dark = (lab[..., 0] < 48).astype(np.float32)
    dark = cv2.GaussianBlur(dark, (0, 0), 3.0)
    m = below * (1.0 - skin) * (1.0 - face) * (1.0 - dark)
    m = cv2.GaussianBlur(m, (0, 0), max(2.0, feather * face_h))
    return np.clip(m, 0, 1).astype(np.float32)


def smooth_clothes(bgr, pts, amount: float, mask=None):
    """amount 0..1: flatten the fine shading of fabric, keep the edges."""
    if amount <= 0:
        return bgr
    m = clothing_mask(bgr, pts) if mask is None else mask
    if m.max() <= 0:
        return bgr
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0]
    face_h = float(np.linalg.norm(pts[FACE_TOP] - pts[CHIN])) + 1e-6
    radius = max(5, int(round(0.028 * face_h)) | 1)
    smooth = cv2.bilateralFilter(L, radius, 80.0 * amount, radius * 2.0)
    # a strong edge is a seam, a stripe or a button: leave those pixels alone
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.clip(np.sqrt(gx * gx + gy * gy) / 140.0, 0, 1)
    keep = (1.0 - edge) * m * amount
    lab[..., 0] = L + (smooth - L) * keep
    fixed = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
    # composite through keep so every pixel outside the mask stays byte-identical
    return np.clip(bgr.astype(np.float32) + (fixed - bgr.astype(np.float32)) * keep[..., None],
                   0, 255).astype(np.uint8)


def candidate_amounts(n: int = 5, top: float = 1.0):
    return [round(top * (i + 1) / n, 3) for i in range(n)]
