"""Double chin: lift the fold under the jaw and take its shadow out.

A double chin reads as one because the skin under the jaw hangs low and sits in
shadow. This does two contained things, both limited to the band under the jaw:

  * a vertical remap that pulls that band up toward the jaw line (the fold
    rises, the jaw edge looks defined), feathered to zero at both ends;
  * a tonal lift inside the same band, because the shadow is half of what makes
    the fold look deep.

It does not move landmarks and never touches the background. It is not fat
removal: a real profile change is not recoverable from one photo.
"""

from __future__ import annotations

import cv2
import numpy as np

JAW_LINE = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 377,
            400, 378, 379, 365, 397, 288, 361, 323, 454]
CHIN = 152


def _face_height(pts) -> float:
    return float(np.linalg.norm(pts[10] - pts[152])) + 1e-6


def _jaw_profile(pts, width: int):
    """The jaw line's height for every column, plus where the jaw starts/ends."""
    jaw = np.round(pts[JAW_LINE]).astype(np.int32)
    xs = np.clip(jaw[:, 0], 0, width - 1)
    ys = jaw[:, 1].astype(np.float32)
    order = np.argsort(xs)
    xs, ys = xs[order], ys[order]
    # keep the lowest point per column, then interpolate across the gaps
    uniq, first = np.unique(xs, return_index=True)
    prof = np.interp(np.arange(width), uniq, ys[first]).astype(np.float32)
    return prof, int(xs.min()), int(xs.max())


def _band(bgr, pts, amount: float, depth_ratio: float = 0.22):
    """Feathered mask of the fold under the jaw, and the vertical shift."""
    h, w = bgr.shape[:2]
    face_h = _face_height(pts)
    depth = max(6.0, depth_ratio * face_h)
    prof, x0, x1 = _jaw_profile(pts, w)
    ys = np.arange(h, dtype=np.float32)[:, None]
    t = (ys - prof[None, :]) / depth
    inside = ((t > 0.0) & (t < 1.0)).astype(np.float32)

    # nothing outside the jaw span, and a soft edge so the band has no seam
    span = np.zeros(w, np.float32)
    span[max(0, x0):min(w, x1 + 1)] = 1.0
    span = cv2.GaussianBlur(span[None, :], (0, 0), max(2.0, 0.03 * face_h))[0]
    mask = inside * span[None, :]
    mask = cv2.GaussianBlur(mask, (0, 0), max(2.0, 0.02 * face_h))

    shift = (amount * 0.45 * depth) * np.power(np.clip(t, 0, 1), 1.5) * mask
    return mask.astype(np.float32), shift.astype(np.float32)


def lift_fold(bgr, pts, amount: float):
    """Pull the fold up and lighten it. amount 0..1."""
    if amount <= 0:
        return bgr
    h, w = bgr.shape[:2]
    mask, shift = _band(bgr, pts, amount)
    if mask.max() <= 0:
        return bgr
    grid_x = np.repeat(np.arange(w, dtype=np.float32)[None, :], h, axis=0)
    grid_y = np.arange(h, dtype=np.float32)[:, None] + shift
    moved = cv2.remap(bgr, grid_x, grid_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    m3 = mask[..., None]
    out = bgr.astype(np.float32) * (1 - m3) + moved.astype(np.float32) * m3

    # tonal lift: close the shadow gap inside the fold
    lab = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0]
    inside = mask > 0.45
    if inside.any():
        target = float(np.percentile(L[inside], 70))
        L = L + np.clip(target - L, 0, 12.0 * amount) * mask
        lab[..., 0] = np.clip(L, 0, 255)
        fixed = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
        out = out * (1 - m3) + fixed * m3
    return np.clip(out, 0, 255).astype(np.uint8)


def candidate_amounts(n: int = 5, top: float = 1.0):
    return [round(top * (i + 1) / n, 3) for i in range(n)]
