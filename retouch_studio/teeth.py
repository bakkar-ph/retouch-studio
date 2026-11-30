"""Tooth reconstruction: even out the teeth and repair dark decay or chips.

Everything here is classical image processing on the pixels the app already
has. Nothing is generated: no tooth is invented and the mouth is never
redrawn. Two jobs, both scaled by ``amount`` 0..1 so the picker can offer five
strengths:

  * evening: measure each visible tooth, then draw the short ones out and pull
    the long ones in toward the median height of their own arch, anchored at
    the gum line so the teeth still meet the gum;
  * repair: find dark blobs inside a tooth (decay, a shadowed cavity, a chipped
    corner) and fill them from the surrounding tooth pixels, skipping the thin
    dark seams between neighbouring teeth so the teeth never fuse.

The upper and lower arches are handled separately: they are separated by the
dark line where the mouth closes, and a height that is even on the top row is
not even on the bottom one.
"""

from __future__ import annotations

import cv2
import numpy as np

from .defects import teeth_mask


def _band(mask: np.ndarray):
    """Bounding box of the mask, or None when there is nothing to work with."""
    ys, xs = np.nonzero(mask > 0.5)
    if xs.size < 40:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def split_arches(bgr: np.ndarray, mask: np.ndarray):
    """Split the tooth mask into (upper, lower) at the dark line between them."""
    box = _band(mask)
    if box is None:
        return None, None
    x0, y0, x1, y1 = box
    L = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    m = mask[y0:y1, x0:x1]
    cov = m.sum(axis=1)
    lit = (L[y0:y1, x0:x1] * m).sum(axis=1) / np.maximum(cov, 1e-3)
    lit = np.where(cov > 1.0, lit, 1e6)          # rows with no mask are no guide
    lo = int(0.25 * lit.size)
    hi = max(lo + 1, int(0.8 * lit.size))
    if hi <= lo:
        return None, None
    cut = y0 + lo + int(np.argmin(lit[lo:hi]))
    upper = mask.copy()
    upper[cut:, :] = 0.0
    lower = mask.copy()
    lower[:cut, :] = 0.0
    if (upper > 0.5).sum() < 40 or (lower > 0.5).sum() < 40:
        return mask, None                       # one arch only, e.g. a closed smile
    return upper, lower


def split_teeth(bgr: np.ndarray, mask: np.ndarray) -> list[tuple[int, int]]:
    """Column ranges, one per visible tooth, from the vertical edges in the teeth.

    Neighbouring teeth meet at a strong vertical edge (the seam plus the change
    in shading), so the sum of |dL/dx| down each column peaks at every tooth
    boundary. Coverage alone was too smooth to separate them: the mask is
    feathered and the seams are one or two pixels wide.
    """
    box = _band(mask)
    if box is None:
        return []
    x0, y0, x1, y1 = box
    sub = mask[y0:y1, x0:x1]
    if sub.shape[1] < 12:
        return []
    L = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)[y0:y1, x0:x1]
    edge = np.abs(cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3))
    # count an edge only where there is tooth on both sides of it
    near = np.maximum(sub, cv2.GaussianBlur(sub, (0, 0), 3.0))
    gx = (edge * near).sum(axis=0)
    gx = cv2.GaussianBlur(gx.reshape(1, -1), (0, 0), 1.0).ravel()
    if not np.any(gx > 0):
        return []
    med = float(np.median(gx))
    peak_min = max(med * 1.5, float(np.percentile(gx, 55)))
    min_gap = max(6, int(round(gx.size * 0.055)))
    peaks: list[int] = []
    for i in range(1, gx.size - 1):
        if gx[i] >= peak_min and gx[i] >= gx[i - 1] and gx[i] >= gx[i + 1]:
            if not peaks or i - peaks[-1] >= min_gap:
                peaks.append(i)
    edges = [0] + peaks + [gx.size]
    return [(x0 + a, x0 + b) for a, b in zip(edges[:-1], edges[1:]) if b - a >= min_gap]


def _tooth_rows(mask: np.ndarray, xa: int, xb: int):
    """Top and bottom row of the mask inside one column range."""
    sub = mask[:, xa:xb] > 0.5
    rows = np.nonzero(sub.any(axis=1))[0]
    if rows.size < 4:
        return None
    return int(rows.min()), int(rows.max()) + 1


def _even_arch(bgr: np.ndarray, mask: np.ndarray, upper: bool,
               amount: float) -> np.ndarray:
    """Even one arch's tooth heights toward its own median, anchored at the gum.

    The correction is applied as one smooth vertical displacement field over the
    whole arch, not as a separate warp per tooth: per-tooth rectangles left
    visible seams and hard edges where each tooth's box ended. Scale and anchor
    vary smoothly across the columns, so neighbouring teeth blend into each
    other and nothing outside the arch mask moves.
    """
    teeth = split_teeth(bgr, mask)
    if len(teeth) < 2:
        return bgr
    rows = [_tooth_rows(mask, a, b) for a, b in teeth]
    heights = np.array([r[1] - r[0] for r in rows if r is not None], np.float32)
    if heights.size < 2:
        return bgr
    target = float(np.median(heights))
    if target <= 0:
        return bgr

    box = _band(mask)
    if box is None:
        return bgr
    bx0, by0, bx1, by1 = box
    pad = 6
    bx0, by0 = max(0, bx0 - pad), max(0, by0 - pad)
    bx1, by1 = min(bgr.shape[1], bx1 + pad), min(bgr.shape[0], by1 + pad)
    cw = bx1 - bx0
    if cw < 4:
        return bgr

    scale_col = np.ones(cw, np.float32)
    anchor_col = np.full(cw, (by0 + by1) * 0.5, np.float32)
    filled = np.zeros(cw, bool)
    for (xa, xb), r in zip(teeth, rows):
        if r is None:
            continue
        ya, yb = r
        h = yb - ya
        if h < 8 or h > 2.2 * target:
            continue
        sc = float(np.clip(target / h, 0.82, 1.25))
        sc = 1.0 + (sc - 1.0) * float(np.clip(amount, 0, 1))
        a0, a1 = max(0, xa - bx0), min(cw, xb - bx0)
        if a1 <= a0:
            continue
        scale_col[a0:a1] = sc
        anchor_col[a0:a1] = ya if upper else yb
        filled[a0:a1] = True
    if not np.any(filled):
        return bgr
    # carry the last known value across the gaps between teeth, then smooth, so
    # the field has no steps at a tooth boundary
    idx = np.where(filled, np.arange(cw), -1)
    np.maximum.accumulate(idx, out=idx)
    first = int(idx[idx >= 0][0]) if np.any(idx >= 0) else 0
    idx[idx < 0] = first
    scale_col = scale_col[idx]
    anchor_col = anchor_col[idx]
    sigma = max(2.0, cw * 0.03)
    scale_col = cv2.GaussianBlur(scale_col.reshape(1, -1), (0, 0), sigma).ravel()
    anchor_col = cv2.GaussianBlur(anchor_col.reshape(1, -1), (0, 0), sigma).ravel()
    scale_col = np.clip(scale_col, 0.82, 1.25)

    crop = bgr[by0:by1, bx0:bx1]
    ch = by1 - by0
    yy = np.arange(ch, dtype=np.float32)[:, None] + by0
    yy = np.repeat(yy, cw, axis=1)
    dy = (anchor_col[None, :] - yy) * (1.0 / scale_col[None, :] - 1.0)
    mapx = np.tile(np.arange(cw, dtype=np.float32)[None, :], (ch, 1))
    mapy = (yy + dy) - by0
    warped = cv2.remap(crop, mapx, mapy.astype(np.float32), cv2.INTER_CUBIC,
                       borderMode=cv2.BORDER_REFLECT101)

    # the mask is soft, so a plain blur of it blends warped and original 50/50
    # inside the tooth and leaves a doubled edge; stretch it so the tooth core
    # is fully warped and only the border feathers
    w = np.clip((mask[by0:by1, bx0:bx1] - 0.2) / 0.55, 0, 1)
    weight = cv2.GaussianBlur(w, (0, 0), 1.6)
    weight = np.clip(weight, 0, 1)[..., None]
    out = bgr.astype(np.float32)
    out[by0:by1, bx0:bx1] += (warped.astype(np.float32)
                              - crop.astype(np.float32)) * weight
    return np.clip(out, 0, 255).astype(np.uint8)


def even_teeth(bgr: np.ndarray, pts, amount: float = 1.0) -> np.ndarray:
    """Even the heights of both arches."""
    if amount <= 0:
        return bgr
    mask = teeth_mask(bgr, pts)
    if mask.max() <= 0:
        return bgr
    upper, lower = split_arches(bgr, mask)
    out = bgr
    if upper is not None:
        out = _even_arch(out, upper, True, amount)
    if lower is not None:
        out = _even_arch(out, lower, False, amount)
    return out


def _dark_spots(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Blobs inside a tooth that are much darker than the tooth around them.

    The thin seams between neighbouring teeth are excluded by shape: a seam runs
    nearly the full height of the tooth, a cavity or a chip does not.
    """
    L = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    inside = mask > 0.5
    if not np.any(inside):
        return np.zeros(mask.shape, np.uint8)
    med = float(np.median(L[inside]))
    dark = ((L < med - 15.0) & inside).astype(np.uint8)
    if not np.any(dark):
        return dark
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    keep = np.zeros_like(dark)
    teeth = split_teeth(bgr, mask)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 12:
            continue
        tooth = None
        for xa, xb in teeth:
            if xa - 3 <= x <= xb + 3:
                r = _tooth_rows(mask, xa, xb)
                if r:
                    tooth = (xb - xa, r[1] - r[0])
                break
        if tooth is None:
            continue
        tw, th = tooth
        # a seam runs the full height of the tooth; a whole-tooth shadow fills
        # its width. Neither is a cavity, and inpainting either smears the smile.
        if h > 0.7 * th or w > 0.85 * tw:
            continue
        keep[labels == i] = 1
    return keep


def repair_teeth(bgr: np.ndarray, pts, amount: float = 1.0) -> np.ndarray:
    """Fill dark decay spots and chips from the surrounding tooth pixels."""
    if amount <= 0:
        return bgr
    mask = teeth_mask(bgr, pts)
    if mask.max() <= 0:
        return bgr
    spots = _dark_spots(bgr, mask)
    if not np.any(spots):
        return bgr
    grow = cv2.dilate(spots, np.ones((3, 3), np.uint8), iterations=1)
    filled = cv2.inpaint(bgr, grow, 4, cv2.INPAINT_TELEA)
    w = cv2.GaussianBlur(grow.astype(np.float32), (0, 0), 1.2) * mask
    w = np.clip(w * float(np.clip(amount, 0, 1)), 0, 1)[..., None]
    out = bgr.astype(np.float32) + (filled.astype(np.float32) - bgr.astype(np.float32)) * w
    return np.clip(out, 0, 255).astype(np.uint8)


def reconstruct(bgr: np.ndarray, pts, amount: float = 1.0) -> np.ndarray:
    """Repair dark spots first, then even the heights."""
    out = repair_teeth(bgr, pts, amount)
    return even_teeth(out, pts, amount)


def tooth_report(bgr: np.ndarray, pts) -> dict:
    """What the pipeline actually found, so the numbers can be checked."""
    mask = teeth_mask(bgr, pts)
    upper, lower = split_arches(bgr, mask)
    out = {"mask_pixels": int((mask > 0.5).sum()),
           "spot_pixels": int(_dark_spots(bgr, mask).sum())}
    for name, arch in (("upper", upper), ("lower", lower)):
        if arch is None:
            out[name] = None
            continue
        teeth = split_teeth(bgr, arch)
        rows = [_tooth_rows(arch, a, b) for a, b in teeth]
        out[name] = {
            "teeth": len(teeth),
            "widths": [b - a for a, b in teeth],
            "heights": [r[1] - r[0] for r in rows if r is not None],
        }
    return out
