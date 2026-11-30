"""Old-photo mode: take the fade, the tint and the dust out of a scan.

Classical restoration only - no generative model, so nothing is invented:

  * per-channel percentile stretch (the faded blacks and blown whites come back)
  * tint neutralisation for sepia and yellowed prints
  * dust and scratch removal on small specks, inpainted from their neighbours
  * a gentle S-curve for contrast and a light unsharp mask for detail

It will not invent detail that is not in the scan, and it will not colourise a
black-and-white photo - that needs a model, which is a separate decision.
"""

from __future__ import annotations

import cv2
import numpy as np


def _stretch(bgr, low: float = 0.5, high: float = 99.5):
    """Per-channel percentile stretch: the faded range goes back to full."""
    out = np.empty_like(bgr)
    for c in range(3):
        ch = bgr[..., c]
        lo, hi = np.percentile(ch, (low, high))
        if hi - lo < 8:            # a flat channel has nothing to stretch
            out[..., c] = ch
            continue
        out[..., c] = np.clip((ch.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    return out


def _neutralise_tint(bgr, strength: float = 1.0):
    """Pull the colour cast out using the print's own paper white.

    Fade and yellowing hit the lightest tones hardest, so the brightest tenth of
    the image is the best estimate of what should be neutral. Matching the whole
    image instead over-corrects and turns the shadows cold.
    """
    f = bgr.astype(np.float32)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sel = gray >= np.percentile(gray, 90)
    if sel.sum() < 50:
        return bgr
    means = f[sel].mean(axis=0) + 1e-6
    target = float(means.mean())
    gain = target / means
    gain = 1.0 + (gain - 1.0) * strength
    return np.clip(f * gain[None, None, :], 0, 255).astype(np.uint8)


def _is_monochrome(bgr) -> bool:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    a = lab[..., 1].astype(np.float32) - 128
    b = lab[..., 2].astype(np.float32) - 128
    return float(np.sqrt((a * a + b * b).mean())) < 6.0


def dust_mask(bgr, size: int = 5, threshold: float = 26.0):
    """Small bright or dark specks: what a median filter disagrees with."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    med = cv2.medianBlur(gray, size)
    diff = np.abs(gray.astype(np.float32) - med.astype(np.float32))
    mask = (diff > threshold).astype(np.uint8) * 255
    # a scratch is thin: drop blobs that are too big to be dust
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros_like(mask)
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        if area <= 220 and max(w, h) <= 26:
            keep[labels == i] = 255
    return cv2.dilate(keep, np.ones((3, 3), np.uint8), iterations=1)


def restore(bgr, amount: float = 1.0):
    """amount 0..1: how much of the whole restoration to apply."""
    if amount <= 0:
        return bgr
    out = _stretch(bgr, 0.5, 99.5)
    if not _is_monochrome(bgr):
        out = _neutralise_tint(out, 0.9)
    mask = dust_mask(out)
    if mask.any():
        out = cv2.inpaint(out, mask, 3, cv2.INPAINT_TELEA)
    # gentle S-curve on L only, so the colour balance stays put
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0] / 255.0
    curved = np.clip(L + amount * 0.55 * (L - 0.5) * (1.0 - np.abs(L - 0.5) * 1.1), 0, 1) * 255.0
    lab[..., 0] = np.clip(L * 255.0 + (curved - L * 255.0) * amount, 0, 255)
    out = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    blurred = cv2.GaussianBlur(out, (0, 0), 1.2)
    out = cv2.addWeighted(out, 1.0 + 0.45 * amount, blurred, -0.45 * amount, 0)
    return out


def candidate_amounts(n: int = 5, top: float = 1.0):
    return [round(top * (i + 1) / n, 3) for i in range(n)]
