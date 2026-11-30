"""Deblur and detail recovery: classical deconvolution, no learned weights.

Two kinds of blur are handled:

  * motion blur / camera shake: the point-spread function is a line. Its length
    and angle are estimated by trying a small grid of them on a downscaled crop
    and keeping the one whose deconvolution looks sharpest without ringing;
  * plain softness (out of focus, heavy compression, a low-quality phone): the
    point-spread function is a small disc.

The frame is deconvolved on the L channel only, so colour noise is not
amplified, and the result is blended back by ``amount`` (0..1) so the picker can
offer five strengths.

This is a real deconvolution, not a redraw: it recovers detail that is still in
the pixels. It cannot recover a face that is blurred beyond a few pixels of
motion, and it cannot invent missing content.
"""

from __future__ import annotations

import numpy as np
import cv2


def _line_psf(length: int, angle_deg: float) -> np.ndarray:
    size = max(3, int(length) | 1)
    psf = np.zeros((size, size), np.float32)
    c = size // 2
    half = length / 2.0
    rad = np.deg2rad(angle_deg)
    dx, dy = np.cos(rad) * half, np.sin(rad) * half
    cv2.line(psf, (int(round(c - dx)), int(round(c - dy))),
             (int(round(c + dx)), int(round(c + dy))), 1.0, 1, cv2.LINE_AA)
    s = psf.sum()
    return psf / s if s > 0 else psf


def _disc_psf(radius: int) -> np.ndarray:
    size = max(3, int(radius) * 2 + 1)
    psf = np.zeros((size, size), np.float32)
    cv2.circle(psf, (size // 2, size // 2), int(radius), 1.0, -1)
    s = psf.sum()
    return psf / s if s > 0 else psf


def _wiener(img: np.ndarray, psf: np.ndarray, K: float = 0.01) -> np.ndarray:
    """Wiener deconvolution of a single-channel float image."""
    h, w = img.shape
    ph, pw = h, w
    psf_p = np.zeros((ph, pw), np.float32)
    kh, kw = psf.shape
    psf_p[:kh, :kw] = psf
    psf_p = np.roll(psf_p, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    H = np.fft.rfft2(psf_p)
    G = np.fft.rfft2(img)
    out = np.fft.irfft2(np.conj(H) * G / (np.abs(H) ** 2 + K), s=(ph, pw))
    return out.astype(np.float32)


def _sharpness(img: np.ndarray) -> float:
    lap = cv2.Laplacian(img, cv2.CV_32F, ksize=3)
    return float(lap.var())


def _ringing(img: np.ndarray) -> float:
    """Cheap overshoot measure: energy in the top 0.5% of the histogram."""
    hi = np.percentile(img, 99.5)
    lo = np.percentile(img, 0.5)
    return float(((img > hi) | (img < lo)).mean())


def estimate_psf(gray: np.ndarray, quick: bool = True):
    """Best (psf, angle, length, kind) for this frame, from a centre crop."""
    h, w = gray.shape
    side = min(256, h, w)
    cy, cx = h // 2, w // 2
    crop = gray[cy - side // 2:cy + side // 2, cx - side // 2:cx + side // 2].astype(np.float32)
    if crop.std() < 3:
        return _disc_psf(2), None, None, "disc"
    angles = range(0, 180, 10) if quick else range(0, 180, 5)
    lengths = (5, 9, 13, 17, 21, 27) if quick else (3, 5, 7, 9, 11, 13, 17, 21, 27, 33)
    best = (-1.0, None, None)
    for angle in angles:
        for length in lengths:
            psf = _line_psf(length, angle)
            dec = _wiener(crop, psf, 0.02)
            score = _sharpness(dec) * (1.0 - 3.0 * _ringing(dec))
            if score > best[0]:
                best = (score, psf, (angle, length))
    # a disc is the fallback for plain softness: compare it against the best line
    disc = _disc_psf(2)
    dec = _wiener(crop, disc, 0.02)
    disc_score = _sharpness(dec) * (1.0 - 3.0 * _ringing(dec))
    if disc_score > best[0] or best[1] is None:
        return disc, None, None, "disc"
    angle, length = best[2]
    return best[1], angle, length, "line"


def deblur(bgr: np.ndarray, amount: float = 1.0, psf=None, K: float = 0.012,
           iterations: int = 1) -> np.ndarray:
    """Recover detail on the L channel and blend it back by ``amount``."""
    if amount <= 0:
        return bgr
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0] / 255.0
    if psf is None:
        psf, _, _, _ = estimate_psf(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    rec = L
    for _ in range(max(1, iterations)):
        rec = _wiener(rec, psf, K)
    # ringing control: never let a pixel go far past what was in the frame
    lo, hi = float(L.min()), float(L.max())
    rec = np.clip(rec, lo - 0.02, hi + 0.02)
    rec = np.clip(rec, 0.0, 1.0)
    # deconvolution amplifies noise; a light edge-preserving pass keeps it calm
    rec8 = (rec * 255.0).astype(np.float32)
    rec8 = cv2.bilateralFilter(rec8, 5, 12.0, 3.0)
    a = float(np.clip(amount, 0, 1))
    lab[..., 0] = L * 255.0 * (1.0 - a) + rec8 * a
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def candidate_amounts(n: int = 5, top: float = 1.0):
    return [round(top * (i + 1) / n, 3) for i in range(n)]
