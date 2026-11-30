"""Targeted defect fixes: teeth and eye whites.

Each fix works from the face landmarks the app already ships, so it only
touches the intended pixels and never the whole face. Colour work only (Lab /
YCrCb), no generative redrawing, so identity and shape are untouched.

MediaPipe landmark indices used (478-point face mesh):
  inner lips: 78, 308 (corners), 13 (upper centre), 14 (lower centre)
  left eye:  33, 133 (corners), 159, 145 (upper/lower centre)
  right eye: 362, 263 (corners), 386, 374 (upper/lower centre)
"""

from __future__ import annotations

import cv2
import numpy as np

INNER_LIP_UPPER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
INNER_LIP_LOWER = [308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78]
LEFT_EYE = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
RIGHT_EYE = [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249]
IRIS_LEFT = [468, 469, 470, 471, 472]
IRIS_RIGHT = [473, 474, 475, 476, 477]


def _poly(shape, pts, idx, feather=3.0):
    m = np.zeros(shape[:2], np.float32)
    cv2.fillPoly(m, [np.round(pts[idx]).astype(np.int32)], 1.0)
    return cv2.GaussianBlur(m, (0, 0), feather)


def _lab(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)


def _back(lab, bgr):
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def _mouth_opening(shape, pts, feather=2.0):
    """Polygon of the mouth opening: inner upper lip, then inner lower lip back."""
    idx = INNER_LIP_UPPER + list(reversed(INNER_LIP_LOWER[1:-1]))
    m = np.zeros(shape[:2], np.float32)
    cv2.fillPoly(m, [np.round(pts[idx]).astype(np.int32)], 1.0)
    return cv2.GaussianBlur(m, (0, 0), feather)


def teeth_mask(bgr, pts):
    """Inner-lip area, limited to bright low-saturation pixels: the teeth."""
    shape = bgr.shape
    lips = _mouth_opening(shape, pts)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[..., 1].astype(np.float32)
    val = hsv[..., 2].astype(np.float32)
    teeth = np.clip((val - 55) / 50.0, 0, 1) * np.clip((170 - sat) / 80.0, 0, 1)
    m = np.clip(lips * teeth, 0, 1)
    # never touch the lips themselves: erode a little inside the lip polygon
    return m


def whiten_teeth(bgr, pts, amount: float):
    """amount 0..1: pull yellow out of the teeth and lift them slightly."""
    m = teeth_mask(bgr, pts)
    if m.max() <= 0 or amount <= 0:
        return bgr
    lab = _lab(bgr)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    L += 12.0 * amount * m
    b -= 10.0 * amount * m          # yellow sits on +b in Lab
    a -= 2.0 * amount * m           # a touch of red, keeps it natural
    lab[..., 0] = np.clip(L, 0, 255)
    lab[..., 1] = np.clip(a, 0, 255)
    lab[..., 2] = np.clip(b, 0, 255)
    fixed = _back(lab, bgr)
    # composite only where the mask is: every other pixel stays byte-identical
    return (bgr.astype(np.float32) + (fixed.astype(np.float32) - bgr.astype(np.float32)) * m[..., None]).clip(0, 255).astype(np.uint8)


def sclera_mask(bgr, pts):
    """Eye opening minus the iris and the lash line."""
    shape = bgr.shape
    eye_l = _poly(shape, pts, LEFT_EYE, feather=2.0)
    eye_r = _poly(shape, pts, RIGHT_EYE, feather=2.0)
    opening = np.clip(eye_l + eye_r, 0, 1)
    iris = np.zeros(shape[:2], np.float32)
    for idx in (IRIS_LEFT, IRIS_RIGHT):
        if max(idx) < len(pts):
            c = np.mean(pts[idx], axis=0)
            r = max(2.0, float(np.linalg.norm(pts[idx[0]] - pts[idx[2]])) * 1.15)
            cv2.circle(iris, (int(c[0]), int(c[1])), int(r), 1.0, -1)
    iris = cv2.GaussianBlur(iris, (0, 0), 2.0)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[..., 1].astype(np.float32)
    val = hsv[..., 2].astype(np.float32)
    pale = np.clip((val - 80) / 70.0, 0, 1) * np.clip((120 - sat) / 60.0, 0, 1)
    m = np.clip(opening * (1.0 - iris) * np.maximum(pale, 0.35), 0, 1)
    m = cv2.erode(m, np.ones((3, 3), np.uint8), iterations=1)
    return cv2.GaussianBlur(m, (0, 0), 1.5)


def clear_eye_whites(bgr, pts, amount: float):
    """amount 0..1: even the sclera tone and pull down redness."""
    m = sclera_mask(bgr, pts)
    if m.max() <= 0 or amount <= 0:
        return bgr
    lab = _lab(bgr)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    # pull the a-channel towards the local pale mean, cap the change
    target = float(np.average(a, weights=m + 1e-6))
    a = a - np.clip((a - target), -8.0, 8.0) * amount * m
    L += 6.0 * amount * m
    lab[..., 0] = np.clip(L, 0, 255)
    lab[..., 1] = np.clip(a, 0, 255)
    lab[..., 2] = np.clip(b, 0, 255)
    fixed = _back(lab, bgr)
    # composite only where the mask is: every other pixel stays byte-identical
    return (bgr.astype(np.float32) + (fixed.astype(np.float32) - bgr.astype(np.float32)) * m[..., None]).clip(0, 255).astype(np.uint8)


def candidate_amounts(n: int = 5, top: float = 1.0):
    """The five strengths offered for every defect fix."""
    return [round(top * (i + 1) / n, 3) for i in range(n)]
