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

from dataclasses import dataclass

import cv2
import numpy as np  # noqa: F401  (kept for the mask helpers below)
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
    """Inner-lip area limited to teeth.

    Teeth are near-neutral in Lab: the a-channel stays low even when they are
    yellow (yellow lives on b), while gums and lips are clearly redder. Using
    a instead of saturation means stained or shadowed teeth are still picked
    up, and the gums are still left alone.
    """
    shape = bgr.shape
    lips = _mouth_opening(shape, pts)
    lab = _lab(bgr)
    a = lab[..., 1]
    val = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 2].astype(np.float32)
    not_gum = np.clip((146.0 - a) / 12.0, 0, 1)   # gums and lips sit well above 146
    lit = np.clip((val - 45.0) / 40.0, 0, 1)      # keep the dark mouth cavity out
    return np.clip(lips * not_gum * lit, 0, 1)


def whiten_teeth(bgr, pts, amount: float):
    """amount 0..1: pull yellow out of the teeth and lift them slightly."""
    m = teeth_mask(bgr, pts)
    if m.max() <= 0 or amount <= 0:
        return bgr
    lab = _lab(bgr)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    # saturating lift: dark or stained teeth get more, already-bright ones stop
    # short of pure white, so the top candidate never looks chalky
    L = L + np.clip(238.0 - L, 0, 26.0 * amount) * m
    b -= 14.0 * amount * m          # yellow sits on +b in Lab
    a -= 3.0 * amount * m           # a touch of red, keeps it natural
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
            ring = pts[idx]
            c = np.mean(ring, axis=0)
            # 468 and 473 are the iris centres; the rest sit on its rim. The
            # radius is the mean rim distance, so the disc covers the iris and
            # nothing else (max-distance * 1.35 drew a circle twice too big and
            # swallowed the whole sclera).
            rim = np.linalg.norm(ring - c, axis=1)
            rim = rim[rim > 1.0]
            r = max(2.0, float(rim.mean()) * 1.05 if rim.size else 4.0)
            cv2.circle(iris, (int(c[0]), int(c[1])), int(round(r)), 1.0, -1)
    iris = cv2.GaussianBlur(iris, (0, 0), 2.0)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[..., 1].astype(np.float32)
    val = hsv[..., 2].astype(np.float32)
    # soft weighting that still works on a shadowed eye: only the lash line and
    # the pupil (very dark) are pushed out, and the floor keeps the whites alive
    weight = np.clip((val - 40.0) / 60.0, 0, 1) * np.clip((160.0 - sat) / 90.0, 0, 1)
    m = np.clip(opening * (1.0 - iris) * np.maximum(weight, 0.25), 0, 1)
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
    a = a - np.clip((a - target), -10.0, 10.0) * amount * m
    L = L + np.clip(240.0 - L, 0, 20.0 * amount) * m
    b -= 6.0 * amount * m           # takes the yellow cast off the whites
    lab[..., 0] = np.clip(L, 0, 255)
    lab[..., 1] = np.clip(a, 0, 255)
    lab[..., 2] = np.clip(b, 0, 255)
    fixed = _back(lab, bgr)
    # composite only where the mask is: every other pixel stays byte-identical
    return (bgr.astype(np.float32) + (fixed.astype(np.float32) - bgr.astype(np.float32)) * m[..., None]).clip(0, 255).astype(np.uint8)


def candidate_amounts(n: int = 5, top: float = 1.0):
    """The five strengths offered for every defect fix."""
    return [round(top * (i + 1) / n, 3) for i in range(n)]


# --- what the GUI needs ----------------------------------------------------

MOUTH_BOX = INNER_LIP_UPPER + INNER_LIP_LOWER
EYES_BOX = LEFT_EYE + RIGHT_EYE
JAW_BOX = [234, 132, 172, 136, 150, 149, 176, 148, 377, 400, 378, 379, 365,
           397, 288, 361, 323, 454, 152]


@dataclass
class DefectChoice:
    """The strength picked for each defect fix. 0.0 means untouched."""

    teeth: float = 0.0
    eyes: float = 0.0
    chin: float = 0.0

    def active(self) -> bool:
        return self.teeth > 0 or self.eyes > 0 or self.chin > 0


def pick_main_face(faces):
    """The biggest face in the frame, so a background face never wins."""
    if not faces:
        return None

    def area(p):
        return float(np.ptp(p[:, 0]) * np.ptp(p[:, 1]))

    return max(faces, key=area)


def region_box(bgr, pts, kind: str, pad: float = 0.9):
    """Pixel box around the mouth or both eyes, padded and clipped to the frame.

    The box is widened to a usable aspect so the five candidates are judged on
    a readable crop, not a 20-pixel strip.
    """
    H, W = bgr.shape[:2]
    if kind == "chin":
        # the fold lives under the chin: a window from just above the jaw line
        # down into the neck, as wide as the jaw
        chin = pts[152]
        face_w = abs(float(pts[454][0] - pts[234][0]))
        face_h = float(np.linalg.norm(pts[10] - pts[152])) + 1e-6
        half_w = face_w * 0.42
        top = chin[1] - face_h * 0.18
        bottom = chin[1] + face_h * 0.45
        return (max(0, int(chin[0] - half_w)), max(0, int(top)),
                min(W, int(chin[0] + half_w)), min(H, int(bottom)))

    idx = {"teeth": MOUTH_BOX, "eyes": EYES_BOX}[kind]
    p = pts[idx]
    x0, y0 = p.min(axis=0)
    x1, y1 = p.max(axis=0)
    w = max(4.0, float(x1 - x0))
    h = max(4.0, float(y1 - y0))
    px, py = w * pad * 0.5, h * pad * 0.8
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    half_w = w / 2.0 + px
    half_h = max(h / 2.0 + py, half_w * 0.42)
    H, W = bgr.shape[:2]
    return (max(0, int(cx - half_w)), max(0, int(cy - half_h)),
            min(W, int(cx + half_w)), min(H, int(cy + half_h)))


def apply(bgr, pts, choice: "DefectChoice"):
    """Apply the chosen fixes in one pass over the same landmarks."""
    out = bgr
    if choice.teeth > 0:
        out = whiten_teeth(out, pts, choice.teeth)
    if choice.eyes > 0:
        out = clear_eye_whites(out, pts, choice.eyes)
    if choice.chin > 0:
        from .chin import lift_fold
        out = lift_fold(out, pts, choice.chin)
    return out
