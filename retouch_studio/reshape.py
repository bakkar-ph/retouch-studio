"""Reshape: subtle face warping from MediaPipe Face Mesh landmarks.

Each control is -100..100 (default 0), mapped to small capped displacements,
applied as a piecewise-affine warp over the landmark mesh. No generative
fill: hair lengthening is NOT possible this way and is not offered.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# --- MediaPipe Face Mesh landmark groups -----------------------------------
LEFT_EYE = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
RIGHT_EYE = [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249]
LEFT_BROW = [70, 63, 105, 66, 107]
RIGHT_BROW = [336, 296, 334, 293, 300]
CHIN_TIP = [152]
JAW = [172, 136, 150, 149, 176, 148, 377, 400, 378, 379, 365]
LEFT_EAR = [234, 93, 132, 58, 172]
RIGHT_EAR = [454, 323, 361, 288, 397]
FOREHEAD_TOP = [10, 151, 9]
NOSE_ALAE = [129, 358, 203, 423]   # nostril wings, left and right
NOSE_WINGS = [98, 327, 48, 278, 219, 439]  # where the wing meets the cheek
NOSE_TIP = [4, 1, 2]


@dataclass
class ReshapeSettings:
    forehead: int = 0   # + lengthens (brows down), - shortens (brows up)
    eyes: int = 0       # + enlarges, - narrows
    chin: int = 0       # + lengthens, - shortens
    ears: int = 0       # + wider, - narrower
    nose: int = 0       # + wider, - narrower

    def active(self) -> bool:
        return any(v != 0 for v in (self.forehead, self.eyes, self.chin, self.ears,
                                    self.nose))


class FaceWarper:
    def __init__(self, model_path: str | Path):
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision
        base = mpp.BaseOptions(model_asset_path=str(model_path))
        opts = vision.FaceLandmarkerOptions(base_options=base, num_faces=4, output_facial_transformation_matrixes=False)
        self.landmarker = vision.FaceLandmarker.create_from_options(opts)

    def landmarks(self, rgb: np.ndarray):
        import mediapipe as mp
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self.landmarker.detect(img)
        h, w = rgb.shape[:2]
        out = []
        for face in res.face_landmarks:
            pts = np.array([[lm.x * w, lm.y * h] for lm in face], dtype=np.float32)
            out.append(pts)
        return out

    @staticmethod
    def _displacements(pts: np.ndarray, s: ReshapeSettings) -> np.ndarray:
        """Sparse anchor displacements, diffused over all mesh points with a
        Gaussian falloff so the field stays smooth and never folds triangles."""
        face_h = float(np.linalg.norm(pts[10] - pts[152])) + 1e-6
        anchors, deltas, sigmas = [], [], []
        default_sigma = 0.35 * face_h

        def add(indices, delta, sigma=None):
            for idx in indices:
                anchors.append(pts[idx])
                deltas.append(delta(pts[idx]) if callable(delta) else np.asarray(delta, dtype=np.float32))
                sigmas.append(default_sigma if sigma is None else sigma)

        if s.forehead:
            dy = (s.forehead / 100.0) * 0.06 * face_h  # + moves brows down (longer forehead)
            add(LEFT_BROW + RIGHT_BROW, (0.0, dy))

        if s.eyes:
            k = (s.eyes / 100.0) * 0.16
            for ring in (LEFT_EYE, RIGHT_EYE):
                center = pts[ring].mean(axis=0)
                for idx in ring:
                    anchors.append(pts[idx])
                    deltas.append((pts[idx] - center) * k)

        if s.chin:
            dy = (s.chin / 100.0) * 0.07 * face_h
            add(CHIN_TIP, (0.0, dy))
            add(JAW, (0.0, dy * 0.45))

        if s.nose:
            # the nose axis is the midpoint between the two nostril wings; both
            # wings move along it, and the tip follows at a third of the amount
            # so the nose keeps its proportions instead of looking pinched
            cx = float((pts[NOSE_ALAE[0]][0] + pts[NOSE_ALAE[1]][0]) / 2.0)
            # the displacement field is a weighted average over nearby landmarks, which
            # dilutes an anchor to roughly a fifth of its own delta; 1.0 here lands
            # at about a 20% narrower (or wider) nose at the ends of the slider
            k = (s.nose / 100.0) * 1.0
            # a tight falloff: the nose moves, the eyes and cheeks stay put
            local = 0.085 * face_h
            for idx in NOSE_ALAE + NOSE_WINGS:
                add([idx], np.array([(pts[idx][0] - cx) * k, 0.0], dtype=np.float32), local)
            for idx in NOSE_TIP:
                add([idx], np.array([(pts[idx][0] - cx) * k * 0.33, 0.0], dtype=np.float32), local)
            # pin the eye corners and the cheeks so the big triangles that span
            # from the nose outward cannot drag the eyes along with it
            for idx in (33, 133, 362, 263, 50, 280, 116, 345):
                add([idx], np.array([0.0, 0.0], dtype=np.float32), local)

        if s.ears:
            k = (s.ears / 100.0) * 0.12
            for group in (LEFT_EAR, RIGHT_EAR):
                center = pts[group].mean(axis=0)
                for idx in group:
                    d = (pts[idx] - center) * k
                    anchors.append(pts[idx])
                    deltas.append(np.array([d[0], 0.0], dtype=np.float32))

        if not anchors:
            return np.zeros_like(pts)

        anchors = np.asarray(anchors, dtype=np.float32)      # (A,2)
        deltas = np.asarray(deltas, dtype=np.float32)        # (A,2)
        sig = np.asarray(sigmas, dtype=np.float32)           # (A,)
        d2 = ((pts[:, None, :] - anchors[None, :, :]) ** 2).sum(-1)   # (N,A)
        w = np.exp(-d2 / (2 * sig[None, :] * sig[None, :]))
        wsum = w.sum(1, keepdims=True)
        return (w @ deltas) / np.maximum(wsum, 1e-6) * (wsum / (wsum + 0.05))

    @staticmethod
    def _warp_piecewise_affine(img: np.ndarray, src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        rect = (0, 0, w, h)
        border = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1],
                           [w // 2, 0], [w // 2, h - 1], [0, h // 2], [w - 1, h // 2]], dtype=np.float32)
        # a landmark can sit exactly on, or just past, the frame edge; Subdiv2D
        # refuses those, so clamp everything into the rect first
        limit_hi = np.array([w - 1, h - 1], dtype=np.float32)
        all_src = np.clip(np.vstack([src_pts, border]), 0.0, limit_hi)
        all_dst = np.clip(np.vstack([dst_pts, border]), 0.0, limit_hi)

        subdiv = cv2.Subdiv2D(rect)
        for p in all_src:
            subdiv.insert((float(p[0]), float(p[1])))
        triangles = subdiv.getTriangleList().astype(np.float32)

        # nearest all_src index for every triangle vertex, vectorized
        tri_pts = triangles.reshape(-1, 3, 2)                                   # (T,3,2)
        d2 = ((tri_pts[:, :, None, :] - all_src[None, None, :, :]) ** 2).sum(-1)  # (T,3,N)
        nearest = d2.argmin(-1)                                                 # (T,3)

        out = img.copy().astype(np.float32)
        for tri, (i1, i2, i3) in zip(triangles, nearest):
            src_tri = np.float32([all_src[i1], all_src[i2], all_src[i3]])
            dst_tri = np.float32([all_dst[i1], all_dst[i2], all_dst[i3]])
            r1 = cv2.boundingRect(src_tri)
            r2 = cv2.boundingRect(dst_tri)
            if r1[2] < 2 or r1[3] < 2 or r2[2] < 2 or r2[3] < 2:
                continue
            tri1_c = np.float32([[p[0] - r1[0], p[1] - r1[1]] for p in src_tri])
            tri2_c = np.float32([[p[0] - r2[0], p[1] - r2[1]] for p in dst_tri])
            mask = np.zeros((r2[3], r2[2], 3), dtype=np.float32)
            cv2.fillConvexPoly(mask, np.int32(tri2_c), (1.0, 1.0, 1.0), 16, 0)
            img_crop = img[r1[1]:r1[1] + r1[3], r1[0]:r1[0] + r1[2]]
            if img_crop.size == 0:
                continue
            warp_mat = cv2.getAffineTransform(tri1_c, tri2_c)
            warped = cv2.warpAffine(img_crop, warp_mat, (r2[2], r2[3]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            patch = out[r2[1]:r2[1] + r2[3], r2[0]:r2[0] + r2[2]]
            out[r2[1]:r2[1] + r2[3], r2[0]:r2[0] + r2[2]] = patch * (1 - mask) + warped.astype(np.float32) * mask
        return np.clip(out, 0, 255).astype(np.uint8)

    def apply(self, bgr: np.ndarray, s: ReshapeSettings) -> np.ndarray:
        if not s.active():
            return bgr
        rgb = bgr[:, :, ::-1].copy()
        out = bgr.copy()
        for pts in self.landmarks(rgb):
            disp = self._displacements(pts, s)
            moved = pts + disp
            # piecewise affine maps original -> original sampled at displaced positions:
            # to move a feature by d, destination pixels sample from source - d.
            out = self._warp_piecewise_affine(out, pts, moved)
        return out
