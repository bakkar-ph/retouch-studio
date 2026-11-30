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
        """Displacement per landmark, from compact kernels around one feature.

        Each control only ever touches its own landmarks. The kernel is compact
        (a Gaussian whose sigma is a fraction of the face) and normalised so the
        anchor itself gets the full delta while everything outside the feature's
        neighbourhood decays to zero. The previous version diffused every anchor
        over a 0.35 face-height sigma, which moved the whole face: a forehead
        move dragged the eyes, nose, mouth and ears by 26-37 px.
        """
        face_h = float(np.linalg.norm(pts[10] - pts[152])) + 1e-6
        anchors, deltas, sigmas, anchor_idx = [], [], [], []

        def add(indices, delta, sigma):
            for idx in indices:
                anchors.append(pts[idx])
                deltas.append(delta(pts[idx]) if callable(delta) else np.asarray(delta, dtype=np.float32))
                sigmas.append(sigma)
                anchor_idx.append(idx)

        if s.forehead:
            dy = (s.forehead / 100.0) * 0.06 * face_h
            add(LEFT_BROW + RIGHT_BROW, (0.0, dy), 0.055 * face_h)

        if s.eyes:
            k = (s.eyes / 100.0) * 0.62
            for ring in (LEFT_EYE, RIGHT_EYE):
                center = pts[ring].mean(axis=0)
                for idx in ring:
                    anchors.append(pts[idx])
                    deltas.append((pts[idx] - center) * k)
                    sigmas.append(0.045 * face_h)
                    anchor_idx.append(idx)

        if s.chin:
            dy = (s.chin / 100.0) * 0.095 * face_h
            add(CHIN_TIP, (0.0, dy), 0.075 * face_h)
            add(JAW, (0.0, dy * 0.45), 0.06 * face_h)

        if s.nose:
            cx = float((pts[NOSE_ALAE[0]][0] + pts[NOSE_ALAE[1]][0]) / 2.0)
            k = (s.nose / 100.0) * 1.6
            local = 0.06 * face_h
            for idx in NOSE_ALAE + NOSE_WINGS:
                add([idx], np.array([(pts[idx][0] - cx) * k, 0.0], dtype=np.float32), local)
            for idx in NOSE_TIP:
                add([idx], np.array([(pts[idx][0] - cx) * k * 0.33, 0.0], dtype=np.float32), local)

        if s.ears:
            k = (s.ears / 100.0) * 0.35
            for group in (LEFT_EAR, RIGHT_EAR):
                center = pts[group].mean(axis=0)
                for idx in group:
                    d = (pts[idx] - center) * k
                    anchors.append(pts[idx])
                    deltas.append(np.array([d[0], 0.0], dtype=np.float32))
                    sigmas.append(0.055 * face_h)
                    anchor_idx.append(idx)

        if not anchors:
            return np.zeros_like(pts)

        anchors = np.asarray(anchors, dtype=np.float32)
        deltas = np.asarray(deltas, dtype=np.float32)
        sig = np.asarray(sigmas, dtype=np.float32)
        d2 = ((pts[:, None, :] - anchors[None, :, :]) ** 2).sum(-1)
        w = np.exp(-d2 / (2 * sig[None, :] * sig[None, :]))
        wsum = w.sum(1, keepdims=True)
        # normalise so an anchor gets its full delta, and fade the whole field
        # out where no kernel reaches (wsum -> 0), so distant landmarks stay put
        reach = np.clip(wsum / 0.35, 0.0, 1.0)
        disp = (w @ deltas) / np.maximum(wsum, 1e-6) * reach
        # An anchor must get exactly its own delta. Averaging the kernels made
        # opposite sides of an eye ring cancel each other, so the eyes slider
        # moved the eyes by under 2 px while the field looked busy.
        for idx, delta in zip(anchor_idx, deltas):
            disp[idx] = delta
        return disp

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

    @staticmethod
    def _region_mask(pts: np.ndarray, s: ReshapeSettings, shape) -> np.ndarray:
        """Where a control is allowed to touch the frame, feathered.

        The mesh warp moves triangles that span a moving landmark, so a big
        triangle reaching from the nose to the cheek used to drag the cheek and
        even the ear. Compositing through this mask means nothing outside the
        feature's own neighbourhood can change at all: leakage is zero by
        construction rather than merely small.
        """
        face_h = float(np.linalg.norm(pts[10] - pts[152])) + 1e-6
        h, w = shape[:2]
        m = np.zeros((h, w), np.float32)

        def blob(center, rx, ry):
            cv2.ellipse(m, (int(center[0]), int(center[1])),
                        (max(2, int(rx)), max(2, int(ry))), 0, 0, 360, 1.0, -1)

        if s.forehead:
            c = np.mean(pts[LEFT_BROW + RIGHT_BROW], axis=0)
            blob(c, 0.30 * face_h, 0.11 * face_h)
        if s.eyes:
            for ring in (LEFT_EYE, RIGHT_EYE):
                blob(pts[ring].mean(axis=0), 0.10 * face_h, 0.058 * face_h)
        if s.nose:
            c = np.mean(pts[NOSE_ALAE + NOSE_TIP], axis=0)
            blob(c, 0.088 * face_h, 0.098 * face_h)
        if s.chin:
            c = pts[CHIN_TIP[0]] - np.array([0.0, 0.02 * face_h], dtype=np.float32)
            blob(c, 0.20 * face_h, 0.13 * face_h)
        if s.ears:
            for group in (LEFT_EAR, RIGHT_EAR):
                blob(pts[group].mean(axis=0), 0.075 * face_h, 0.11 * face_h)
        m = cv2.GaussianBlur(m, (0, 0), max(2.0, 0.018 * face_h))
        return np.clip(m, 0, 1)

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
            warped = self._warp_piecewise_affine(bgr, pts, moved)
            keep = self._region_mask(pts, s, bgr.shape)[..., None]
            out = (bgr.astype(np.float32) * (1.0 - keep)
                   + warped.astype(np.float32) * keep)
            out = np.clip(out, 0, 255).astype(np.uint8)
        return out
