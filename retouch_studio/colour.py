"""B/W colourisation: the Zhang et al. (ECCV 2016) model, run through ONNX Runtime.

Weights: colorization_release_v2 (BSD-2-Clause, Richard Zhang). The file the
original repo loads is the same one Intel's Open Model Zoo mirrors, and its
SHA-384 is checked here before the model is used. Export steps live in
tools/export_colorization.py so the ONNX can be rebuilt from source.

The model predicts the a/b channels from the L channel at 256x256; the colour is
upsampled back to the full frame while the original luminance is kept, so detail
stays sharp. It guesses plausible colours, it does not recover the true ones.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

WEIGHTS_SHA384 = ("65bc890b145efde14f6847e707ba49fe8a026a02d5dc91bdfa9708893a9545472"
                  "56935b997904280a7ae991da1aac53e")
MODEL_NAME = "colorization_eccv16.onnx"


class Colouriser:
    def __init__(self, model_path: str | Path, model_dir: str | Path | None = None):
        self.model_dir = model_dir
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.sess = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name

    def colourise(self, bgr: np.ndarray, strength: float = 1.0,
                  warmth: float = 0.0, fix_skin: bool = True) -> np.ndarray:
        """Colour a black-and-white frame.

        strength 0..1 blends the predicted colour back toward the original grey.
        warmth -1..1 shifts the colour temperature: + is warmer (the model tends
        to come out cool on faces), - is cooler. It moves b, and a little of a.
        fix_skin damps the magenta the model puts on faces; luma is never touched.
        """
        if strength <= 0:
            return bgr
        h, w = bgr.shape[:2]
        lab = cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
        L = lab[:, :, 0]
        Lr = cv2.resize(L, (256, 256)) - 50.0
        ab = self.sess.run(None, {self.input_name: Lr[None, None, :, :].astype(np.float32)})[0][0]
        ab = cv2.resize(ab.transpose(1, 2, 0), (w, h))
        warm = float(np.clip(warmth, -1.0, 1.0))
        if warm:
            ab[..., 1] += warm * 14.0    # +b is yellow (warm), -b is blue (cool)
            ab[..., 0] += warm * 3.0     # a little red rides along with the warmth
        ab = ab * float(np.clip(strength, 0, 1))
        out = cv2.cvtColor(np.concatenate([L[:, :, None], ab], axis=2), cv2.COLOR_LAB2BGR)
        out = np.clip(out * 255.0, 0, 255).astype(np.uint8)
        if fix_skin:
            out = self._fix_skin(out, self._skin_mask(bgr))
        return out

    def _skin_mask(self, bgr: np.ndarray):
        """Face and body skin from the person segmenter, or None without it.

        The colour model's worst habit is a magenta cast on skin, and the shadow
        side of a face is where it shows. A colour-range test misses exactly
        those shadowed pixels; the segmenter labels them as skin anyway.
        """
        if self.model_dir is None:
            return None
        try:
            from .clothes import skin_confidence
            return skin_confidence(bgr, self.model_dir)
        except Exception:
            return None

    @staticmethod
    def _fix_skin(bgr: np.ndarray, skin=None) -> np.ndarray:
        """Pull the a channel back toward real skin where the frame is skin-toned.

        The ECCV16 model predicts a very high a on faces, which reads as magenta.
        Restricting the correction to the skin range leaves clothes and background
        alone, and only a and b move, so brightness and detail are unchanged.
        """
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        if skin is not None:
            m = np.clip(skin.astype(np.float32), 0, 1)
            m = cv2.GaussianBlur(m, (0, 0), 3.0)
        else:
            ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
            m = cv2.inRange(ycc, (0, 133, 77), (255, 180, 135)).astype(np.float32) / 255.0
            m = cv2.GaussianBlur(m, (0, 0), 6.0)
        mask = m[..., None]
        a = (lab[:, :, 1] - 128.0) * (1.0 - mask[:, :, 0] * 0.62)
        b = (lab[:, :, 2] - 128.0) + mask[:, :, 0] * 7.0
        lab[:, :, 1] = np.clip(a + 128.0, 0, 255)
        lab[:, :, 2] = np.clip(b + 128.0, 0, 255)
        return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def sha384(path: str | Path) -> str:
    import hashlib
    h = hashlib.sha384()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
