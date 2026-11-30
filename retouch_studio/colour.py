"""Colourise black-and-white photos with DeOldify (Artistic).

DeOldify: MIT licence (github.com/jantic/DeOldify). Weights ColorizeArtistic_gen.pth (MIT)
converted to ONNX with the spectral norm baked in (max abs difference vs PyTorch 8e-5).
CPU only, onnxruntime only (no PyTorch). 512x512 network input: about 9 s and 1.4 GB RAM
on a 2-thread CPU run. The network is run once per photo and cached, so the strength and
warmth sliders and the five candidates cost nothing extra.

Only the chroma of the network output is used. The luminance of the original photo is
kept as is, so detail and tonality never change.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

MODEL_NAME = "deoldify_artistic.onnx"
RENDER = 512                 # square network input, multiple of 32
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
BIAS_FIX = 0.5               # how much of the average cool/warm cast is removed
BIAS_CAP = 9.0               # never shift the average chroma by more than this (8-bit units)


class Colouriser:
    def __init__(self, model_path: str | Path, model_dir: str | Path | None = None):
        self.model_dir = model_dir
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        o.enable_mem_pattern = False
        o.enable_cpu_mem_arena = False
        o.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        o.intra_op_num_threads = 2
        self.sess = ort.InferenceSession(str(model_path), o, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self._key = None
        self._uv = None

    def _chroma(self, bgr: np.ndarray) -> np.ndarray:
        """Network chroma (U,V, centred on 0) at the photo's size, cached per photo."""
        key = (bgr.shape, hashlib.md5(np.ascontiguousarray(bgr[::7, ::7]).tobytes()).hexdigest())
        if key == self._key:
            return self._uv
        h, w = bgr.shape[:2]
        gray = cv2.cvtColor(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        rgb = cv2.cvtColor(cv2.resize(gray, (RENDER, RENDER), interpolation=cv2.INTER_AREA),
                           cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = ((rgb - _MEAN) / _STD).transpose(2, 0, 1)[None].copy()
        o = self.sess.run(None, {self.input_name: x})[0][0].transpose(1, 2, 0)
        o = np.clip(o * _STD + _MEAN, 0, 1)
        o8 = (o[..., ::-1] * 255).astype(np.uint8)
        uv = cv2.cvtColor(o8, cv2.COLOR_BGR2YUV)[..., 1:].astype(np.float32) - 128.0
        uv = cv2.resize(uv, (w, h), interpolation=cv2.INTER_CUBIC)
        self._key, self._uv = key, uv
        return uv

    def colourise(self, bgr: np.ndarray, strength: float = 1.0,
                  warmth: float = 0.0, fix_skin: bool = True) -> np.ndarray:
        """Colour a black-and-white frame.

        strength 0..1 blends the colour back toward the original grey.
        warmth -1..1 shifts the colour temperature: + is warmer, - is cooler.
        The average cool cast the network puts on clothes is partly removed first.
        (fix_skin is kept for compatibility and ignored.)
        """
        if strength <= 0:
            return bgr
        uv = self._chroma(bgr).copy()
        yuv = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV)
        y = yuv[..., 0].astype(np.float32)
        # average cast over the mid-tones, where the colour is carried; the shift fades out
        # in deep shadows and highlights so black and white stay neutral
        wgt = np.exp(-((y - 128.0) / 70.0) ** 2)
        if wgt.sum() > 100:
            mean = (uv * wgt[..., None]).reshape(-1, 2).sum(0) / wgt.sum()
            uv -= np.clip(mean * BIAS_FIX, -BIAS_CAP, BIAS_CAP) * wgt[..., None]
        warm = float(np.clip(warmth, -1.0, 1.0))
        if warm:
            uv[..., 0] -= warm * 6.0     # less blue
            uv[..., 1] += warm * 6.0     # more red/orange
        uv *= float(np.clip(strength, 0, 1))
        out = np.concatenate([y[..., None], uv + 128.0], axis=2)
        return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_YUV2BGR)


def sha384(path: str | Path) -> str:
    h = hashlib.sha384()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
