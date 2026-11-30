"""Colourise a black-and-white photo with DeOldify (Artistic), exported to ONNX.

DeOldify: MIT licence (github.com/jantic/DeOldify). Weights ColorizeArtistic_gen.pth
(MIT mirror: huggingface.co/spensercai/DeOldify) converted to ONNX, spectral norm baked
in, max abs diff vs PyTorch 8e-5. Runs on CPU with onnxruntime only (no PyTorch).
Only the chroma (U,V) of the network output is used; the luminance of the original is kept,
so detail and tonality are untouched.
"""
from __future__ import annotations

import cv2
import numpy as np
import onnxruntime as ort

MODEL_NAME = "deoldify_artistic.onnx"
RENDER = 512           # square network input, multiple of 32. 512: ~9 s, ~1.4 GB RAM on CPU
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
_sess = None


def _session(path):
    global _sess
    if _sess is None:
        o = ort.SessionOptions()
        o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        o.enable_mem_pattern = False
        o.enable_cpu_mem_arena = False
        o.intra_op_num_threads = 2
        _sess = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])
    return _sess


def colourise(bgr: np.ndarray, model_path, render: int = RENDER) -> np.ndarray:
    gray = cv2.cvtColor(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    rgb = cv2.cvtColor(cv2.resize(gray, (render, render), interpolation=cv2.INTER_AREA),
                       cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    s = _session(model_path)
    o = s.run(None, {"input": ((rgb - _MEAN) / _STD).transpose(2, 0, 1)[None].copy()})[0][0]
    o = np.clip(o.transpose(1, 2, 0) * _STD + _MEAN, 0, 1)
    h, w = gray.shape[:2]
    o = cv2.resize((o[..., ::-1] * 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    yuv = cv2.cvtColor(gray, cv2.COLOR_BGR2YUV)
    yuv[..., 1:] = cv2.cvtColor(o, cv2.COLOR_BGR2YUV)[..., 1:]
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
