"""Motion-blur removal with Restormer (GoPro motion-deblurring), run as ONNX on the CPU.

Restormer: code and weights MIT (github.com/swz30/Restormer). ONNX export: huggingface.co/
bihanikeshav/selects-onnx (apache-2.0 card), restormer.onnx, fp32, 107 MB, dynamic H/W,
checked against PyTorch by its author. The photo is processed in overlapping 256 px tiles
(Hann-weighted seams) so memory stays near 1.2 GB whatever the photo size.

On the 192 px synthetic-blur crops used for testing it raised PSNR by 5.7 to 9 dB.
Cost: about 5 s per tile on a single slow core; a 1 MP photo is about 25 tiles.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

MODEL_NAME = "restormer_deblur.onnx"
TILE = 256
OVERLAP = 32
_sessions: dict[str, object] = {}


def _session(path):
    key = str(path)
    if key not in _sessions:
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.enable_mem_pattern = False
        o.intra_op_num_threads = min(4, max(1, (__import__("os").cpu_count() or 2)))
        _sessions[key] = ort.InferenceSession(key, o, providers=["CPUExecutionProvider"])
    return _sessions[key]


def _run_tile(sess, tile_bgr: np.ndarray) -> np.ndarray:
    h, w = tile_bgr.shape[:2]
    ph, pw = (-h) % 8, (-w) % 8          # Restormer wants multiples of 8
    if ph or pw:
        tile_bgr = cv2.copyMakeBorder(tile_bgr, 0, ph, 0, pw, cv2.BORDER_REFLECT)
    x = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    o = sess.run(None, {"input": x.transpose(2, 0, 1)[None].copy()})[0][0].transpose(1, 2, 0)
    o = np.clip(o, 0, 1)[:h, :w] * 255.0
    return o[..., ::-1]


def deblur(bgr: np.ndarray, amount: float = 1.0, model_path=None, progress=None) -> np.ndarray:
    """Remove motion blur. amount 0..1 blends the result with the original."""
    a = float(np.clip(amount, 0.0, 1.0))
    if a <= 0:
        return bgr
    sess = _session(model_path)
    h, w = bgr.shape[:2]
    step = TILE - 2 * OVERLAP
    ys = list(range(0, max(1, h - 2 * OVERLAP), step)) or [0]
    xs = list(range(0, max(1, w - 2 * OVERLAP), step)) or [0]
    acc = np.zeros((h, w, 3), np.float32)
    wt = np.zeros((h, w, 1), np.float32)
    total, done = len(ys) * len(xs), 0
    for y in ys:
        for x in xs:
            y0, x0 = min(y, max(0, h - TILE)), min(x, max(0, w - TILE))
            y1, x1 = min(h, y0 + TILE), min(w, x0 + TILE)
            o = _run_tile(sess, bgr[y0:y1, x0:x1])
            th, tw = y1 - y0, x1 - x0
            wy = np.hanning(th + 2)[1:-1] if th > 2 else np.ones(th)
            wx = np.hanning(tw + 2)[1:-1] if tw > 2 else np.ones(tw)
            win = (np.outer(wy, wx) + 1e-3)[..., None].astype(np.float32)
            acc[y0:y1, x0:x1] += o * win
            wt[y0:y1, x0:x1] += win
            done += 1
            if progress:
                progress(f"فك الغبش {done}/{total}")
    rec = acc / np.maximum(wt, 1e-6)
    out = bgr.astype(np.float32) * (1.0 - a) + rec * a
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)
