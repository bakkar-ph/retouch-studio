"""AI upscale: Real-ESRGAN x4plus (BSD-3-Clause) via ONNX Runtime, tiled.

x4: one pass. x2: x4 pass then high-quality downscale to 2x.
x8: two x4 passes (16x the pixels; honestly slow on CPU - the GUI warns).

Face-safe by construction: pure super-resolution, no generative face
redrawing (no GFPGAN/CodeFormer), so identity and features are preserved.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

TILE = 128
TILE_PAD = 16
SHAPE_MULTIPLE = 64  # exported graphs accept multiples of 64 (reflect-padded)


class Upscaler:
    def __init__(self, model_path: str | Path):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def _run_tile(self, tile_bgr: np.ndarray) -> np.ndarray:
        h, w = tile_bgr.shape[:2]
        ph = (SHAPE_MULTIPLE - h % SHAPE_MULTIPLE) % SHAPE_MULTIPLE
        pw = (SHAPE_MULTIPLE - w % SHAPE_MULTIPLE) % SHAPE_MULTIPLE
        if ph or pw:
            tile_bgr = cv2.copyMakeBorder(tile_bgr, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
        x = tile_bgr[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        y = self.session.run(None, {self.input_name: x})[0]
        out = (y[0].transpose(1, 2, 0) * 255.0).clip(0, 255).astype(np.uint8)
        return np.ascontiguousarray(out[: h * 4, : w * 4, ::-1])

    def upscale_x4(self, bgr: np.ndarray, progress=None) -> np.ndarray:
        """Pad-and-crop tiling: each tile is processed with a context border,
        the border is discarded from the output, tiles abut exactly."""
        h, w = bgr.shape[:2]
        out = np.zeros((h * 4, w * 4, 3), dtype=np.uint8)
        tiles = [(y, x) for y in range(0, h, TILE) for x in range(0, w, TILE)]
        for i, (ty, tx) in enumerate(tiles):
            in_y0, in_x0 = max(0, ty - TILE_PAD), max(0, tx - TILE_PAD)
            in_y1, in_x1 = min(h, ty + TILE + TILE_PAD), min(w, tx + TILE + TILE_PAD)
            tile = bgr[in_y0:in_y1, in_x0:in_x1]
            sr = self._run_tile(tile)
            # crop the context border back out
            cy0, cx0 = (ty - in_y0) * 4, (tx - in_x0) * 4
            inner_h = (min(h, ty + TILE) - ty) * 4
            inner_w = (min(w, tx + TILE) - tx) * 4
            out[ty * 4:ty * 4 + inner_h, tx * 4:tx * 4 + inner_w] = sr[cy0:cy0 + inner_h, cx0:cx0 + inner_w]
            if progress:
                progress(f"upscale tile {i + 1}/{len(tiles)}")
        return out

    def upscale(self, bgr: np.ndarray, factor: int, progress=None) -> np.ndarray:
        if factor == 1:
            return bgr
        if factor == 2:
            up = self.upscale_x4(bgr, progress)
            return cv2.resize(up, (bgr.shape[1] * 2, bgr.shape[0] * 2), interpolation=cv2.INTER_LANCZOS4)
        if factor == 4:
            return self.upscale_x4(bgr, progress)
        if factor == 8:
            up = self.upscale_x4(bgr, progress)
            return self.upscale_x4(up, progress)
        raise ValueError(f"unsupported factor: {factor}")
