"""Batch CLI: processes a folder of photos. Also the seam a future
Photoshop (UXP) panel can call: retouch-cli one photo in, one photo out."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

from .engine import Engine, Settings, find_models_dir

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="retouch-cli", description="Retouch Studio batch engine")
    p.add_argument("input", nargs="?", help="input image file or folder")
    p.add_argument("output", nargs="?", help="output image file or folder")
    p.add_argument("--smoothing", type=float, default=0.7)
    p.add_argument("--heal", type=float, default=0.5)
    p.add_argument("--dnb", type=float, default=0.35)
    p.add_argument("--skin-tone", type=float, default=0.0)
    p.add_argument("--skin-tone-index", type=int, default=2)
    p.add_argument("--skin-texture", type=float, default=0.30,
                   help="0..1 pore/texture restoration on skin (0 = off)")
    p.add_argument("--forehead", type=int, default=0, help="reshape -100..100")
    p.add_argument("--eyes", type=int, default=0, help="reshape -100..100")
    p.add_argument("--chin", type=int, default=0, help="reshape -100..100")
    p.add_argument("--ears", type=int, default=0, help="reshape -100..100")
    p.add_argument("--upscale", type=int, choices=[1, 2, 4, 8], default=1)
    p.add_argument("--upscale-model", choices=["swinir", "realesrgan"], default="swinir")
    p.add_argument("--model-dir", default=None)
    p.add_argument("--format", choices=["png", "jpg"], default="png",
                   help="output format; png is lossless (default) so untouched pixels stay bit-identical")
    p.add_argument("--quality", type=int, default=100, help="JPEG quality when --format jpg")
    p.add_argument("--selftest", action="store_true", help="run engine self-test and exit")
    p.add_argument("--selftest-gui", action="store_true",
                   help="build the main window offscreen and exit (checks the GUI starts)")
    return p


def _settings(a) -> Settings:
    return Settings(
        smoothing=max(0.0, min(1.0, a.smoothing)),
        heal=max(0.0, min(1.0, a.heal)),
        dnb=max(0.0, min(1.0, a.dnb)),
        skin_tone=max(0.0, min(1.0, a.skin_tone)),
        skin_tone_index=a.skin_tone_index,
        skin_texture=max(0.0, min(1.0, a.skin_texture)),
    )


def selftest(model_dir: Path) -> int:
    models = ["model.onnx", "retouch_generator.onnx", "face_detector.onnx",
              "local_detection.onnx", "local_inpainting.onnx"]
    missing = [m for m in models if not (model_dir / m).exists()]
    if missing:
        print(f"SELFTEST FAIL: missing models: {missing}")
        return 2
    # synthetic portrait-like image with a face is unavailable offline;
    # verify each model loads and runs a forward pass on dummy input.
    import numpy as np
    eng = Engine(model_dir)
    img = np.random.RandomState(0).randint(0, 255, (480, 640, 3), dtype=np.uint8)
    t0 = time.time()
    eng.process(img, Settings(smoothing=0.5, heal=0.3, dnb=0.3, skin_tone=0.2))
    print(f"SELFTEST OK (pipeline forward pass, no face expected, {time.time()-t0:.1f}s)")
    return 0


def selftest_gui() -> int:
    """Build the real window offscreen, so a broken GUI import or widget
    fails the build instead of the user's first double-click."""
    import os
    import traceback
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        import numpy as np
        from PySide6.QtWidgets import QApplication
        from .gui import MainWindow

        app = QApplication.instance() or QApplication([])
        w = MainWindow()
        w.resize(1366, 700)
        w.show()
        app.processEvents()

        for name in ("btn_open", "btn_folder", "btn_preview", "btn_save", "btn_batch",
                     "btn_fit", "btn_100", "view_before", "view_after"):
            if not hasattr(w, name):
                print(f"SELFTEST-GUI FAIL: missing {name}")
                return 3

        img = np.zeros((600, 800, 3), dtype=np.uint8)
        img[:] = (30, 60, 120)
        w.view_before.set_image(img)
        w.view_after.set_image(img.copy())
        w.actual_size_views()
        w.view_before.scale(2.0, 2.0)
        w.view_before.changed.emit()
        app.processEvents()
        if abs(w.view_after.transform().m11() - 2.0) > 1e-6:
            print("SELFTEST-GUI FAIL: zoom did not reach the second view")
            return 4
        w.fit_views()
        app.processEvents()
        w.close()
    except Exception:
        traceback.print_exc()
        print("SELFTEST-GUI FAIL: the window did not build")
        return 5
    print("SELFTEST-GUI OK (window builds, zoom stays in sync)")
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    model_dir = Path(args.model_dir) if args.model_dir else find_models_dir()

    if args.selftest:
        return selftest(model_dir)

    if args.selftest_gui:
        return selftest_gui()

    if not args.input or not args.output:
        print("error: input and output are required (or use --selftest)", file=sys.stderr)
        return 2

    src = Path(args.input)
    dst = Path(args.output)
    settings = _settings(args)
    eng = Engine(model_dir)

    from .reshape import FaceWarper, ReshapeSettings
    rs = ReshapeSettings(
        forehead=max(-100, min(100, args.forehead)), eyes=max(-100, min(100, args.eyes)),
        chin=max(-100, min(100, args.chin)), ears=max(-100, min(100, args.ears)))
    warper = FaceWarper(model_dir / "face_landmarker.task") if rs.active() else None

    upscaler = None
    if args.upscale > 1:
        from .upscale import Upscaler
        upscaler = Upscaler(model_dir / ("swinir_x4.onnx" if args.upscale_model == "swinir" else "realesrgan_x4.onnx"))

    if src.is_file():
        jobs = [(src, dst if dst.suffix.lower() in IMG_EXTS else dst / src.name)]
    else:
        dst.mkdir(parents=True, exist_ok=True)
        files = sorted(f for f in src.iterdir() if f.suffix.lower() in IMG_EXTS)
        jobs = [(f, dst / f.name) for f in files]

    done, failed = 0, []
    for i, (fin, fout) in enumerate(jobs, 1):
        img = cv2.imread(str(fin), cv2.IMREAD_UNCHANGED)
        if img is None:
            failed.append(fin.name)
            continue
        t0 = time.time()
        out = eng.process(img, settings)
        if warper is not None:
            out = warper.apply(out, rs)
        if upscaler is not None:
            out = upscaler.upscale(out, args.upscale)
        fout.parent.mkdir(parents=True, exist_ok=True)
        if args.format == "png":
            fout = fout.with_suffix(".png")
        params = []
        if fout.suffix.lower() in {".jpg", ".jpeg"}:
            params = [cv2.IMWRITE_JPEG_QUALITY, args.quality]
        cv2.imwrite(str(fout), out, params)
        done += 1
        print(json.dumps({"progress": i, "of": len(jobs), "file": fin.name,
                          "seconds": round(time.time() - t0, 2)}, ensure_ascii=False), flush=True)

    print(json.dumps({"done": done, "failed": failed}, ensure_ascii=False))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
