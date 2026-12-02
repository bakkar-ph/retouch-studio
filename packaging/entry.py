"""Frozen-app entry point for Retouch Studio.

PyInstaller runs this file as ``__main__``. The GUI lives inside the
``retouch_studio`` package and uses relative imports (``from .engine import ...``),
so it has to be imported as a package module. v0.1.0 pointed PyInstaller
straight at ``retouch_studio/gui.py``, which raised
``ImportError: attempted relative import with no known parent package`` on
start-up.

``RetouchStudio.exe --selftest`` imports every module, builds the main window
offscreen, writes a short report and exits 0 (or 1 with a traceback), so CI can
prove the packaged app actually starts before a release is published.
"""

from __future__ import annotations

import os
import sys
import tempfile
import traceback
from pathlib import Path

# matplotlib is bundled only because mediapipe imports it (drawing_utils); never open a GUI backend.
os.environ.setdefault("MPLBACKEND", "Agg")

if not getattr(sys, "frozen", False):
    # Running from a source checkout: make the package importable like PyInstaller's
    # pathex does at build time.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _selftest_features(models: Path, lines: list) -> None:
    """Exercise every optional feature path the user can reach, in the packaged app.

    v0.1.6 shipped without matplotlib, which mediapipe imports, so reshape and the
    clothes segmenter crashed on first use while the old self-test stayed green.
    Any exception here fails the build. RS_SELFTEST_IMAGE (a real portrait) is
    run end to end when set.
    """
    import cv2
    import numpy as np

    import mediapipe as mp
    from mediapipe.tasks.python import vision  # noqa: F401  (pulls in matplotlib)
    import matplotlib  # noqa: F401

    from retouch_studio import clothes, colour, deblur, engine
    from retouch_studio.reshape import FaceWarper, ReshapeSettings
    from retouch_studio.upscale import Upscaler

    lines.append(f"mediapipe={mp.__version__} matplotlib={matplotlib.__version__}")
    rng = np.random.RandomState(1)
    img_path = os.environ.get("RS_SELFTEST_IMAGE")
    if img_path:
        bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"cannot read RS_SELFTEST_IMAGE {img_path}")
        s = 1024.0 / max(bgr.shape[:2])
        if s < 1:
            bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    else:
        bgr = rng.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    warper = FaceWarper(models / "face_landmarker.task")
    faces = warper.landmarks(rgb)
    lines.append(f"landmarker=ok faces={len(faces)}")
    if img_path and not faces:
        raise RuntimeError("no face found in the test portrait")

    seg = clothes._segmenter(models)
    if seg is None:
        raise RuntimeError("clothes/skin segmenter failed to load")
    conf = clothes.clothes_confidence(bgr, models)
    skin = clothes.skin_confidence(bgr, models)
    if conf is None or skin is None:
        raise RuntimeError("segmenter returned no masks")
    lines.append(f"segmenter=ok clothes_max={float(conf.max()):.2f} skin_max={float(skin.max()):.2f}")

    rs = ReshapeSettings(forehead=30, eyes=20, chin=20, ears=20)
    out = warper.apply(bgr, rs)
    if out.shape != bgr.shape:
        raise RuntimeError("reshape changed the image size")
    lines.append(f"reshape=ok changed={bool((out != bgr).any())}")
    if img_path and not (out != bgr).any():
        raise RuntimeError("reshape did nothing on a real portrait")

    small = bgr[:128, :128].copy()
    d = deblur.deblur(small, 1.0, models / "restormer_deblur.onnx")
    if d.shape != small.shape:
        raise RuntimeError("deblur changed the tile size")
    lines.append("deblur=ok")

    c = colour.Colouriser(models / "deoldify_artistic.onnx").colourise(
        cv2.cvtColor(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR), 1.0)
    if c.shape != bgr.shape:
        raise RuntimeError("colourise changed the size")
    lines.append("colour=ok")

    up = Upscaler(models / "swinir_x4.onnx").upscale(small[:64, :64].copy(), 2)
    lines.append(f"upscale=ok shape={up.shape}")

    if img_path:
        eng = engine.Engine(models)
        res = eng.process(bgr, engine.Settings(smoothing=0.7, heal=0.5, dnb=0.35,
                                               skin_tone=0.0, skin_texture=0.3))
        res = warper.apply(res, rs)
        outp = Path(os.environ.get("RS_SELFTEST_OUTIMG", "selftest_out.png"))
        cv2.imwrite(str(outp), np.hstack([bgr, res]))
        lines.append(f"portrait_end_to_end=ok changed_px={int((res != bgr).any(axis=2).sum())} -> {outp}")


def _selftest() -> int:
    out = Path(
        os.environ.get("RS_SELFTEST_OUT")
        or Path(tempfile.gettempdir()) / "retouch-studio-selftest.txt"
    )
    lines: list[str] = []

    def report(code: int) -> int:
        text = "\n".join(lines)
        try:
            out.write_text(text, encoding="utf-8")
        except OSError:
            pass
        print(text)
        return code

    try:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

        import cv2
        import numpy
        import onnxruntime
        import PySide6
        from PySide6.QtWidgets import QApplication

        import retouch_studio
        from retouch_studio import engine, gui, reshape, upscale  # noqa: F401

        lines.append(f"retouch_studio={retouch_studio.__version__}")
        lines.append(f"python={sys.version.split()[0]} frozen={getattr(sys, 'frozen', False)}")
        lines.append(f"meipass={getattr(sys, '_MEIPASS', None)}")
        lines.append(
            "versions="
            f"numpy {numpy.__version__}, cv2 {cv2.__version__}, "
            f"onnxruntime {onnxruntime.__version__}, PySide6 {PySide6.__version__}"
        )

        models = engine.find_models_dir()
        lines.append(f"models_dir={models} exists={models.is_dir()}")
        if models.is_dir():
            lines.append("models=" + ", ".join(sorted(p.name for p in models.iterdir())))
        elif getattr(sys, "frozen", False):
            raise RuntimeError(f"bundled models folder is missing: {models}")

        if models.is_dir():
            # Load one real model and run a tiny inference. This is the class of
            # failure that only appears in the frozen build: bad ONNX Runtime
            # DLLs, a model that cannot be allocated, the wrong models path.
            import numpy as np

            eng = engine.Engine(models)
            eng._load("generator_model", "retouch_generator.onnx")
            eng._sync_helper()
            result = eng.generator_model.run(np.zeros((1, 3, 512, 512), dtype=np.float32))
            lines.append(f"model_inference=ok shape={tuple(result[0].shape)}")
            eng._release("generator_model")

        if models.is_dir():
            _selftest_features(models, lines)

        try:
            app = QApplication.instance() or QApplication(sys.argv[:1])
        except Exception:
            # No offscreen Qt plugin in the bundle: fall back to the native one.
            os.environ.pop("QT_QPA_PLATFORM", None)
            app = QApplication.instance() or QApplication(sys.argv[:1])
        win = gui.MainWindow()
        win.close()
        lines.append("main_window=ok")
        lines.append("RESULT: OK")
        return report(0)
    except Exception:
        lines.append(traceback.format_exc())
        lines.append("RESULT: FAILED")
        return report(1)


def main() -> int:
    if "--selftest" in sys.argv:
        return _selftest()
    if "--selftest-gui" in sys.argv:
        # Window-only check: builds the real window and proves zoom/pan stay in
        # sync, without loading the models the full --selftest does.
        from retouch_studio.cli import selftest_gui

        return selftest_gui()
    from retouch_studio.gui import main as gui_main

    gui_main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
