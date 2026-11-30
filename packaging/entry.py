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

if not getattr(sys, "frozen", False):
    # Running from a source checkout: make the package importable like PyInstaller's
    # pathex does at build time.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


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
