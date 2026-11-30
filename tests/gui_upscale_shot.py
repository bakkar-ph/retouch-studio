"""Capture the full-frame x2 preview flow as screenshots (test-only).

Runs on a Windows runner. The upscaler is replaced by a fast stand-in so the
job finishes in seconds: this verifies the UI flow (whole photo before and
after, fitted, progress bar with ETA, status line with the new dimensions),
not the model quality.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication, QFileDialog

# the runner's console is cp1252; the app's own strings are Arabic
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from PySide6.QtWidgets import QMessageBox

import retouch_studio.gui as G
from retouch_studio.gui import CandidateDialog, MainWindow
from retouch_studio.defects import candidate_amounts

# a headless run must never wait on a modal box: answer every one with OK
QMessageBox.warning = staticmethod(lambda *a, **k: QMessageBox.Ok)
QMessageBox.critical = staticmethod(lambda *a, **k: QMessageBox.Ok)
QMessageBox.information = staticmethod(lambda *a, **k: QMessageBox.Ok)

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "shots")
os.makedirs(OUT, exist_ok=True)


class StubUpscaler:
    def __init__(self, path):
        pass

    def upscale(self, bgr, factor, progress=None):
        h, w = bgr.shape[:2]
        tiles = 12
        for i in range(tiles):
            if progress:
                progress(f"upscale tile {i + 1}/{tiles}")
            time.sleep(0.2)
        return cv2.resize(bgr, (w * factor, h * factor), interpolation=cv2.INTER_CUBIC)


def main() -> int:
    G.Upscaler = StubUpscaler
    src = np.zeros((600, 800, 3), np.uint8)
    src[:] = (140, 165, 190)
    cv2.circle(src, (400, 280), 130, (150, 175, 205), -1)
    cv2.circle(src, (355, 250), 14, (60, 60, 70), -1)
    cv2.circle(src, (445, 250), 14, (60, 60, 70), -1)
    cv2.ellipse(src, (400, 330), (45, 22), 0, 0, 360, (90, 110, 150), -1)
    img = os.path.join(os.environ.get("TEMP", "/tmp"), "gui_test_photo.png")
    cv2.imwrite(img, src)

    app = QApplication([])
    w = MainWindow()
    w.resize(1180, 620)
    w.show()
    app.processEvents()
    QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (img, ""))
    w.open_file()
    app.processEvents()
    w.cmb_factor.setCurrentIndex(1)
    state = {"done": None}
    w.run_preview()
    w.worker.done.connect(lambda o: state.__setitem__("done", getattr(o, "shape", None)))
    t0 = time.time()
    shot = False
    while time.time() - t0 < 30:
        app.processEvents()
        time.sleep(0.05)
        if not shot and time.time() - t0 > 1.0:
            w.grab().save(os.path.join(OUT, "upscale_progress.png"))
            print("mid-run status:", w.status.text(), flush=True)
            shot = True
        if state["done"]:
            break
    app.processEvents()
    print("elapsed %.1fs done=%s" % (time.time() - t0, state["done"]), flush=True)
    print("worker running:", w.worker.isRunning(), flush=True)
    print("final status:", w.status.text(), flush=True)
    print("views before=%s after=%s" % (w.view_before.image_size(), w.view_after.image_size()), flush=True)
    w.grab().save(os.path.join(OUT, "upscale_full_preview.png"))

    # --- the defect picker: five candidates side by side -------------------
    w.scroll.ensureWidgetVisible(w.grp_defects, 20, 20)
    app.processEvents()
    w.grab().save(os.path.join(OUT, "defect_panel.png"))
    print("defect label:", w.lbl_defects.text(), flush=True)

    amounts = candidate_amounts(5)
    base = src[230:390, 300:560].copy()
    crops = []
    for a in amounts:
        tint = np.clip(base.astype(np.float32) * (1.0 + 0.30 * a), 0, 255).astype(np.uint8)
        crops.append(tint)
    dlg = CandidateDialog("تبييض الأسنان — اختار من 5", base, crops, amounts, w)
    dlg.show()
    app.processEvents()
    dlg.grab().save(os.path.join(OUT, "defect_candidates_dialog.png"))
    print("dialog size %dx%d, cards %d" % (dlg.width(), dlg.height(), 1 + len(crops)), flush=True)
    dlg.close()
    return 0 if state["done"] else 1


if __name__ == "__main__":
    import traceback
    try:
        code = main()
        with open(os.path.join(OUT, "result.txt"), "w", encoding="utf-8") as f:
            f.write("exit=%s\n" % code)
    except Exception:
        tb = traceback.format_exc()
        print(tb)
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, "error.txt"), "w", encoding="utf-8") as f:
            f.write(tb)
        code = 1
    raise SystemExit(code)
