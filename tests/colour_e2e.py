"""End-to-end colourise test on real photos (offscreen Qt)."""
import os, sys, time, resource
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox
import retouch_studio.gui as G
from retouch_studio.gui import MainWindow
QMessageBox.warning = staticmethod(lambda *a, **k: print("WARNING BOX", a[1:3]) or QMessageBox.Ok)
QMessageBox.critical = staticmethod(lambda *a, **k: print("CRITICAL BOX", a[1:3]) or QMessageBox.Ok)
rss = lambda: int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
app = QApplication([])
w = MainWindow(); w.resize(1180, 640); w.show(); app.processEvents()
for src in sys.argv[1:]:
    im = cv2.imread(src); g = cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    gp = "/tmp/e2e_grey_%s.png" % os.path.basename(src).split(".")[0]; cv2.imwrite(gp, g)
    QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (gp, ""))
    w.open_file(); app.processEvents()
    t = time.time(); w.sld_colour.setValue(100); app.processEvents()
    print(os.path.basename(src), "colour preview %.1fs" % (time.time() - t), "status:", w.status.text(), "rss", rss(), flush=True)
    w.grab().save("/downloads/e2e_gui_%s.png" % os.path.basename(src).split(".")[0])
    t = time.time(); w.sld_warm.setValue(60); app.processEvents(); print("  warmth slider %.2fs" % (time.time() - t))
    t = time.time(); w.sld_colour.setValue(50); app.processEvents(); print("  strength slider %.2fs" % (time.time() - t))
    w.sld_colour.setValue(100); w.sld_warm.setValue(40); app.processEvents()
    out_dir = "/tmp/e2e_out"; os.makedirs(out_dir, exist_ok=True)
    w._ask_out_dir = lambda *_a, **_k: __import__("pathlib").Path(out_dir)
    t = time.time(); w.save_result()
    while w.worker.isRunning() and time.time() - t < 120: app.processEvents(); time.sleep(0.05)
    app.processEvents()
    print("  save %.1fs" % (time.time() - t), "status:", w.status.text().replace("\n", " | "), "rss", rss(), flush=True)
