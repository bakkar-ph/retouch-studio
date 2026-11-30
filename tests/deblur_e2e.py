"""End-to-end deblur through the GUI preview and save paths (offscreen Qt)."""
import os, sys, time, resource, pathlib
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox
from retouch_studio.gui import MainWindow
QMessageBox.warning = staticmethod(lambda *a, **k: print("WARNING BOX", a[1:3]) or QMessageBox.Ok)
QMessageBox.critical = staticmethod(lambda *a, **k: print("CRITICAL BOX", a[1:3]) or QMessageBox.Ok)
rss = lambda: int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
app = QApplication([]); w = MainWindow(); w.resize(1180, 640); w.show(); app.processEvents()
path = sys.argv[1]
QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (path, ""))
w.open_file(); app.processEvents()
w.sld_deblur.setValue(100); app.processEvents()
t = time.time(); w.run_preview()
while w.worker.isRunning() and time.time() - t < 300:
    app.processEvents(); time.sleep(0.05)
app.processEvents()
print("preview %.1fs" % (time.time() - t), "status:", w.status.text().replace("\n", " | "), "rss", rss(), flush=True)
w.grab().save("/downloads/e2e_deblur_gui.png")
