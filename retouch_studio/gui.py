"""Retouch Studio GUI (Arabic, RTL) - PySide6.

Sections: retouch sliders, skin-tone swatches, reshape sliders, upscale,
batch folder processing with progress, per-photo before/after preview.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal, QSettings
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QSlider, QListWidget, QFileDialog, QProgressBar,
    QComboBox, QButtonGroup, QGroupBox, QMessageBox, QCheckBox, QSplitter,
)

from .engine import Engine, Settings, SKIN_TONE_SWATCHES, find_models_dir
from .reshape import FaceWarper, ReshapeSettings
from .upscale import Upscaler

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
PREVIEW_LONG_SIDE = 1200
UPSCALE_PREVIEW_CROP = 280  # upscale preview shows a 100% crop, not the whole frame


def friendly_error(tb: str) -> str:
    """Turn a worker traceback into a message that makes sense on his screen."""
    low = tb.lower()
    if ("modelloaderror" in low or "bad allocation" in low
            or "out of memory" in low or "memoryerror" in low):
        return (
            "الذاكرة مش كفاية لتحميل النموذج.\n\n"
            "اقفل لايت روم وفوتوشوب وجوجل كروم (وأي برنامج تقيل تاني) وجرب تاني.\n"
            "ولو لسه، جرّب صورة أصغر أو قلل قوة التنعيم."
        )
    if "onnxruntimeerror" in low or "failed to load" in low:
        return "حصلت مشكلة في تحميل أحد نماذج الذكاء الاصطناعي.\nاقفل البرامج التانية وجرب تاني."
    if "filenotfound" in low or "missing model" in low:
        return "ملفات النماذج ناقصة من التسطيب. أعد تثبيت البرنامج."
    last = tb.strip().splitlines()[-1] if tb.strip() else ""
    return last or "حصل خطأ غير متوقع."


def bgr_to_qpixmap(bgr: np.ndarray) -> QPixmap:
    rgb = np.ascontiguousarray(bgr[:, :, ::-1])
    h, w = rgb.shape[:2]
    img = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(img)


class Worker(QThread):
    progress = Signal(str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self._fn = fn

    def run(self):
        try:
            self.done.emit(self._fn(self.progress.emit))
        except Exception:
            self.failed.emit(traceback.format_exc())


class Pipeline:
    """Lazily owned engine pieces shared by preview and batch."""

    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self._engine = None
        self._warper = None
        self._upscalers = {}
        self.last_skipped: list[str] = []

    @property
    def engine(self) -> Engine:
        if self._engine is None:
            self._engine = Engine(self.model_dir)
        return self._engine

    @property
    def warper(self) -> FaceWarper:
        if self._warper is None:
            self._warper = FaceWarper(self.model_dir / "face_landmarker.task")
        return self._warper

    def upscaler(self, model: str) -> Upscaler:
        if model not in self._upscalers:
            fname = "swinir_x4.onnx" if model == "swinir" else "realesrgan_x4.onnx"
            self._upscalers[model] = Upscaler(self.model_dir / fname)
        return self._upscalers[model]

    def run_full(self, bgr, settings: Settings, reshape: ReshapeSettings,
                 upscale: int, upscale_model: str, progress=None) -> np.ndarray:
        out = self.engine.process(bgr, settings, progress=progress)
        self.last_skipped = list(self.engine.skipped)
        if reshape.active():
            if progress:
                progress("إعادة التشكيل")
            out = self.warper.apply(out, reshape)
        if upscale > 1:
            out = self.upscaler(upscale_model).upscale(out, upscale, progress=progress)
        return out


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("رتوش ستوديو")
        self.setLayoutDirection(Qt.RightToLeft)
        self.resize(1280, 800)
        self.qsettings = QSettings("bakkar", "retouch-studio")

        model_dir = find_models_dir()
        self.pipe = Pipeline(model_dir)
        self.files: list[Path] = []
        self.current_image = None  # full-res ndarray of selected file
        self.preview_bgr = None    # downscaled preview ndarray
        self.worker = None

        root = QSplitter(Qt.Horizontal)
        self.setCentralWidget(root)

        # ---- left: controls ----
        controls = QWidget()
        cv = QVBoxLayout(controls)

        self.btn_folder = QPushButton("اختيار فولدر الصور…")
        self.btn_folder.clicked.connect(self.pick_folder)
        cv.addWidget(self.btn_folder)

        grp = QGroupBox("الريتاتش")
        g = QGridLayout(grp)
        self.sld_smooth = self._slider(g, 0, "تنعيم البشرة", 0, 100, 70)
        self.sld_heal = self._slider(g, 1, "إزالة الحبوب", 0, 100, 50)
        self.sld_dnb = self._slider(g, 2, "دودج وبيرن", 0, 100, 35)
        self.sld_tone = self._slider(g, 3, "توحيد لون البشرة", 0, 100, 0)
        sw_row = QHBoxLayout()
        self.swatch_group = QButtonGroup(self)
        self.swatches = []
        for i, (name, (L, a, b)) in enumerate(SKIN_TONE_SWATCHES):
            btn = QPushButton(name)
            btn.setCheckable(True)
            r, gg, bb = self._lab_to_rgb(L, a, b)
            btn.setStyleSheet(f"background-color: rgb({r},{gg},{bb}); color: white; font-weight: bold;")
            self.swatch_group.addButton(btn, i)
            sw_row.addWidget(btn)
            self.swatches.append(btn)
        self.swatches[2].setChecked(True)
        g.addLayout(sw_row, 4, 0, 1, 3)
        cv.addWidget(grp)

        grp2 = QGroupBox("إعادة التشكيل (صفر = بدون تغيير)")
        g2 = QGridLayout(grp2)
        self.sld_forehead = self._slider(g2, 0, "الجبهة", -100, 100, 0)
        self.sld_eyes = self._slider(g2, 1, "العيون", -100, 100, 0)
        self.sld_chin = self._slider(g2, 2, "الذقن", -100, 100, 0)
        self.sld_ears = self._slider(g2, 3, "الأذن", -100, 100, 0)
        cv.addWidget(grp2)

        grp3 = QGroupBox("تكبير بالذكاء الاصطناعي")
        g3 = QGridLayout(grp3)
        g3.addWidget(QLabel("المعامل:"), 0, 0)
        self.cmb_factor = QComboBox()
        self.cmb_factor.addItems(["بدون (x1)", "x2", "x4", "x8"])
        g3.addWidget(self.cmb_factor, 0, 1)
        g3.addWidget(QLabel("النموذج:"), 1, 0)
        self.cmb_model = QComboBox()
        self.cmb_model.addItems(["SwinIR (الأدق)", "Real-ESRGAN"])
        g3.addWidget(self.cmb_model, 1, 1)
        self.lbl_up_warn = QLabel("x8 بطيء جدًا على المعالج (دقائق للصورة)")
        self.lbl_up_warn.setStyleSheet("color: #b00;")
        self.lbl_up_warn.hide()
        self.cmb_factor.currentIndexChanged.connect(
            lambda i: self.lbl_up_warn.setVisible(i == 3))
        g3.addWidget(self.lbl_up_warn, 2, 0, 1, 2)
        cv.addWidget(grp3)

        self.chk_jpg = QCheckBox("حفظ JPG بدل PNG (PNG بدون أي فقد هو الافتراضي)")
        cv.addWidget(self.chk_jpg)

        self.btn_preview = QPushButton("معاينة الصورة المحددة")
        self.btn_preview.clicked.connect(self.run_preview)
        cv.addWidget(self.btn_preview)
        self.btn_batch = QPushButton("معالجة الفولدر كله")
        self.btn_batch.clicked.connect(self.run_batch)
        cv.addWidget(self.btn_batch)

        self.progress = QProgressBar()
        cv.addWidget(self.progress)
        self.status = QLabel("جاهز")
        self.status.setWordWrap(True)
        cv.addWidget(self.status)
        cv.addStretch(1)

        # ---- right: file list + preview ----
        right = QWidget()
        rv = QVBoxLayout(right)
        self.listw = QListWidget()
        self.listw.currentRowChanged.connect(self.load_current)
        self.listw.setMaximumHeight(180)
        rv.addWidget(self.listw)
        prev_row = QHBoxLayout()
        self.lbl_before = QLabel("قبل")
        self.lbl_after = QLabel("بعد")
        for lbl in (self.lbl_before, self.lbl_after):
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setMinimumSize(360, 360)
            lbl.setStyleSheet("background: #222; color: #888;")
            prev_row.addWidget(lbl)
        rv.addLayout(prev_row, 1)

        root.addWidget(controls)
        root.addWidget(right)
        root.setSizes([420, 860])

    # ---- helpers ----------------------------------------------------------

    def _slider(self, grid, row, name, lo, hi, val):
        lab = QLabel(name)
        val_lab = QLabel(str(val))
        sld = QSlider(Qt.Horizontal)
        sld.setRange(lo, hi)
        sld.setValue(val)
        sld.valueChanged.connect(lambda v, l=val_lab: l.setText(str(v)))
        grid.addWidget(lab, row, 0)
        grid.addWidget(sld, row, 1)
        grid.addWidget(val_lab, row, 2)
        return sld

    @staticmethod
    def _lab_to_rgb(L, a, b):
        px = np.array([[[L, a, b]]], dtype=np.uint8)
        b, g, r = cv2.cvtColor(px, cv2.COLOR_LAB2BGR)[0, 0]
        return int(r), int(g), int(b)

    def settings(self) -> Settings:
        return Settings(
            smoothing=self.sld_smooth.value() / 100,
            heal=self.sld_heal.value() / 100,
            dnb=self.sld_dnb.value() / 100,
            skin_tone=self.sld_tone.value() / 100,
            skin_tone_index=self.swatch_group.checkedId() if self.swatch_group.checkedId() >= 0 else 2,
        )

    def reshape(self) -> ReshapeSettings:
        return ReshapeSettings(
            forehead=self.sld_forehead.value(), eyes=self.sld_eyes.value(),
            chin=self.sld_chin.value(), ears=self.sld_ears.value())

    def upscale_cfg(self):
        factor = [1, 2, 4, 8][self.cmb_factor.currentIndex()]
        model = "swinir" if self.cmb_model.currentIndex() == 0 else "realesrgan"
        return factor, model

    def set_busy(self, busy: bool, msg: str = ""):
        for b in (self.btn_folder, self.btn_preview, self.btn_batch):
            b.setEnabled(not busy)
        if msg:
            self.status.setText(msg)

    def _show(self, bgr, label: QLabel):
        if bgr is None:
            return
        h, w = bgr.shape[:2]
        scale = min(1.0, 720 / max(h, w))
        disp = cv2.resize(bgr, (int(w * scale), int(h * scale))) if scale < 1 else bgr
        label.setPixmap(bgr_to_qpixmap(disp))

    # ---- actions ------------------------------------------------------------

    def pick_folder(self):
        d = QFileDialog.getExistingDirectory(self, "اختيار فولدر الصور")
        if not d:
            return
        self.files = sorted(p for p in Path(d).iterdir() if p.suffix.lower() in IMG_EXTS)
        self.listw.clear()
        for p in self.files:
            self.listw.addItem(p.name)
        self.status.setText(f"{len(self.files)} صورة")
        if self.files:
            self.listw.setCurrentRow(0)

    def load_current(self, row: int):
        if row < 0 or row >= len(self.files):
            return
        img = cv2.imread(str(self.files[row]), cv2.IMREAD_UNCHANGED)
        if img is None:
            self.status.setText("تعذر قراءة الصورة")
            return
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        self.current_image = img
        h, w = img.shape[:2]
        scale = min(1.0, PREVIEW_LONG_SIDE / max(h, w))
        self.preview_bgr = cv2.resize(img, (int(w * scale), int(h * scale))) if scale < 1 else img.copy()
        self._show(self.preview_bgr, self.lbl_before)
        self.lbl_after.setText("بعد")

    def run_preview(self):
        if self.preview_bgr is None:
            self.status.setText("اختار صورة الأول")
            return
        settings, reshape = self.settings(), self.reshape()
        factor, model = self.upscale_cfg()
        src = self.preview_bgr.copy()

        if factor > 1:
            # upscale preview: 100% crop so it finishes quickly
            h, w = src.shape[:2]
            side = min(UPSCALE_PREVIEW_CROP, h, w)
            y, x = (h - side) // 2, (w - side) // 2
            src = src[y:y + side, x:x + side]

        def fn(progress):
            return self.pipe.run_full(src, settings, reshape, factor, model, progress=progress)

        self.set_busy(True, "جاري المعاينة…")
        self.worker = Worker(fn)
        self.worker.progress.connect(lambda m: self.status.setText(m))
        self.worker.done.connect(self._preview_done)
        self.worker.failed.connect(self._failed)
        self.worker.start()

    def _preview_done(self, out):
        self._show(out, self.lbl_after)
        self.set_busy(False, "المعاينة جاهزة")
        self._warn_skipped()

    def _failed(self, tb: str):
        self.set_busy(False, "حصل خطأ")
        QMessageBox.critical(self, "خطأ", friendly_error(tb))

    def _warn_skipped(self):
        skipped = self.pipe.last_skipped
        if not skipped:
            return
        self.pipe.last_skipped = []
        QMessageBox.warning(
            self, "بعض الخطوات اتخطت",
            "الذاكرة مش كفاية لـ: " + "، ".join(skipped) + "\n\n"
            "باقي الأدوات اشتغلت عادي. اقفل لايت روم/فوتوشوب/كروم وجرب تاني، "
            "أو قلل قوة التنعيم.",
        )

    def run_batch(self):
        if not self.files:
            self.status.setText("اختار فولدر الأول")
            return
        settings, reshape = self.settings(), self.reshape()
        factor, model = self.upscale_cfg()
        as_jpg = self.chk_jpg.isChecked()
        out_dir = self.files[0].parent / "retouched"
        out_dir.mkdir(exist_ok=True)
        files = list(self.files)
        self.progress.setMaximum(len(files))
        self.progress.setValue(0)

        def fn(progress):
            done, failed = 0, []
            for i, p in enumerate(files, 1):
                try:
                    img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
                    if img is None:
                        failed.append(p.name)
                        continue
                    if img.ndim == 2:
                        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                    out = self.pipe.run_full(img, settings, reshape, factor, model, progress=progress)
                    suffix = ".jpg" if as_jpg else ".png"
                    params = [cv2.IMWRITE_JPEG_QUALITY, 100] if as_jpg else []
                    cv2.imwrite(str(out_dir / (p.stem + suffix)), out, params)
                    done += 1
                except Exception:
                    failed.append(p.name)
                progress.emit(f"PROGRESS:{i}")
            return done, failed

        self.set_busy(True, "جاري معالجة الفولدر…")
        self.worker = Worker(fn)
        def on_prog(m):
            if m.startswith("PROGRESS:"):
                self.progress.setValue(int(m.split(":")[1]))
            else:
                self.status.setText(m)
        self.worker.progress.connect(on_prog)
        def on_done(res):
            done, failed = res
            self.set_busy(False, f"خلص: {done} صورة في فولدر retouched" + (f" — فشل: {len(failed)}" if failed else ""))
            self._warn_skipped()
        self.worker.done.connect(on_done)
        self.worker.failed.connect(self._failed)
        self.worker.start()


def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
