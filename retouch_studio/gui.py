"""Retouch Studio GUI (Arabic, RTL) - PySide6.

Sections: retouch sliders, skin-tone swatches, reshape sliders, upscale,
batch folder processing with progress, per-photo before/after preview.
"""

from __future__ import annotations

import sys
import traceback
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal, QSettings, QRectF, QTimer, QSize
from PySide6.QtGui import QImage, QPixmap, QColor, QPainter, QIcon
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QSlider, QListWidget, QFileDialog, QProgressBar,
    QComboBox, QButtonGroup, QGroupBox, QMessageBox, QCheckBox, QSplitter,
    QScrollArea, QFrame, QSizePolicy, QGraphicsView, QGraphicsScene,
    QGraphicsPixmapItem, QDialog, QToolButton,
)
from PIL import Image, ImageOps

from .engine import Engine, Settings, SKIN_TONE_SWATCHES, find_models_dir
from .reshape import FaceWarper, ReshapeSettings
from .upscale import Upscaler
from .defects import (
    DefectChoice, apply as apply_defects, candidate_amounts, region_box,
    pick_main_face, whiten_teeth, clear_eye_whites,
)
from .chin import lift_fold
from .clothes import smooth_clothes
from .oldphoto import restore as restore_old
from .colour import Colouriser
from .deblur import deblur as restormer_deblur
from .teeth import reconstruct as reconstruct_teeth

TEETH_RESTORE_ENABLED = False   # tooth repair does not clearly beat the original yet
COLOUR_ENABLED = True    # DeOldify (Artistic) colourisation, see retouch_studio/colour.py

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
PREVIEW_LONG_SIDE = 2000
UPSCALE_PREVIEW_CROP = 280  # upscale preview shows a 100% crop, not the whole frame


def load_image(path: Path):
    """Read an image with its EXIF orientation applied.

    cv2.imread ignores the EXIF orientation tag, which is why portrait shots
    from a camera came in rotated. Pillow transposes the pixels and hands back
    EXIF without the orientation tag, so the saved copy is upright too.
    Returns (bgr, exif_bytes) or (None, None) when the file cannot be read.
    """
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode not in ("RGB", "L"):
                im = im.convert("RGB")
            try:
                exif_bytes = im.getexif().tobytes() or None
            except Exception:
                exif_bytes = None
            arr = np.array(im)
        if arr.ndim == 2:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR), exif_bytes
        return np.ascontiguousarray(arr[:, :, ::-1]), exif_bytes
    except Exception:
        pass
    bgr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if bgr is None:
        return None, None
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    return bgr, None


def save_image(path: Path, bgr: np.ndarray, exif_bytes, as_jpg: bool) -> None:
    """Save at full quality, keeping the original EXIF."""
    im = Image.fromarray(np.ascontiguousarray(bgr[:, :, ::-1]))
    if as_jpg:
        kwargs = {"quality": 100, "subsampling": 0}
        if exif_bytes:
            kwargs["exif"] = exif_bytes
        im.save(path, **kwargs)
        return
    try:
        im.save(path, exif=exif_bytes or b"")
    except Exception:
        im.save(path)


class ImageView(QGraphicsView):
    """One side of the before/after pair, with wheel zoom and drag-to-pan.

    Zoom and pan are mirrored to the twin view, so both show the same region
    at the same scale and the difference is visible at pixel level.
    """

    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._user_zoomed = False
        self._item = QGraphicsPixmapItem()
        self._item.setTransformationMode(Qt.FastTransformation)
        self._scene.addItem(self._item)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setRenderHint(QPainter.SmoothPixmapTransform, False)
        self.setAlignment(Qt.AlignCenter)
        self.setBackgroundBrush(QColor("#222222"))
        self.setFrameShape(QFrame.NoFrame)
        self.setMinimumSize(200, 200)
        for bar in (self.horizontalScrollBar(), self.verticalScrollBar()):
            bar.valueChanged.connect(self.changed)

    def has_image(self) -> bool:
        return not self._item.pixmap().isNull()

    def image_size(self):
        return self._item.pixmap().size()

    def set_image(self, bgr: np.ndarray):
        pm = bgr_to_qpixmap(bgr)
        self._item.setPixmap(pm)
        self._scene.setSceneRect(QRectF(pm.rect()))
        self._user_zoomed = False
        self.fit()
        # a view that has not been laid out yet fits against a 0 px viewport and
        # would leave the photo as a tiny tile in the corner: fit again once the
        # layout has run, but never over a zoom the user asked for
        QTimer.singleShot(0, self._fit_if_not_zoomed)

    def clear_image(self):
        self._item.setPixmap(QPixmap())
        self.resetTransform()

    def fit(self):
        """Show the whole image (the ملاءمة button)."""
        self._user_zoomed = False
        self._apply_fit()

    def _fit_if_not_zoomed(self):
        if not self._user_zoomed:
            self._apply_fit()

    def _apply_fit(self):
        if not self.has_image():
            return
        vp = self.viewport()
        if vp.width() < 40 or vp.height() < 40:
            QTimer.singleShot(50, self._fit_if_not_zoomed)
            return
        self.resetTransform()
        self.fitInView(self._item, Qt.KeepAspectRatio)
        self.changed.emit()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # keep the photo fitted while the window is resized, unless the user has
        # zoomed or panned deliberately
        if not self._user_zoomed:
            self._apply_fit()

    def actual_size(self):
        """1 image pixel = 1 screen pixel."""
        if not self.has_image():
            return
        self._user_zoomed = True
        self.resetTransform()
        self.changed.emit()

    def wheelEvent(self, event):
        if not self.has_image():
            return
        step = 1.25 if event.angleDelta().y() > 0 else 1 / 1.25
        self._user_zoomed = True
        self.scale(step, step)
        self.changed.emit()
        event.accept()

    def apply_from(self, other: "ImageView"):
        self.setTransform(other.transform())
        self.horizontalScrollBar().setValue(other.horizontalScrollBar().value())
        self.verticalScrollBar().setValue(other.verticalScrollBar().value())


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


def fit_pixmap(bgr: np.ndarray, max_w: int, max_h: int) -> QPixmap:
    """Scale a crop to fit a thumbnail box, keeping its aspect."""
    h, w = bgr.shape[:2]
    if h <= 0 or w <= 0:
        return bgr_to_qpixmap(bgr)
    scale = min(max_w / w, max_h / h)
    interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    out = cv2.resize(bgr, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                     interpolation=interp)
    return bgr_to_qpixmap(out)


class CandidateDialog(QDialog):
    """Five strengths of one defect fix, side by side, plus the untouched original."""

    CAPTIONS = ["1 أخف", "2", "3 متوسط", "4", "5 الأقوى"]

    def __init__(self, title: str, before: np.ndarray, crops, amounts, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setLayoutDirection(Qt.RightToLeft)
        self.chosen = 0.0

        lay = QVBoxLayout(self)
        hint = QLabel("نفس المنطقة بالظبط في الخمسة، الفرق في القوة بس. دوس على اللي يعجبك.")
        hint.setWordWrap(True)
        lay.addWidget(hint)

        row = QHBoxLayout()
        row.setSpacing(8)

        def card(img, caption, value):
            btn = QToolButton()
            btn.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
            btn.setIcon(QIcon(fit_pixmap(img, 150, 130)))
            btn.setIconSize(QSize(150, 130))
            btn.setText(caption)
            btn.setMinimumWidth(160)
            btn.clicked.connect(lambda _=False, v=value: self._pick(v))
            return btn

        row.addWidget(card(before, "بدون", 0.0))
        for cap, img, a in zip(self.CAPTIONS, crops, amounts):
            row.addWidget(card(img, cap, a))
        lay.addLayout(row)

        cancel = QPushButton("إلغاء")
        cancel.clicked.connect(self.reject)
        lay.addWidget(cancel, 0, Qt.AlignLeft)

    def _pick(self, value):
        self.chosen = float(value)
        self.accept()



class Cancelled(Exception):
    """Raised from a progress callback when the user presses cancel."""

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
        except Cancelled:
            self.failed.emit("CANCELLED")
        except Exception:
            self.failed.emit(traceback.format_exc())


class Pipeline:
    """Lazily owned engine pieces shared by preview and batch."""

    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self._engine = None
        self._warper = None
        self._upscalers = {}
        self._colouriser = None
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

    @property
    def colouriser(self) -> Colouriser:
        if self._colouriser is None:
            self._colouriser = Colouriser(self.model_dir / "deoldify_artistic.onnx")
        return self._colouriser

    def release_all(self):
        if self._engine is not None:
            self._engine.release_all()

    def face_landmarks(self, bgr: np.ndarray):
        """The main face's landmarks in pixel coordinates, or None."""
        faces = self.warper.landmarks(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return pick_main_face(faces)

    def run_full(self, bgr, settings: Settings, reshape: ReshapeSettings,
                 upscale: int, upscale_model: str, progress=None,
                 keep_loaded: bool = False, defects=None, clothes: float = 0.0,
                 old_photo: float = 0.0, colour: float = 0.0,
                 colour_warmth: float = 0.0, teeth: float = 0.0,
                 deblur: float = 0.0) -> np.ndarray:
        if deblur > 0:
            bgr = restormer_deblur(bgr, deblur, self.model_dir / "restormer_deblur.onnx",
                                   progress=progress)
        if old_photo > 0:
            if progress:
                progress("ترميم الصورة القديمة")
            bgr = restore_old(bgr, old_photo)
        if colour > 0:
            if progress:
                progress("تلوين الصورة")
            bgr = self.colouriser.colourise(bgr, colour, colour_warmth)
        out = self.engine.process(bgr, settings, progress=progress, keep_loaded=keep_loaded)
        self.last_skipped = list(self.engine.skipped)
        if teeth > 0 or (defects is not None and defects.active()) or clothes > 0:
            if progress:
                progress("معالجة العيوب والملابس")
            pts = self.face_landmarks(out)
            if pts is not None:
                if defects is not None and defects.active():
                    out = apply_defects(out, pts, defects)
                if teeth > 0:
                    if progress:
                        progress("ترميم الأسنان")
                    out = reconstruct_teeth(out, pts, teeth)
                if clothes > 0:
                    out = smooth_clothes(out, pts, clothes,
                                         model_dir=self.model_dir)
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
        self._fit_to_screen()
        self.qsettings = QSettings("bakkar", "retouch-studio")

        model_dir = find_models_dir()
        self.pipe = Pipeline(model_dir)
        self.files: list[Path] = []
        self.current_image = None  # full-res ndarray of selected file
        self.preview_bgr = None    # downscaled preview ndarray
        self.worker = None
        self.current_exif = None
        self.out_dir = None
        self._syncing = False
        self.defect_choice = DefectChoice()
        self.old_amount = 0.0
        self.colour_amount = 0.0
        self.teeth_amount = 0.0

        root = QSplitter(Qt.Horizontal)
        self.setCentralWidget(root)

        # ---- left: open buttons on top, scrollable controls, actions at the bottom ----
        controls = QWidget()
        cv = QVBoxLayout(controls)
        cv.setContentsMargins(6, 6, 6, 6)
        cv.setSpacing(6)

        open_row = QHBoxLayout()
        self.btn_open = QPushButton("فتح صورة…")
        self.btn_open.clicked.connect(self.open_file)
        self.btn_folder = QPushButton("فتح فولدر…")
        self.btn_folder.clicked.connect(self.pick_folder)
        open_row.addWidget(self.btn_open)
        open_row.addWidget(self.btn_folder)
        cv.addLayout(open_row)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = QWidget()
        iv = QVBoxLayout(inner)
        iv.setContentsMargins(0, 0, 0, 0)

        grp = QGroupBox("الريتاتش")
        g = QGridLayout(grp)
        self.sld_smooth = self._slider(g, 0, "تنعيم البشرة", 0, 100, 70)
        self.sld_heal = self._slider(g, 1, "إزالة الحبوب", 0, 100, 50)
        self.sld_dnb = self._slider(g, 2, "دودج وبيرن", 0, 100, 35)
        self.sld_tone = self._slider(g, 3, "توحيد لون البشرة", 0, 100, 0)
        self.sld_texture = self._slider(g, 4, "نسيج البشرة", 0, 100, 30)
        self.sld_clothes = self._slider(g, 5, "تنعيم الملابس", 0, 100, 0)
        self.sld_clothes.setToolTip("بينعّم تجاعيد القماش بس، وبيسيب الوش والبشرة والقصّات زي ما هي")
        self.sld_texture.setToolTip("يعيد ملمس البشرة والمسام، خصوصًا لو الصورة ناعمة أو الجودة مش واضحة")
        sw_grid = QGridLayout()
        sw_grid.setSpacing(2)
        self.swatch_group = QButtonGroup(self)
        self.swatches = []
        for i, (name, (L, a, b)) in enumerate(SKIN_TONE_SWATCHES):
            btn = QPushButton(name)
            btn.setCheckable(True)
            btn.setMinimumWidth(0)
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            r, gg, bb = self._lab_to_rgb(L, a, b)
            btn.setStyleSheet(f"background-color: rgb({r},{gg},{bb}); color: white; font-weight: bold;")
            self.swatch_group.addButton(btn, i)
            sw_grid.addWidget(btn, i // 3, i % 3)
            self.swatches.append(btn)
        self.swatches[2].setChecked(True)
        g.addLayout(sw_grid, 6, 0, 1, 3)
        iv.addWidget(grp)

        self.grp_defects = grp_d = QGroupBox("معالجة العيوب — 5 نتايج تختار منهم")
        gd = QGridLayout(grp_d)
        self.btn_teeth = QPushButton("تبييض الأسنان…")
        self.btn_teeth.setToolTip("5 درجات تبييض، تختار اللي يعجبك وتشوفه على الصورة")
        self.btn_teeth.clicked.connect(lambda: self.pick_candidates("teeth"))
        self.btn_eyes = QPushButton("تبييض العيون…")
        self.btn_eyes.setToolTip("5 درجات لتصفية بياض العين، تختار اللي يعجبك")
        self.btn_eyes.clicked.connect(lambda: self.pick_candidates("eyes"))
        self.btn_chin = QPushButton("الذقن المزدوج…")
        self.btn_chin.setToolTip("5 درجات ترفع الطية تحت الدقن وتشيل ظلها")
        self.btn_chin.clicked.connect(lambda: self.pick_candidates("chin"))
        self.btn_old = QPushButton("ترميم صورة قديمة…")
        self.btn_old.setToolTip("بشيل الاصفرار والبهتان والتراب من الصور القديمة، 5 درجات")
        self.btn_old.clicked.connect(lambda: self.pick_candidates("old"))
        self.btn_teeth_restore = QPushButton("ترميم الأسنان…")
        self.btn_teeth_restore.setToolTip(
            "بيسدّ التسوس والكسر الصغير في الضرس ويساوي أطوال الأسنان، 5 درجات")
        self.btn_teeth_restore.clicked.connect(lambda: self.pick_candidates("teeth_restore"))
        self.btn_teeth_restore.setVisible(TEETH_RESTORE_ENABLED)
        gd.addWidget(self.btn_teeth, 0, 0)
        gd.addWidget(self.btn_eyes, 0, 1)
        gd.addWidget(self.btn_chin, 1, 0)
        gd.addWidget(self.btn_old, 1, 1)
        gd.addWidget(self.btn_teeth_restore, 2, 0, 1, 2)
        self.lbl_defects = QLabel("الأسنان: بدون — العيون: بدون — الذقن: بدون")
        self.lbl_defects.setWordWrap(True)
        gd.addWidget(self.lbl_defects, 3, 0, 1, 2)
        iv.addWidget(grp_d)

        # Colourisation: DeOldify (Artistic, MIT), CPU, about 9 s per photo and 1.4 GB RAM.
        grp_b = QGroupBox("فك الغبش (Deblur)")
        gb = QGridLayout(grp_b)
        self.sld_deblur = self._slider(gb, 0, "قوة فك الغبش", 0, 100, 0)
        self.sld_deblur.setToolTip(
            "بيشيل غبش الحركة (اهتزاز الكاميرا) بنموذج Restormer. صفر = مطفي. "
            "بطيء: كل صورة ميجابكسل بياخد من نص دقيقة لدقيقة ونص، اضغط «معاينة» تشوف النتيجة")
        note = QLabel("بطيء شوية على الأجهزة العادية، مناسب للغبش الخفيف والمتوسط")
        note.setWordWrap(True)
        note.setStyleSheet("color: #666;")
        gb.addWidget(note, 1, 0, 1, 3)
        iv.addWidget(grp_b)

        grp_c = QGroupBox("تلوين صورة أبيض وأسود (Colourise)")
        grp_c.setVisible(COLOUR_ENABLED)
        gc = QGridLayout(grp_c)
        self.btn_colour = QPushButton("Colourise — تلوين الصورة…")
        self.btn_colour.setToolTip("5 درجات تلوين، تختار اللي يعجبك وتشوفه على الصورة")
        self.btn_colour.clicked.connect(lambda: self.pick_candidates("colour"))
        gc.addWidget(self.btn_colour, 0, 0, 1, 3)
        self.sld_colour = self._slider(gc, 1, "قوة اللون", 0, 100, 0)
        self.sld_colour.setToolTip("صفر = بدون تلوين، 100 = اللون الكامل اللي اختارته")
        self.sld_warm = self._slider(gc, 2, "دفء اللون", -100, 100, 40)
        self.sld_warm.setToolTip(
            "بيعدّل درجة حرارة اللون: موجب = أدفأ (بشرة طبيعية)، سالب = أبرد. "
            "بيتطبّق على الصورة على طول من غير ما تعيد التلوين")
        self.sld_colour.valueChanged.connect(self._colour_slider_moved)
        self.sld_warm.valueChanged.connect(self._colour_slider_moved)
        iv.addWidget(grp_c)

        grp2 = QGroupBox("إعادة التشكيل (صفر = بدون تغيير)")
        g2 = QGridLayout(grp2)
        self.sld_forehead = self._slider(g2, 0, "الجبهة", -100, 100, 0)
        self.sld_eyes = self._slider(g2, 1, "العيون", -100, 100, 0)
        self.sld_chin = self._slider(g2, 2, "الذقن", -100, 100, 0)
        self.sld_ears = self._slider(g2, 3, "الأذن", -100, 100, 0)
        self.sld_nose = self._slider(g2, 4, "عرض الأنف", -100, 100, 0)
        self.sld_nose.setToolTip("سالب = أنف أضيق، موجب = أعرض. التغيير بيتوزع على فتحتي الأنف والطرف.")
        iv.addWidget(grp2)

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
        iv.addWidget(grp3)

        self.chk_jpg = QCheckBox("حفظ JPG بدل PNG (PNG بدون أي فقد هو الافتراضي)")
        iv.addWidget(self.chk_jpg)
        iv.addStretch(1)

        scroll.setWidget(inner)
        self.scroll = scroll
        cv.addWidget(scroll, 1)

        act_row = QGridLayout()
        act_row.setSpacing(4)
        self.btn_preview = QPushButton("معاينة")
        self.btn_preview.clicked.connect(self.run_preview)
        self.btn_save = QPushButton("حفظ النتيجة…")
        self.btn_save.clicked.connect(self.save_result)
        self.btn_batch = QPushButton("معالجة الفولدر")
        self.btn_batch.clicked.connect(self.run_batch)
        self.btn_region = QPushButton("معاينة منطقة")
        self.btn_region.setToolTip("معاينة سريعة لمنطقة صغيرة بدل الصورة كلها")
        self.btn_region.clicked.connect(self.run_region_preview)
        self.btn_cancel = QPushButton("إلغاء")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.cancel_work)
        # two rows: five buttons in one row get clipped on a 1366-wide screen
        act_row.addWidget(self.btn_preview, 0, 0)
        act_row.addWidget(self.btn_region, 0, 1)
        act_row.addWidget(self.btn_cancel, 0, 2)
        act_row.addWidget(self.btn_save, 1, 0)
        act_row.addWidget(self.btn_batch, 1, 1, 1, 2)
        cv.addLayout(act_row)

        self.lbl_out = QLabel("مكان الحفظ: تلقائي بجانب الصور")
        self.lbl_out.setWordWrap(True)
        cv.addWidget(self.lbl_out)

        self.progress = QProgressBar()
        self.progress.setMaximumHeight(14)
        cv.addWidget(self.progress)
        self.status = QLabel("جاهز")
        self.status.setWordWrap(True)
        cv.addWidget(self.status)

        # ---- right: file list + preview ----
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(6, 6, 6, 6)
        self.listw = QListWidget()
        self.listw.currentRowChanged.connect(self.load_current)
        self.listw.setMaximumHeight(150)
        rv.addWidget(self.listw)
        zoom_row = QHBoxLayout()
        self.btn_fit = QPushButton("ملاءمة")
        self.btn_fit.clicked.connect(self.fit_views)
        self.btn_100 = QPushButton("100%")
        self.btn_100.clicked.connect(self.actual_size_views)
        self.lbl_zoom = QLabel("عجلة الماوس للتقريب، واسحب بالماوس للتحريك")
        self.lbl_zoom.setStyleSheet("color: #666;")
        zoom_row.addWidget(self.btn_fit)
        zoom_row.addWidget(self.btn_100)
        zoom_row.addWidget(self.lbl_zoom, 1)
        rv.addLayout(zoom_row)

        prev_row = QHBoxLayout()
        self.view_before = ImageView()
        self.view_after = ImageView()
        for title, view in (("قبل", self.view_before), ("بعد", self.view_after)):
            col = QVBoxLayout()
            head = QLabel(title)
            head.setAlignment(Qt.AlignCenter)
            col.addWidget(head)
            col.addWidget(view, 1)
            prev_row.addLayout(col, 1)
        self.view_before.changed.connect(
            lambda: self._sync_views(self.view_before, self.view_after))
        self.view_after.changed.connect(
            lambda: self._sync_views(self.view_after, self.view_before))
        rv.addLayout(prev_row, 1)

        root.addWidget(controls)
        root.addWidget(right)
        root.setSizes([380, 820])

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
            skin_texture=self.sld_texture.value() / 100,
        )

    def reshape(self) -> ReshapeSettings:
        return ReshapeSettings(
            forehead=self.sld_forehead.value(), eyes=self.sld_eyes.value(),
            chin=self.sld_chin.value(), ears=self.sld_ears.value(),
            nose=self.sld_nose.value())

    def upscale_cfg(self):
        factor = [1, 2, 4, 8][self.cmb_factor.currentIndex()]
        model = "swinir" if self.cmb_model.currentIndex() == 0 else "realesrgan"
        return factor, model

    def _fit_to_screen(self):
        """Open at a size that fits the laptop screen, not a fixed 1280x800."""
        self.setMinimumSize(860, 540)
        screen = QApplication.primaryScreen()
        if screen is None:
            self.resize(1180, 740)
            return
        avail = screen.availableGeometry()
        self.resize(max(860, min(1280, avail.width() - 60)),
                    max(540, min(860, avail.height() - 60)))

    def set_busy(self, busy: bool, msg: str = ""):
        for b in (self.btn_open, self.btn_folder, self.btn_preview,
                  self.btn_region, self.btn_save, self.btn_batch):
            b.setEnabled(not busy)
        self.btn_cancel.setEnabled(busy)
        if msg:
            self.status.setText(msg)

    def _show(self, bgr, view: ImageView):
        if bgr is None:
            return
        view.set_image(bgr)

    def _sync_views(self, src: ImageView, dst: ImageView):
        if self._syncing or not src.has_image() or not dst.has_image():
            return
        if src.image_size() != dst.image_size():
            return  # e.g. the upscale crop preview: sizes differ, do not force
        self._syncing = True
        try:
            dst.apply_from(src)
        finally:
            self._syncing = False

    def fit_views(self):
        self.view_before.fit()
        self.view_after.fit()
        self._sync_views(self.view_before, self.view_after)

    def actual_size_views(self):
        self.view_before.actual_size()
        self.view_after.actual_size()
        self._sync_views(self.view_before, self.view_after)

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
        img, exif = load_image(self.files[row])
        if img is None:
            self.status.setText("تعذر قراءة الصورة")
            return
        self.current_exif = exif
        self.current_image = img
        h, w = img.shape[:2]
        scale = min(1.0, PREVIEW_LONG_SIDE / max(h, w))
        self.preview_bgr = cv2.resize(img, (int(w * scale), int(h * scale))) if scale < 1 else img.copy()
        self._show(self.preview_bgr, self.view_before)
        self.view_after.clear_image()

    def open_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "فتح صورة", str(Path.home()),
            "صور (*.jpg *.jpeg *.png *.tif *.tiff *.webp *.bmp)")
        if not path:
            return
        self.files = [Path(path)]
        self.listw.clear()
        self.listw.addItem(self.files[0].name)
        self.listw.setCurrentRow(0)

    def _ask_out_dir(self, default: Path):
        start = self.out_dir or default
        chosen = QFileDialog.getExistingDirectory(self, "مكان حفظ الصور", str(start))
        if not chosen:
            return None
        self.out_dir = Path(chosen)
        self.lbl_out.setText(f"مكان الحفظ: {self.out_dir}")
        return self.out_dir

    def save_result(self):
        """Process the selected photo at full resolution and save it to disk."""
        if self.current_image is None or not self.files:
            self.status.setText("افتح صورة الأول")
            return
        out_dir = self._ask_out_dir(self.files[0].parent)
        if out_dir is None:
            return
        settings, reshape = self.settings(), self.reshape()
        factor, model = self.upscale_cfg()
        as_jpg = self.chk_jpg.isChecked()
        src = self.current_image
        exif = self.current_exif
        suffix = ".jpg" if as_jpg else ".png"
        dst = out_dir / f"{self.files[0].stem}_retouched{suffix}"

        def fn(progress):
            out = self.pipe.run_full(src, settings, reshape, factor, model,
                                     progress=progress, defects=self.defect_choice,
                                     clothes=self.sld_clothes.value() / 100.0,
                                     old_photo=self.old_amount,
                                     colour=self.colour_amount,
                                     colour_warmth=self.sld_warm.value() / 100.0,
                                     teeth=self.teeth_amount,
                                     deblur=self.sld_deblur.value() / 100.0)
            save_image(dst, out, exif, as_jpg)
            return dst

        self.set_busy(True, "جاري المعالجة والحفظ…")
        self.worker = Worker(fn)
        self.worker.progress.connect(lambda m: self.status.setText(m))
        self.worker.done.connect(self._save_done)
        self.worker.failed.connect(self._failed)
        self.worker.start()

    def _save_done(self, dst: Path):
        self.set_busy(False, f"اتحفظت: {dst.name}\n{dst.parent}")
        self._warn_skipped()

    MAX_OUTPUT_PIXELS = 80_000_000  # ~240 MB per frame at 3 bytes/pixel

    def _too_big(self, shape, factor: int) -> bool:
        h, w = shape[:2]
        out_px = w * factor * h * factor
        if out_px <= self.MAX_OUTPUT_PIXELS:
            return False
        QMessageBox.warning(
            self, "التكبير كبير أوي",
            f"الصورة كلها بتكبير ×{factor} هتبقى {w * factor}×{h * factor} "
            f"({out_px / 1e6:.0f} ميجابكسل)، وده أكبر من اللي الجهاز يقدر عليه بأمان.\n"
            f"جرّب تكبير ×2، أو استخدم «معاينة منطقة» الأول.")
        return True

    # ---- defect fixes: five candidates per fix --------------------------

    def _defect_pts(self):
        if self.preview_bgr is None:
            return None
        try:
            return self.pipe.face_landmarks(self.preview_bgr)
        except Exception:
            return None

    def _update_defect_label(self):
        def fmt(v):
            return "بدون" if v <= 0 else f"{int(round(v * 5))}/5"

        self.lbl_defects.setText(
            f"الأسنان: {fmt(self.defect_choice.teeth)} — العيون: {fmt(self.defect_choice.eyes)}"
            f" — الذقن: {fmt(self.defect_choice.chin)}")

    def pick_candidates(self, kind: str):
        """Run the five strengths, show them as crops, keep the one he picks."""
        if self.preview_bgr is None:
            self.status.setText("افتح صورة الأول")
            return
        if self.worker is not None and self.worker.isRunning():
            self.status.setText("استنى العملية اللي شغالة تخلص الأول")
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            pts = self._defect_pts()
        finally:
            QApplication.restoreOverrideCursor()
        if pts is None:
            QMessageBox.warning(
                self, "مش لاقي وش",
                "مش قادر أحدد ملامح الوش في الصورة دي، فمش هعرف أستهدف الأسنان "
                "أو العيون من غير ما ألمس باقي الصورة.")
            return

        base = self.preview_bgr
        if kind in ("old", "colour"):
            y0, x0 = 0, 0
            y1, x1 = base.shape[:2]
        else:
            x0, y0, x1, y1 = region_box(base, pts, kind)
        before = base[y0:y1, x0:x1].copy()
        amounts = candidate_amounts(5)
        if kind == "colour":
            warm = self.sld_warm.value() / 100.0
            try:
                colouriser = self.pipe.colouriser
            except Exception:
                QMessageBox.warning(
                    self, "نموذج التلوين مش موجود",
                    "ملف التلوين (deoldify_artistic.onnx) مش موجود جنب البرنامج، "
                    "فمش هقدر ألوّن الصورة.")
                return
            crops = [self._colour_call(base, a, warm)[y0:y1, x0:x1].copy()
                     for a in amounts]
        elif kind == "teeth_restore":
            crops = [reconstruct_teeth(base, pts, a)[y0:y1, x0:x1].copy()
                     for a in amounts]
        elif kind == "old":
            crops = [restore_old(base, a)[y0:y1, x0:x1].copy() for a in amounts]
        else:
            fix = {"teeth": whiten_teeth, "eyes": clear_eye_whites,
                   "chin": lift_fold}[kind]
            crops = [fix(base, pts, a)[y0:y1, x0:x1].copy() for a in amounts]
        title = {"teeth": "تبييض الأسنان — اختار من 5",
                 "eyes": "تبييض العيون — اختار من 5",
                 "chin": "الذقن المزدوج — اختار من 5",
                 "old": "ترميم صورة قديمة — اختار من 5",
                 "colour": "تلوين صورة أبيض وأسود — اختار من 5",
                 "teeth_restore": "ترميم الأسنان — اختار من 5"}[kind]
        dlg = CandidateDialog(title, before, crops, amounts, self)
        if dlg.exec() != QDialog.Accepted:
            self.status.setText("زي ما هي، مفيش تغيير")
            return
        if kind == "teeth_restore":
            self.teeth_amount = dlg.chosen
            self._refresh_teeth_preview(pts)
        elif kind == "colour":
            self.colour_amount = dlg.chosen
            self._syncing = True
            self.sld_colour.setValue(int(round(dlg.chosen * 100)))
            self._syncing = False
            self._refresh_colour_preview()
        elif kind == "old":
            self.old_amount = dlg.chosen
            self._refresh_old_preview()
        else:
            setattr(self.defect_choice, kind, dlg.chosen)
            self._update_defect_label()
            self._refresh_defect_preview(pts)
        if dlg.chosen <= 0:
            self.status.setText("اتشال التعديل، رجعنا لبدون")
        else:
            self.status.setText(
                "دي معاينة العيوب بس — اضغط «معاينة» تشوف الصورة كاملة بكل الإعدادات")

    def _refresh_teeth_preview(self, pts=None):
        """Show the picked tooth reconstruction on the preview at once."""
        if self.preview_bgr is None:
            return
        if self.teeth_amount <= 0:
            self.view_after.set_image(self.preview_bgr)
            return
        if pts is None:
            pts = self._defect_pts()
        if pts is None:
            return
        self._show(reconstruct_teeth(self.preview_bgr, pts, self.teeth_amount),
                   self.view_after)
        self.status.setText(
            "دي معاينة ترميم الأسنان بس — اضغط «معاينة» تشوف الصورة كاملة بكل الإعدادات")

    def _colour_slider_moved(self, _value=None):
        """A colour slider moved: retint the preview without re-running the pipeline."""
        if self._syncing:
            return
        self.colour_amount = self.sld_colour.value() / 100.0
        self._refresh_colour_preview()

    def _colour_call(self, bgr, amount, warm):
        """Run the colouriser; the first call per photo takes about 9 s on CPU, so say so."""
        col = self.pipe.colouriser
        first = col._key is None or col._key[0] != bgr.shape
        if first:
            self.status.setText("جاري التلوين… (حوالي 10 ثواني، استنى شوية)")
            QApplication.setOverrideCursor(Qt.WaitCursor)
            QApplication.processEvents()
        try:
            return col.colourise(bgr, amount, warm)
        finally:
            if first:
                QApplication.restoreOverrideCursor()

    def _refresh_colour_preview(self):
        """Show the picked tint at once, so the sliders feel live."""
        if self.preview_bgr is None:
            return
        if self.colour_amount <= 0:
            self.view_after.set_image(self.preview_bgr)
            self.status.setText("التلوين متوقف، الصورة زي ما هي")
            return
        try:
            out = self._colour_call(
                self.preview_bgr, self.colour_amount, self.sld_warm.value() / 100.0)
        except Exception:
            self.status.setText("نموذج التلوين مش موجود")
            return
        self._show(out, self.view_after)
        self.status.setText(
            "دي معاينة التلوين بس — اضغط «معاينة» تشوف الصورة كاملة بكل الإعدادات")

    def _refresh_old_preview(self):
        """Show the picked restoration on the preview at once."""
        if self.preview_bgr is None:
            return
        if self.old_amount <= 0:
            self.view_after.set_image(self.preview_bgr)
            return
        self._show(restore_old(self.preview_bgr, self.old_amount), self.view_after)

    def _refresh_defect_preview(self, pts=None):
        """Show the picked fix on the preview at once, without the full pipeline."""
        if self.preview_bgr is None:
            return
        if not self.defect_choice.active():
            self.view_after.set_image(self.preview_bgr)
            return
        if pts is None:
            pts = self._defect_pts()
        if pts is None:
            return
        self._show(apply_defects(self.preview_bgr, pts, self.defect_choice), self.view_after)

    def run_preview(self):
        """Preview the whole frame, upscaled when the factor is above 1."""
        if self.preview_bgr is None:
            self.status.setText("اختار صورة الأول")
            return
        settings, reshape = self.settings(), self.reshape()
        factor, model = self.upscale_cfg()
        src = self.preview_bgr.copy()
        self._preview_factor = factor
        self._preview_region = None
        if factor > 1 and self._too_big(src.shape, factor):
            return
        # both panels show the whole photo, so the framing never changes
        self.view_before.set_image(src)
        self._start_preview(src, settings, reshape, factor, model,
                            "جاري التكبير والمعاينة…" if factor > 1 else "جاري المعاينة…")

    def run_region_preview(self):
        """Optional quick look: one small region, before and after."""
        if self.preview_bgr is None:
            self.status.setText("اختار صورة الأول")
            return
        settings, reshape = self.settings(), self.reshape()
        factor, model = self.upscale_cfg()
        src = self.preview_bgr.copy()
        self._preview_factor = factor
        if factor > 1:
            h, w = src.shape[:2]
            side = min(UPSCALE_PREVIEW_CROP, h, w)
            y, x = (h - side) // 2, (w - side) // 2
            region = src[y:y + side, x:x + side]
            self._preview_region = region.copy()
            src = region
        self.view_before.set_image(src)
        self._start_preview(src, settings, reshape, factor, model, "جاري معاينة المنطقة…")

    def _start_preview(self, src, settings, reshape, factor, model, msg):
        self._cancel = False
        self._t0 = time.time()
        self.progress.setMaximum(0)
        self.progress.setValue(0)

        def fn(progress):
            return self.pipe.run_full(src, settings, reshape, factor, model,
                                      progress=progress, defects=self.defect_choice,
                                      clothes=self.sld_clothes.value() / 100.0,
                                      old_photo=self.old_amount,
                                      colour=self.colour_amount,
                                      colour_warmth=self.sld_warm.value() / 100.0,
                                      teeth=self.teeth_amount,
                                     deblur=self.sld_deblur.value() / 100.0)

        self.set_busy(True, msg)
        self.worker = Worker(fn)
        self.worker.progress.connect(self._on_progress)
        self.worker.done.connect(self._preview_done)
        self.worker.failed.connect(self._failed)
        self.worker.start()

    def _on_progress(self, msg: str):
        if msg.startswith("upscale tile"):
            try:
                done, total = msg.split()[-1].split("/")
                done, total = int(done), int(total)
            except Exception:
                self.status.setText(msg)
                return
            self.progress.setMaximum(total)
            self.progress.setValue(done)
            elapsed = time.time() - self._t0
            left = (elapsed / max(1, done)) * (total - done)
            self.status.setText(
                f"التكبير ×{self._preview_factor}: {done}/{total} — "
                f"باقي حوالي {max(1, int(left))} ثانية")
            if self._cancel:
                raise Cancelled()
            return
        self.status.setText(msg)
        if self._cancel:
            raise Cancelled()

    def cancel_work(self):
        self._cancel = True
        self.status.setText("بوقف بعد الجزء الحالي…")

    def _preview_done(self, out):
        self._show(out, self.view_after)
        self.fit_views()
        self.set_busy(False, "المعاينة جاهزة")
        self.progress.setMaximum(1)
        self.progress.setValue(1)
        factor = getattr(self, "_preview_factor", 1)
        region = getattr(self, "_preview_region", None)
        if factor > 1 and self.current_image is not None:
            oh, ow = out.shape[:2]
            fh, fw = self.current_image.shape[:2]
            if region is not None:
                rh, rw = region.shape[:2]
                self.status.setText(
                    f"معاينة منطقة {rw}×{rh} بتكبير ×{factor} = {ow}×{oh}، "
                    f"والملف النهائي {fw * factor}×{fh * factor}")
            else:
                self.status.setText(
                    f"الصورة كاملة بعد التكبير ×{factor}: {ow}×{oh} "
                    f"(كانت {fw}×{fh}) — المحفوظ بنفس الحجم الكبير")
        self._warn_skipped()

    def _failed(self, tb: str):
        self.progress.setMaximum(1)
        self.progress.setValue(0)
        if tb == "CANCELLED":
            self.set_busy(False, "اتلغى — الصورة زي ما هي")
            return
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
        out_dir = self.out_dir or (self.files[0].parent / "retouched")
        out_dir.mkdir(parents=True, exist_ok=True)
        files = list(self.files)
        self.progress.setMaximum(len(files))
        self.progress.setValue(0)

        def fn(progress):
            done, failed = 0, []
            for i, p in enumerate(files, 1):
                try:
                    img, exif = load_image(p)
                    if img is None:
                        failed.append(p.name)
                        continue
                    out = self.pipe.run_full(img, settings, reshape, factor, model,
                                             progress=progress, keep_loaded=True,
                                             defects=self.defect_choice,
                                             clothes=self.sld_clothes.value() / 100.0,
                                             old_photo=self.old_amount,
                                             colour=self.colour_amount,
                                             colour_warmth=self.sld_warm.value() / 100.0,
                                             teeth=self.teeth_amount,
                                     deblur=self.sld_deblur.value() / 100.0)
                    suffix = ".jpg" if as_jpg else ".png"
                    save_image(out_dir / (p.stem + suffix), out, exif, as_jpg)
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
