# PyInstaller spec for Retouch Studio (Windows, one-folder build)
# Build: pyinstaller packaging/retouch-studio.spec
import os
from pathlib import Path

ROOT = Path(SPECPATH).parent
MODELS = ROOT / "models"

datas = [(str(MODELS), "models")]
binaries = []
hidden = []

# mediapipe 1.x loads its native library through importlib.resources
# (mediapipe.tasks.c / libmediapipe.dll) and imports matplotlib. PyInstaller's
# static analysis misses both, so collect the whole distribution. v0.1.6 broke
# on matplotlib; the first v0.1.7 CI run showed the missing mediapipe.tasks.c.
from PyInstaller.utils.hooks import collect_all
for _pkg in ("mediapipe", "matplotlib"):
    _d, _b, _h = collect_all(_pkg)
    datas += _d
    binaries += _b
    hidden += _h

a = Analysis(
    # packaging/entry.py imports retouch_studio.gui as a package module; pointing
    # PyInstaller at gui.py itself breaks its relative imports at start-up.
    [str(ROOT / "packaging" / "entry.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=[
        "retouch_studio", "retouch_studio.engine", "retouch_studio.reshape",
        "retouch_studio.upscale", "retouch_studio.cli",
        "onnxruntime", "mediapipe", "cv2",
        # mediapipe.tasks.python.vision imports matplotlib.pyplot (drawing_utils)
        "matplotlib", "matplotlib.pyplot", "matplotlib.backends.backend_agg",
    ] + hidden,
    hookspath=[],
    excludes=["torch", "torchvision", "PyQt5", "PyQt6", "tkinter"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="RetouchStudio",
    debug=False,
    strip=False,
    upx=False,
    console=False,
)

coll = COLLECT(
    exe, a.binaries, a.datas,
    strip=False, upx=False,
    name="RetouchStudio",
)
