"""Headless check of the five-candidate defect picker.

Loads a portrait, finds the face, builds the five candidates for teeth and
eyes, writes a montage of the crops and a grab of the real dialog, and prints
how far each candidate moves the pixels (so "the five are actually different"
is measured, not assumed). ASCII output only, so it also runs on a Windows
runner without a console encoding crash.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication

from retouch_studio.defects import (
    candidate_amounts, clear_eye_whites, region_box, whiten_teeth,
)
from retouch_studio.reshape import FaceWarper
from retouch_studio.gui import CandidateDialog

PHOTO = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/smile_small.png")
OUT_DIR = Path(sys.argv[2] if len(sys.argv) > 2 else "/tmp/defect_shots")
OUT_DIR.mkdir(parents=True, exist_ok=True)

app = QApplication(sys.argv[:1])

bgr = cv2.imread(str(PHOTO), cv2.IMREAD_COLOR)
if bgr is None:
    raise SystemExit(f"cannot read {PHOTO}")
print("photo", PHOTO.name, bgr.shape[1], "x", bgr.shape[0])

warper = FaceWarper(ROOT / "models" / "face_landmarker.task")
faces = warper.landmarks(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
print("faces found:", len(faces))
if not faces:
    raise SystemExit("no face")
pts = max(faces, key=lambda p: float(np.ptp(p[:, 0]) * np.ptp(p[:, 1])))

amounts = candidate_amounts(5)
print("amounts:", amounts)


def montage(before, crops, title, dst):
    tiles = [before] + list(crops)
    labels = ["before"] + [f"{a:.2f}" for a in amounts]
    h = 260
    scaled = []
    for t in tiles:
        s = h / t.shape[0]
        scaled.append(cv2.resize(t, (max(1, int(t.shape[1] * s)), h), interpolation=cv2.INTER_CUBIC))
    gap = 8
    w = sum(s.shape[1] for s in scaled) + gap * (len(scaled) + 1)
    canvas = np.full((h + 60, w, 3), 245, np.uint8)
    x = gap
    for s, lab in zip(scaled, labels):
        canvas[40:40 + h, x:x + s.shape[1]] = s
        cv2.putText(canvas, lab, (x + 4, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
        x += s.shape[1] + gap
    cv2.putText(canvas, title, (gap, h + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 160), 2)
    cv2.imwrite(str(dst), canvas)
    return dst


for kind, fix in (("teeth", whiten_teeth), ("eyes", clear_eye_whites)):
    x0, y0, x1, y1 = region_box(bgr, pts, kind)
    before = bgr[y0:y1, x0:x1].copy()
    crops, diffs = [], []
    for a in amounts:
        fixed = fix(bgr, pts, a)[y0:y1, x0:x1]
        crops.append(fixed.copy())
        diffs.append(float(np.abs(fixed.astype(np.float32) - before.astype(np.float32)).mean()))
    print(f"{kind}: box {x1 - x0}x{y1 - y0}, mean abs change per candidate:",
          " ".join(f"{d:.2f}" for d in diffs))
    pair = [float(np.abs(crops[i].astype(np.float32) - crops[i + 1].astype(np.float32)).mean())
            for i in range(len(crops) - 1)]
    print(f"{kind}: change between neighbouring candidates:",
          " ".join(f"{d:.2f}" for d in pair))
    montage(before, crops, f"{kind} candidates", OUT_DIR / f"{kind}_candidates.png")

    dlg = CandidateDialog(f"{kind} - pick one", before, crops, amounts)
    dlg.show()
    app.processEvents()
    shot = OUT_DIR / f"{kind}_dialog.png"
    dlg.grab().save(str(shot))
    print(f"{kind}: dialog grabbed {dlg.width()}x{dlg.height()} ->", shot)
    dlg.close()

# --- tooth reconstruction: the same five-candidate picker ---
from retouch_studio.teeth import reconstruct as reconstruct_teeth, tooth_report

x0, y0, x1, y1 = region_box(bgr, pts, "teeth")
tbefore = bgr[y0:y1, x0:x1].copy()
tcrops, tdiffs = [], []
for a in amounts:
    fixed = reconstruct_teeth(bgr, pts, a)[y0:y1, x0:x1]
    tcrops.append(fixed.copy())
    tdiffs.append(float(np.abs(fixed.astype(np.float32) - tbefore.astype(np.float32)).mean()))
print("teeth_restore: report", tooth_report(bgr, pts))
print("teeth_restore: mean abs change per candidate:", " ".join(f"{d:.2f}" for d in tdiffs))
montage(tbefore, tcrops, "teeth restoration candidates", OUT_DIR / "teeth_restore_candidates.png")
dlg = CandidateDialog("teeth - pick one", tbefore, tcrops, amounts)
dlg.show()
app.processEvents()
dlg.grab().save(str(OUT_DIR / "teeth_restore_dialog.png"))
print("teeth_restore: dialog grabbed", dlg.width(), "x", dlg.height())
dlg.close()

# --- black-and-white colourisation: the same five-candidate picker ---
from retouch_studio.colour import Colouriser

grey = cv2.cvtColor(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
colouriser = Colouriser(ROOT / "models" / "colorization_eccv16.onnx")
ccrops, cdiffs = [], []
for a in amounts:
    out = colouriser.colourise(grey, a, 0.4)
    ccrops.append(out)
    cdiffs.append(float(np.abs(out.astype(np.float32) - grey.astype(np.float32)).mean()))
print("colour: mean abs change per candidate:", " ".join(f"{d:.2f}" for d in cdiffs))
print("colour: change between neighbouring candidates:",
      " ".join(f"{float(np.abs(ccrops[i].astype(np.float32) - ccrops[i + 1].astype(np.float32)).mean()):.2f}"
               for i in range(len(ccrops) - 1)))
montage(grey, ccrops, "colour candidates", OUT_DIR / "colour_candidates.png")
dlg = CandidateDialog("colour - pick one", grey, ccrops, amounts)
dlg.show()
app.processEvents()
dlg.grab().save(str(OUT_DIR / "colour_dialog.png"))
print("colour: dialog grabbed", dlg.width(), "x", dlg.height())
dlg.close()

print("done")
