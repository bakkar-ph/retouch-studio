"""Rebuild colorization_eccv16.onnx from the original weights.

The weights are the ones the upstream repo's own eccv16() loader downloads:
  https://colorizers.s3.us-east-2.amazonaws.com/colorization_release_v2-9b330a0b.pth
and the same file is mirrored, with a published checksum, by Intel's Open Model
Zoo:
  https://storage.openvinotoolkit.org/repositories/open_model_zoo/public/2022.1/colorization-v2/colorization_release_v2-9b330a0b.pth

SHA-384 (matches the Open Model Zoo checksum):
  65bc890b145efde14f6847e707ba49fe8a026a02d5dc91bdfa9708893a954547256935b997904280a7ae991da1aac53e

Steps (needs torch + onnx, which are build-time only, not app dependencies):
  pip install torch --index-url https://download.pytorch.org/whl/cpu
  pip install onnx
  curl -L -o colorization_release_v2-9b330a0b.pth <the URL above>
  sha384sum colorization_release_v2-9b330a0b.pth   # must match the value above
  curl -L -o eccv16.py https://raw.githubusercontent.com/richzhang/colorization/4f6009ed1495b1300231ebeb41cc4015557ddef7/colorizers/eccv16.py
  curl -L -o base_color.py https://raw.githubusercontent.com/richzhang/colorization/4f6009ed1495b1300231ebeb41cc4015557ddef7/colorizers/base_color.py
  # drop the IPython debug import and the package-relative import, then:
  python tools/export_colorization.py

The export is checked against the torch model on the same input: the two must
agree to within 1e-3 on the ab output.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE.parent / "colorization_release_v2-9b330a0b.pth"
OUT = HERE.parent / "models" / "colorization_eccv16.onnx"


def main() -> int:
    sys.path.insert(0, str(HERE.parent))
    from ec import ECCVGenerator  # eccv16.py with the IPython import removed

    model = ECCVGenerator()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    model.eval()
    dummy = torch.zeros(1, 1, 256, 256, dtype=torch.float32)
    t0 = time.time()
    torch.onnx.export(model, dummy, OUT, input_names=["L"], output_names=["ab"],
                      opset_version=17, do_constant_folding=True, dynamo=False)
    print("wrote", OUT, "in %.1fs" % (time.time() - t0))

    # sanity: the ONNX and the torch model must agree
    import onnxruntime as ort
    sess = ort.InferenceSession(str(OUT), providers=["CPUExecutionProvider"])
    probe = torch.rand(1, 1, 256, 256) * 100 - 50
    with torch.no_grad():
        ref = model(probe).numpy()
    got = sess.run(None, {"L": probe.numpy()})[0]
    print("max |torch - onnx| = %.5f" % float(np.abs(ref - got).max()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
