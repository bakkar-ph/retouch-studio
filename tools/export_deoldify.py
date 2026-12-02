"""Build deoldify_artistic.onnx from the official DeOldify Artistic weights (MIT).

Usage (CI, see .github/workflows/models.yml):
  git clone --depth 1 https://github.com/jantic/DeOldify /tmp/DeOldify
  python tools/export_deoldify.py /tmp/DeOldify ColorizeArtistic_gen.pth out.onnx
The DeOldify repo ships its own fastai fork; it must be on sys.path. The generator is
DynamicUnetDeep(resnet34, nf_factor=1.5, spectral norm). The spectral norm is baked into the
weights before export, and the ONNX output is checked against PyTorch.
"""
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
weights = Path(sys.argv[2]).resolve()
out = Path(sys.argv[3]).resolve()
sys.path.insert(0, str(root))

import numpy as np
import torch

torch.set_grad_enabled(False)
from fastai.vision import models                      # noqa: E402  (DeOldify's bundled fastai)
from fastai.vision.learner import create_body          # noqa: E402
from fastai.layers import NormType                     # noqa: E402
from deoldify.unet import DynamicUnetDeep              # noqa: E402

body = create_body(models.resnet34, False, None)
m = DynamicUnetDeep(body, n_classes=3, blur=True, blur_final=True, self_attention=True,
                    y_range=(-3.0, 3.0), norm_type=NormType.Spectral, last_cross=True,
                    bottle=False, nf_factor=1.5)
state = torch.load(weights, map_location="cpu", weights_only=False)
state = state["model"] if isinstance(state, dict) and "model" in state else state
m.load_state_dict(state, strict=True)
m.eval()

n = 0
for mod in m.modules():
    if hasattr(mod, "weight_orig"):
        torch.nn.utils.remove_spectral_norm(mod)
        n += 1
print("removed spectral norm from", n, "layers")

x = torch.randn(1, 3, 320, 320)
ref = m(x).numpy()
torch.onnx.export(m, x, str(out), input_names=["input"], output_names=["output"],
                  opset_version=17, dynamic_axes={"input": {2: "h", 3: "w"},
                                                  "output": {2: "h", 3: "w"}}, dynamo=False)
import onnxruntime as ort                              # noqa: E402
s = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
got = s.run(None, {"input": x.numpy()})[0]
diff = float(np.abs(got - ref).max())
x2 = torch.randn(1, 3, 512, 512)
diff2 = float(np.abs(s.run(None, {"input": x2.numpy()})[0] - m(x2).numpy()).max())
print(f"max abs diff vs PyTorch: 320px {diff:.2e}, 512px {diff2:.2e}; size {out.stat().st_size}")
if not (diff < 1e-3 and diff2 < 1e-3):
    raise SystemExit("ONNX does not match PyTorch")
