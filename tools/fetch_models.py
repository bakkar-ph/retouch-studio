"""Download model weights and convert upscalers to ONNX. Run once before packaging.

Usage: python tools/fetch_models.py [models_dir]
"""
import os
import sys
import urllib.request
from pathlib import Path

MODELS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "models"
MODELS.mkdir(exist_ok=True)

UPSTREAM = "https://media.githubusercontent.com/media/aoguai/skin-retouching-onnxruntime/master"
# our own ONNX exports (from upstream Apache-2.0/MIT checkpoints) live as release assets;
# private-repo assets only download through the API asset URL with Accept: octet-stream
OWN_REPO = "bakkar-ph/retouch-studio"
OWN_TAG = "models-v1"
OWN_ASSETS = {"retouch_generator.onnx", "face_detector.onnx",
              "local_detection.onnx", "local_inpainting.onnx",
              "deoldify_artistic.onnx", "restormer_deblur.onnx"}   # DeOldify Artistic (MIT) exported by us, see tools/export_deoldify.py
SWINIR_PTH = "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth"
REALSR_PTH = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
LANDMARKER = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

SEGMENTER = "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite"

DOWNLOADS = {
    "model.onnx": f"{UPSTREAM}/model.onnx",
    "retouch_generator.onnx": "own-release",
    "face_detector.onnx": "own-release",
    "local_detection.onnx": "own-release",
    "local_inpainting.onnx": "own-release",
    "face_landmarker.task": LANDMARKER,
    "deoldify_artistic.onnx": "own-release",
    "restormer_deblur.onnx": "own-release",   # Restormer GoPro (MIT), ONNX from bihanikeshav/selects-onnx
    "selfie_multiclass_256x256.tflite": SEGMENTER,   # Apache-2.0, used by clothes
}


def _token():
    return os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")


def own_release_asset_url(name: str) -> str:
    import json
    req = urllib.request.Request(
        f"https://api.github.com/repos/{OWN_REPO}/releases/tags/{OWN_TAG}")
    req.add_header("Authorization", f"Bearer {_token()}")
    req.add_header("Accept", "application/vnd.github+json")
    with urllib.request.urlopen(req) as r:
        rel = json.load(r)
    for a in rel["assets"]:
        if a["name"] == name:
            return a["url"]
    raise RuntimeError(f"asset {name} not found in release {OWN_TAG}")


def fetch(url: str, dest: Path):
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"skip {dest.name}")
        return
    print(f"download {dest.name} ...")
    api_asset = url == "own-release"
    if api_asset:
        url = own_release_asset_url(dest.name)
    req = urllib.request.Request(url)
    token = _token()
    if token and "github.com" in url:
        req.add_header("Authorization", f"Bearer {token}")
    if api_asset:
        req.add_header("Accept", "application/octet-stream")
    with urllib.request.urlopen(req) as r, open(dest, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    print(f"  {dest.stat().st_size / 1e6:.1f} MB")


for name, url in DOWNLOADS.items():
    fetch(url, MODELS / name)


def export_swinir(pth_path: Path, out_path: Path):
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from retouch_studio.swinir_arch import SwinIR

    net = SwinIR(upscale=4, in_chans=3, img_size=64, window_size=8,
                 img_range=1.0, depths=[6] * 6, embed_dim=180,
                 num_heads=[6] * 6, mlp_ratio=2, upsampler="nearest+conv",
                 resi_connection="1conv")
    ckpt = torch.load(pth_path, map_location="cpu")
    net.load_state_dict(ckpt.get("params_ema") or ckpt.get("params") or ckpt, strict=True)
    net.eval()

    class Wrapped(torch.nn.Module):
        def __init__(self, n):
            super().__init__()
            self.n = n

        def forward(self, x):
            B, C, H, W = x.shape
            ph = (8 - H % 8) % 8
            pw = (8 - W % 8) % 8
            xp = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="replicate")
            y = self.n(xp)
            return y[:, :, :H * 4, :W * 4]

    w = Wrapped(net).eval()
    dummy = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        torch.onnx.export(w, dummy, str(out_path),
                          input_names=["input"], output_names=["output"],
                          dynamic_axes={"input": {2: "h", 3: "w"}, "output": {2: "h", 3: "w"}},
                          opset_version=17, do_constant_folding=False)
    print("exported", out_path.name)


def export_realesrgan(pth_path: Path, out_path: Path):
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from retouch_studio.rrdbnet import RRDBNet

    net = RRDBNet(num_in_ch=3, num_out_ch=3, scale=4, num_feat=64,
                  num_block=23, num_grow_ch=32)
    sd = torch.load(pth_path, map_location="cpu")
    net.load_state_dict(sd.get("params_ema") or sd.get("params") or sd, strict=True)
    net.eval()
    dummy = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        torch.onnx.export(net, dummy, str(out_path),
                          input_names=["input"], output_names=["output"],
                          dynamic_axes={"input": {2: "h", 3: "w"}, "output": {2: "h", 3: "w"}},
                          opset_version=17, do_constant_folding=False)
    print("exported", out_path.name)


if not (MODELS / "swinir_x4.onnx").exists():
    pth = MODELS / "swinir_x4_gan.pth"
    fetch(SWINIR_PTH, pth)
    export_swinir(pth, MODELS / "swinir_x4.onnx")

if not (MODELS / "realesrgan_x4.onnx").exists():
    pth = MODELS / "RealESRGAN_x4plus.pth"
    fetch(REALSR_PTH, pth)
    export_realesrgan(pth, MODELS / "realesrgan_x4.onnx")

print("all models ready in", MODELS)
