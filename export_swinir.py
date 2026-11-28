import torch, sys
sys.path.insert(0, "/tmp/apex-proto/studio")
from retouch_studio.swinir_arch import SwinIR

net = SwinIR(upscale=4, in_chans=3, img_size=64, window_size=8,
             img_range=1.0, depths=[6,6,6,6,6,6], embed_dim=180,
             num_heads=[6,6,6,6,6,6], mlp_ratio=2, upsampler="nearest+conv",
             resi_connection="1conv")
ckpt = torch.load("/tmp/swinir_x4_gan.pth", map_location="cpu")
sd = ckpt.get("params_ema") or ckpt.get("params") or ckpt
net.load_state_dict(sd, strict=True)
net.eval()
print("SwinIR loaded OK:", sum(p.numel() for p in net.parameters())/1e6, "M params", flush=True)

class Wrapped(torch.nn.Module):
    def __init__(self, net):
        super().__init__(); self.net = net
    def forward(self, x):
        B, C, H, W = x.shape
        ph = (8 - H % 8) % 8; pw = (8 - W % 8) % 8
        xp = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="replicate")
        y = self.net(xp)
        return y[:, :, :H*4, :W*4]

w = Wrapped(net).eval()
dummy = torch.rand(1, 3, 96, 128)
with torch.no_grad():
    torch.onnx.export(w, dummy, "/tmp/apex-proto/studio/models/swinir_x4.onnx",
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {2: "h", 3: "w"}, "output": {2: "h", 3: "w"}},
        opset_version=17)
print("exported", flush=True)
import onnxruntime as ort, numpy as np
so = ort.InferenceSession("/tmp/apex-proto/studio/models/swinir_x4.onnx", providers=["CPUExecutionProvider"])
out = so.run(None, {"input": np.random.rand(1, 3, 100, 120).astype(np.float32)})
print("ORT forward OK:", out[0].shape, flush=True)
