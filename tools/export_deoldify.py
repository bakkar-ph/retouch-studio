"""Rebuild models/deoldify_artistic.onnx from the official DeOldify Artistic weights (MIT).

Needs: torch, torchvision, onnx, onnxscript, fastprogress, bottleneck, nvidia-ml-py3 and
a checkout of https://github.com/jantic/DeOldify at /tmp/DeOldify (it ships its own fastai).
Weights: ColorizeArtistic_gen.pth (huggingface.co/spensercai/DeOldify, MIT); first strip the
optimizer: sd = torch.load(pth)['model']; torch.save(sd, '/tmp/deo_art_sd.pth').
The build helper (deo_lean.build) constructs DynamicUnetDeep(resnet34, nf_factor=1.5) on the
meta device and loads the state dict. The code below bakes the spectral norm and exports.
"""
import sys; sys.path.insert(0,'/tmp')
from deo_lean import *
torch.set_grad_enabled(False)
m=build("art")
# bake spectral norm
n=0
for mod in m.modules():
    if hasattr(mod,'weight_orig'):
        try: torch.nn.utils.remove_spectral_norm(mod); n+=1
        except Exception as e: print("rm fail",e)
print("removed SN",n)
x=torch.randn(1,3,320,320)
ref=m(x)
torch.onnx.export(m,x,"/tmp/deoldify_artistic.onnx",input_names=["input"],output_names=["output"],opset_version=17,dynamic_axes={"input":{2:"h",3:"w"},"output":{2:"h",3:"w"}},dynamo=False)
np.save("/tmp/deo_ref.npy",ref.numpy()); np.save("/tmp/deo_x.npy",x.numpy()); print("exported")
