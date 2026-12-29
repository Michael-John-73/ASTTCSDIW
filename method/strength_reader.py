"""Frozen-strength inference. Inputs are existing RGB images; no optimizer or generator."""
import io,os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
import numpy as np
from PIL import Image
import torch

def variants(im):
    assert im.mode=="RGB" and im.size==(512,512)
    f=io.BytesIO()
    im.save(f,format="JPEG",quality=70,subsampling=2)
    with Image.open(io.BytesIO(f.getvalue())) as dec:
        j=dec.convert("RGB")
    r=im.resize((384,384),Image.Resampling.BICUBIC).resize((512,512),Image.Resampling.BICUBIC)
    return np.stack([j,r])

def natural(im):
    src=im.convert("RGB")
    s=512/min(src.size)
    resized=src.resize((round(src.width*s),round(src.height*s)),Image.Resampling.BICUBIC)
    l,t=(resized.width-512)//2,(resized.height-512)//2
    return resized.crop((l,t,l+512,t+512))

def reader(path):
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.enabled=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.set_num_threads(1)
    model=torch.jit.load(str(path),map_location='cuda').eval()
    for p in model.parameters():p.requires_grad_(False)
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    sd=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    @torch.no_grad()
    def run(batch):
        assert batch.dtype==np.uint8 and batch.shape==(4,512,512,3)
        x=torch.from_numpy(batch).to('cuda',dtype=torch.float32).div_(255).permute(0,3,1,2)
        z=model((torch.cat([x[i:i+1] for i in range(4)])-mean)/sd)
        assert z.shape==(4,48)
        return z
    return run
