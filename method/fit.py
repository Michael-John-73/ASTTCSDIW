"""Optional decoder fitting for new, user-provided inputs. Not needed to audit the paper."""
import argparse,os,json,hashlib,random
from pathlib import Path
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
import numpy as np
import torch
from PIL import Image
from . import objective as obj

def order(key,repeat):
    assert key in range(3) and repeat in range(3)
    seed=20261009+key
    rng=random.Random(seed)
    rows=[]
    for _ in range(4):
        perm=list(range(500))
        rng.shuffle(perm)
        rows.extend(perm)
    rows=rows[:1700]
    if repeat:
        rng=random.Random(seed+3*repeat)
        blocks=[list(range(500))for _ in range(3)]+[sorted(rows[1500:])]
        for v in blocks:rng.shuffle(v)
        rows=sum(blocks,[])
    return [rows[k:k+34] for k in range(0,1700,34)]

def settings():
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.enabled=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.enable_cudnn_sdp(False)

def center(path):
    with Image.open(path) as src:
        rgb=src.convert('RGB')
    s=256/min(rgb.size)
    im=rgb.resize((round(rgb.width*s),round(rgb.height*s)),Image.Resampling.BICUBIC)
    x,y=(im.width-256)//2,(im.height-256)//2
    return torch.from_numpy(np.asarray(im.crop((x,y,x+256,y+256)),dtype=np.float32).copy()).permute(2,0,1)/255

def fixed(m):
    m.eval()
    for p in m.parameters():p.requires_grad_(False)
    return m

def fit(a):
    from diffusers import AutoencoderKL
    import lpips
    settings()
    paths=[a.train_list.parent/s.strip() for s in a.train_list.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    assert len(paths)==len(set(p.resolve() for p in paths))==500
    assert not a.output.exists()
    sig=json.loads(a.signatures.read_bytes())
    assert np.shape(sig)==(3,48) and np.isin(sig,[0,1]).all()
    y=torch.tensor(sig[a.key],device='cuda',dtype=torch.float32)
    seed=20261009+a.key
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    model=fixed(AutoencoderKL.from_pretrained(str(a.model),subfolder='vae',local_files_only=True,
                  torch_dtype=torch.float32,use_safetensors=True).cuda())
    read=fixed(torch.jit.load(str(a.reader),map_location='cuda'))
    read_sha=hashlib.sha256(a.reader.read_bytes()).hexdigest()
    lp=fixed(lpips.LPIPS(net='vgg').cuda())
    @torch.no_grad()
    def pair(i):
        x=torch.stack([center(p) for p in paths[i:i+2]]).cuda()
        z=model.encode(x*2-1).latent_dist.mode()
        ref=((model.decode(z).sample+1)/2).clamp(0,1)
        return z,ref,obj.cost(ref)
    z,ref,w=[torch.cat(v) for v in zip(*(pair(i) for i in range(0,500,2)))]
    if a.arm.startswith("G"):
        guides=[obj.fixed_teacher(ref[i:i+2],w[i:i+2],y,read,key=a.key,reader_hash=read_sha) for i in range(0,500,2)]
        unit=torch.cat([v.unit for v in guides]);valid=torch.cat([v.valid for v in guides])
    d=model.decoder.train().requires_grad_(True)
    opt=torch.optim.AdamW(d.parameters(),lr=5e-5,betas=(.9,.999),eps=1e-8,weight_decay=.01,foreach=False,fused=False)
    ids=order(a.key,a.repeat)
    def gradient(step):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=5e-5*min(1.,(step+1)/10)
        for i in range(0,34,2):
            m=ids[step][i:i+2]
            v=((model.decode(z[m]).sample+1)/2).clamp(0,1)
            r,c=ref[m],w[m]
            teacher=None
            if a.arm.startswith("G"):
                teacher=obj.Teacher(a.key,y,r,c,unit[m],valid[m],
                   obj.fingerprint(a.key,y,r,c,read_sha),obj.LEGACY,read,read_sha)
            loss=obj.objective(a.arm,step,v,r,c,y,read,lp,key=a.key,teacher=teacher)
            (loss/17).backward()
        return torch.nn.utils.clip_grad_norm_(d.parameters(),1.,error_if_nonfinite=True)
    if a.repeat:
        checks=[]
        for _ in range(3):
            gradient(0)
            h=hashlib.sha256()
            for v in d.parameters():
                if v.grad is not None:h.update(v.grad.detach().cpu().numpy().tobytes())
            checks.append(h.digest())
        assert checks[-2]==checks[-1]
    for step in range(50):
        gradient(step)
        opt.step()
    a.output.parent.mkdir(exist_ok=True,parents=True)
    torch.save({k:v.detach().cpu() for k,v in d.state_dict().items()},a.output)
if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for v in ('model','reader','train-list','signatures','output'):cli.add_argument('--'+v,type=Path,required=True)
    cli.add_argument('--arm',choices=obj.ARMS,required=True)
    cli.add_argument('--key',type=int,choices=range(3),required=True)
    cli.add_argument('--repeat',type=int,choices=range(3),default=0)
    fit(cli.parse_args())
