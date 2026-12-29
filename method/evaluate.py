"""Offline marked/reference/natural scoring on user-supplied files and keys."""
from pathlib import Path
import json, argparse, io
from PIL import Image
import numpy as np
from .strength_reader import natural,variants,reader
from strength.analyze import masks

def original(im):
    def jpeg(rgb):
        f=io.BytesIO()
        rgb.save(f,format='JPEG',quality=50,subsampling=2)
        with Image.open(io.BytesIO(f.getvalue()))as tmp:return tmp.convert('RGB')
    small=im.resize((256,256),Image.Resampling.BICUBIC).resize((512,512),Image.Resampling.BICUBIC)
    return np.stack([im,jpeg(im),small,jpeg(small)])

def evaluate(args):
    run=reader(args.reader)
    sig=np.array(json.loads(args.signatures.read_bytes()))
    assert sig.shape==(3,48) and np.isin(sig,[0,1]).all()
    images=[]
    for i,line in enumerate(args.inputs.read_text(encoding='utf-8-sig').splitlines()):
        r=json.loads(line)
        for name,fn in r.items():
            if name!='key' and (args.original or name in ('H0','H1','reference')):
                images.append((name,i,r['key'] if name!='reference' else None,args.inputs.parent/fn))
    if args.natural:
        for i,path in enumerate(args.natural.read_text(encoding='utf-8-sig').splitlines()):
            images.append(('natural',i,None,args.natural.parent/path))
    ops=['clean','jpeg50','resize256','combined'] if args.original else ['jpeg70','resize384']
    b=4//len(ops)
    with args.output.open('x',encoding='utf8')as out:
        for offset in range(0,len(images),b):
            rows=images[offset:offset+b];block=[]
            for name,i,key,path in rows:
                with Image.open(path)as im:
                    rgb=natural(im) if name=='natural' else im.convert('RGB')
                assert rgb.size==(512,512)
                block.append(original(rgb) if args.original else variants(rgb))
            z=run(np.concatenate(block if len(block)==b else block+block,axis=0)).cpu().numpy()
            assert np.isfinite(z).all()
            for j,(name,i,key,_) in enumerate(rows):
                hits=(z[j*len(ops):(j+1)*len(ops),None,:]>0)==sig[None,:,:]
                scores=hits.sum(2);pr=hits[:,:,:32].all(2)
                det,unique,top,acc=masks(scores,pr)
                for k,op in enumerate(ops):
                    record=dict(source=i,arm=name,assigned=key,transform=op,agreements=scores[k].tolist(),
                                prefix_exact=pr[k].tolist(),detected=bool(det[k]),accepted=bool(acc[k]),
                                correct=None if key is None else bool(acc[k] and top[k]==key))
                    out.write(json.dumps(record)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['reader','inputs','signatures','output']:p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--natural',type=Path)
    p.add_argument('--original',action='store_true')
    evaluate(p.parse_args())
