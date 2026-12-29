"""Render one reference and its marked variants from a common latent per input."""
from pathlib import Path
import argparse, json
import torch
import numpy as np
from PIL import Image
from .fit import fixed,settings

@torch.no_grad()
def render(a):
    from diffusers import StableDiffusionPipeline, AutoencoderKL, DDIMScheduler
    from transformers import CLIPTokenizer
    settings()
    tok=CLIPTokenizer.from_pretrained(str(a.model/'tokenizer'),local_files_only=True)
    pipeline=StableDiffusionPipeline.from_pretrained(str(a.model),tokenizer=tok,torch_dtype=torch.float16,
        local_files_only=True,use_safetensors=True,feature_extractor=None,safety_checker=None,
        requires_safety_checker=False).to('cuda')
    pipeline.scheduler=DDIMScheduler.from_config(pipeline.scheduler.config)
    pipeline.enable_attention_slicing()
    model=fixed(AutoencoderKL.from_pretrained(str(a.model),subfolder='vae',local_files_only=True,
                  torch_dtype=torch.float32,use_safetensors=True).cuda())
    initial={k:v.detach().cpu().clone() for k,v in model.decoder.state_dict().items()}
    bank={}
    a.out.mkdir(parents=True,exist_ok=False)
    with (a.out/'inputs.jsonl').open('x',encoding='utf8')as file:
        for i,line in enumerate(a.prompts.read_text(encoding='utf-8-sig').splitlines()):
            item=json.loads(line)
            key=item['key']
            assert key in range(3)
            gen=torch.Generator(device='cuda').manual_seed(item.get('seed',20461009+i))
            z=pipeline(item['prompt'],generator=gen,num_inference_steps=50,guidance_scale=7.5,eta=0,
                      height=512,width=512,output_type='latent').images
            row={'key':key}
            for arm in ['reference']+a.arms:
                if arm=='reference':state=initial
                else:
                    if (arm,key) not in bank:
                        bank[arm,key]=torch.load(a.weights/f'{arm}_{key}.pt',map_location='cpu',weights_only=True)
                    state=bank[arm,key]
                model.decoder.load_state_dict(state,strict=True)
                x=((model.decode(z.float()/model.config.scaling_factor).sample+1)/2).clamp(0,1)
                row[arm]=f'{i:07d}_{arm}.png'
                Image.fromarray(np.rint(x[0].permute(1,2,0).cpu().numpy()*255).astype('uint8')).save(a.out/row[arm])
            file.write(json.dumps(row)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for option in ['model','weights','prompts','out']:p.add_argument('--'+option,required=True,type=Path)
    p.add_argument('--arms',nargs='+',choices=['U0','H0','G0','H1','G1','U1'],default=['U0','H0','G0','H1','G1'])
    render(p.parse_args())
