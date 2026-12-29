import io
import torch
from PIL import Image
from .r3_attacks import SmoothAttacks

def qtables():
    b=io.BytesIO()
    Image.new('RGB',(16,16)).save(b,format='JPEG',quality=50,subsampling=2)
    with Image.open(io.BytesIO(b.getvalue())) as im:
        return torch.tensor([im.quantization[i] for i in (0,1)],dtype=torch.float64).reshape(2,8,8)

class Proxy420(SmoothAttacks):
    """Q50, smooth sine rounding, 2x2 chroma box, bilinear upsample. No discrete codec gradients."""
    def __init__(self):
        super().__init__(50,.5)
        self.register_buffer('tables',qtables())
        self.register_buffer('mat',torch.tensor([[.299,.587,.114],[-.168736,-.331264,.5],[.5,-.418688,-.081312]],dtype=torch.float64))
        self.register_buffer('inv',torch.tensor([[1,0,1.402],[1,-.344136,-.714136],[1,1.772,0]],dtype=torch.float64))
    def blocks(self,x,j):
        b,c,h,w=x.shape
        d=self.dct.to(x); q=self.tables[j].to(x)
        block=x.reshape(b,c,h//8,8,w//8,8).transpose(3,4)
        z=(d@block@d.T)/q
        z=z-torch.sin(2*torch.pi*z)/(2*torch.pi)
        return (d.T@(q*z)@d).transpose(3,4).reshape_as(x)
    def jpeg(self,x):
        if x.ndim!=4 or x.shape[1]!=3 or x.shape[2]%16 or x.shape[3]%16:raise ValueError('RGB multiples of 16')
        ycc=torch.einsum('ij,bjhw->bihw',self.mat.to(x),x*255.)
        y=self.blocks(ycc[:,:1]-128.,0)+128.
        # Disjoint 2x2 means. Use fixed separable weights for deterministic adjoint.
        b,_,h,w=x.shape
        c=self.blocks(ycc[:,1:].reshape(b,2,h//2,2,w//2,2).mean((3,5)),1)
        def up(t):
            l=torch.cat((t[...,:1],t[...,:-1]),-1)
            r=torch.cat((t[...,1:],t[...,-1:]),-1)
            return torch.stack((.75*t+.25*l,.75*t+.25*r),-1).flatten(-2)
        c=up(up(c).transpose(-2,-1)).transpose(-2,-1)
        return torch.einsum('ij,bjhw->bihw',self.inv.to(x),torch.cat((y,c),1))/255.
    def forward(self,x,step):
        if type(step)!=int or step<0:raise ValueError('zero-based update')
        t=step%3
        return self.jpeg(x) if t==0 else self.resize(x) if t==1 else self.jpeg(self.resize(x))
