"""Deterministic adjoint of PyTorch's separable bicubic antialias resize.

Forward remains the original public interpolation operator. Its two 1-D linear
maps are obtained from CPU basis vectors, then the adjoint uses CUDA GEMM
without atomic scatter. No surrogate parameter or evaluation attack is changed.
"""
from functools import lru_cache
import torch
import torch.nn.functional as F

@lru_cache(maxsize=16)
def _axis(n,m,dtype):
    basis=torch.eye(n,dtype=dtype).reshape(n,1,1,n)
    return F.interpolate(basis,size=(1,m),mode="bicubic",align_corners=False,
                         antialias=True).reshape(n,m).T.contiguous()

@lru_cache(maxsize=16)
def _device_axis(n,m,dtype,device):
    return _axis(n,m,dtype).to(device)

class _Resize(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,height,width):
        h=_device_axis(x.shape[-2],height,x.dtype,x.device)
        w=_device_axis(x.shape[-1],width,x.dtype,x.device)
        ctx.save_for_backward(h,w)
        return F.interpolate(x,size=(height,width),mode="bicubic",
                             align_corners=False,antialias=True)
    @staticmethod
    def backward(ctx,dy):
        h,w=ctx.saved_tensors
        return torch.matmul(torch.matmul(h.T,dy),w),None,None

def resize(x,size):
    return _Resize.apply(x,*size)
