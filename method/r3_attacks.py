"""R3 smooth training transforms. Exact JPEG evaluation remains separate."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from .models import logits

ATTACK_VERSION = "rgb444-sine-dct-q50-bicubic-aa-v1"


class SmoothAttacks(nn.Module):
    """Registered RGB 4:4:4 surrogate, not a real JPEG codec.

    No RGB/YCC conversion or chroma subsampling. All channels share the luma
    quantization table. Evaluation uses actual YCbCr 4:2:0 JPEG.
    """
    def __init__(self, quality=50, resize_ratio=.5):
        super().__init__()
        if not isinstance(quality, int) or not 1 <= quality <= 100:
            raise ValueError("JPEG quality must be integer 1..100")
        if not 0 < resize_ratio <= 1:
            raise ValueError("Resize ratio outside (0,1]")
        self.quality, self.resize_ratio = quality, float(resize_ratio)
        axis = torch.arange(8, dtype=torch.float64)
        dct = .5 * torch.cos(torch.pi * (2 * axis[None] + 1) * axis[:, None] / 16)
        dct[0] /= math.sqrt(2)
        table = torch.tensor([[16,11,10,16,24,40,51,61],[12,12,14,19,26,58,60,55],
                              [14,13,16,24,40,57,69,56],[14,17,22,29,51,87,80,62],
                              [18,22,37,56,68,109,103,77],[24,35,55,64,81,104,113,92],
                              [49,64,78,87,103,121,120,101],[72,92,95,98,112,100,103,99]],
                             dtype=torch.float64)
        scale = 5000/quality if quality < 50 else 200 - quality*2
        table = ((table*scale+50)/100).floor().clamp(1, 255)
        self.register_buffer("dct", dct)
        self.register_buffer("quantization", table)

    def resize(self, x):
        size = tuple(max(1, round(side * self.resize_ratio)) for side in x.shape[-2:])
        if x.is_cuda:
            from .r34_resize import resize
            return resize(resize(x,size),x.shape[-2:])
        small = F.interpolate(x, size=size, mode="bicubic", align_corners=False, antialias=True)
        return F.interpolate(small, size=x.shape[-2:], mode="bicubic", align_corners=False,
                             antialias=True)  # deliberately no hard clamp in smooth loss

    def jpeg(self, x):
        n, channels, height, width = x.shape
        if height % 8 or width % 8:
            raise ValueError("DCT training images require multiples of eight")
        dct, table = self.dct.to(x), self.quantization.to(x)
        blocks = (255*x-128).reshape(n, channels, height//8, 8, width//8, 8).permute(0,1,2,4,3,5)
        q = (dct @ blocks @ dct.T) / table
        rounded = q - torch.sin(2*torch.pi*q)/(2*torch.pi)
        pixels = dct.T @ (rounded*table) @ dct
        return (pixels.permute(0,1,2,4,3,5).reshape_as(x)+128)/255

    def forward(self, x, step):
        mode = step % 3
        return x if mode == 0 else self.resize(x) if mode == 1 else self.jpeg(x)


def input_gradients(reader, images, signature, transforms):
    """Three independent input leaves, one extractor forward and one VJP.

    Losses are averaged over bits but SUMMED over independent examples.
    Averaging over the batch would incorrectly scale cached input gradients.
    Reader must be frozen, in evaluation mode and without batch coupling.
    """
    if reader.training or any(p.requires_grad for p in reader.parameters()):
        raise ValueError("Guide extractor must be frozen and in eval mode")
    batch = len(images)
    if images.ndim != 4 or images.shape[1] != 3 or batch < 1:
        raise ValueError("Expected a nonempty RGB batch")
    with torch.enable_grad():
        source = images.detach().repeat(3, 1, 1, 1).requires_grad_(True)
        transformed = torch.cat((source[:batch], transforms.resize(source[batch:2*batch]),
                                 transforms.jpeg(source[2*batch:])), 0)
        prediction = logits(reader, transformed)
        message = signature.to(prediction)
        if message.ndim == 1:
            message = message[None].expand(batch, -1)
        if message.shape != (batch, 48):
            raise ValueError("Guide signature must be [48] or [B,48]")
        losses = F.binary_cross_entropy_with_logits(prediction, message.repeat(3, 1), reduction="none").mean(1)
        gradient, = torch.autograd.grad(losses.sum(), source, create_graph=False, retain_graph=False)
    gradient = gradient.reshape(3, batch, *images.shape[1:]).transpose(0, 1).contiguous()
    return gradient.detach(), losses.detach().reshape(3, batch).T.contiguous()
