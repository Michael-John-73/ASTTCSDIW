"""04 no-update arithmetic checks on small, deterministic artificial tensors."""
from dataclasses import replace
from collections import Counter
import math
import torch
from torch import nn
from .models import logits
from .r3_attacks import SmoothAttacks
from .proxy import Proxy420
from .objective import ARMS, cost, fixed_teacher, fingerprint, objective, schedule


class Reader(nn.Module):
    def forward(self, x):
        return .33 * x.reshape(len(x), 48, -1).mean(2)


class Metric(nn.Module):
    def forward(self, x, ref):
        return (x-ref).square().mean((1,2,3))


def independent(arm, x, ref, w, y, teacher, reader, attacked):
    """Use scalar Python math for 48-bit terms and FP64 for expanded squares."""
    def terms(image):
        scores = logits(reader, image).tolist()
        values = []
        for row in scores:
            b = [math.log1p(math.exp((1-2*t)*z)) for t,z in zip(y.tolist(),row)]
            values.append(.75*math.fsum(b)/48 + .03125*math.log(math.fsum(math.exp(8*u) for u in b[:32])/32))
        return torch.tensor(values, dtype=torch.float64)
    m = terms(attacked)
    if arm[1] == '1':
        m = terms(x)/3 + (2/3)*m
    d = x.double() - ref.double()
    weight = 1. if arm[0] == 'U' else w.double()
    target = torch.zeros_like(d)
    if arm[0] == 'G':
        target = teacher.unit.double() * teacher.valid[:, None, None, None] * (2/255)
    reg = (weight * (d*d - 2*d*target + target*target)).flatten(1).mean(1)
    mse = d.square().flatten(1).mean(1)
    return (m + 5*mse + 20*(mse-.001).clamp_min(0) + 20*reg).mean().item()


def verify():
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        return _verify()
    finally:
        torch.set_num_threads(old)


def _verify():
    reader, lp = Reader().eval(), Metric().eval()
    report = dict(source='synthetic RGB 16x16; fixed test reader and squared-distance metric',
                  updates=0, actual_model=False, schedules={}, tests=36)
    for arm in ARMS:
        modes = [schedule(arm,j) for j in range(50)]
        assert list(Counter(modes).values()) == [17,17,16]
        report['schedules'][arm] = dict(Counter(modes))
    fd = []
    for dtype,tol in [(torch.float64,1e-10), (torch.float32,2e-6)]:
        gen = torch.Generator().manual_seed(433)
        ref = .25 + .5 * torch.rand((2,3,16,16),dtype=dtype,generator=gen)
        x = (ref+ref.new_tensor([.01,.047])[:,None,None,None]).requires_grad_()
        w = cost(ref)
        y = torch.randint(0,2,(48,),generator=gen).to(dtype)
        f = lambda k: fingerprint(k,y,ref,w,'e'*64)
        teacher = fixed_teacher(ref,w,y,reader,key=2,reader_hash='e'*64)
        assert teacher.valid.all() and teacher.identity == f(2) and len(set(map(f,range(3))))==3
        assert f(2)!=fingerprint(2,1-y,ref,w,'e'*64)
        marked = replace(teacher, valid=torch.tensor([False,True]))
        direction = torch.randn(x.shape,dtype=dtype,generator=gen)
        direction /= direction.norm()
        errors = []
        ops = SmoothAttacks(), Proxy420()
        for arm in ARMS:
            t = marked if arm[0]=='G' else None
            for s in range(3):
                def evaluate(z):
                    return objective(arm,s,z,ref,w,y,reader,lp,key=2,teacher=t)
                v = evaluate(x)
                with torch.no_grad():
                    op=ops[int(arm[1])]
                    transformed=op(x,s)
                    expected=independent(arm,x,ref,w,y,t,reader,transformed)
                    errors.append(abs(v.item()-expected))
                if dtype == torch.float64:
                    g, = torch.autograd.grad(v,x)
                    with torch.no_grad():
                        h=1e-6
                        numeric=(evaluate(x+h*direction)-evaluate(x-h*direction))/(2*h)
                        fd.append(abs(numeric.item()-(g*direction).sum().item()))
        assert max(errors)<tol, (dtype,errors)
        report[str(dtype)] = dict(max_abs=max(errors),tolerance=tol)
    report['max_directional_derivative_error']=max(fd)
    assert len(fd)==18 and max(fd)<1e-6
    return report

if __name__=='__main__':
    import json
    print(json.dumps(verify(),indent=2))
