"""Six training configurations used on the development panel."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
import torch
from .models import logits
from .r3_attacks import SmoothAttacks, input_gradients
from .r3_math import guidance, hill_cost
from .proxy import Proxy420

MODES = (('clean', 'resize', 'smooth_jpeg50'),
         ('jpeg420_q50', 'resize_05', 'resize_05_then_jpeg420_q50'))
ARMS = ('U0', 'H0', 'G0', 'U1', 'H1', 'G1')
LEGACY = 'ID32_v4/train/BCE48/RGB444/legacy-HILL-QP/eps1e-6/kkt2e-6'


def require(test, why):
    if not test:
        raise ValueError(why)


def schedule(arm, step):
    require(arm in ARMS and type(step) is int and 0 <= step < 50, 'arm/update')
    return MODES[int(arm[1])][step % 3]


@lru_cache(maxsize=8)
def _views(mixed, device, dtype):
    return (Proxy420() if mixed else SmoothAttacks()).eval().to(device=device, dtype=dtype)


def cost(ref):
    return hill_cost(ref.detach(), dict(epsilon=1e-6, clip_min=.05, clip_max=20.)).to(ref)


def _key(key, y):
    require(type(key) is int and key in range(3) and y.shape == (48,)
            and not y.requires_grad and ((y == 0) | (y == 1)).all(), 'signature/key')


def fingerprint(key, y, ref, w, reader_hash):
    """Bind the fixed teacher to its key, ordered reference pixels, costs and reader."""
    _key(key, y)
    require(len(reader_hash) == 64 and all(c in '0123456789abcdef' for c in reader_hash),
            'extractor digest')
    digest = hashlib.sha256(f'{LEGACY}/{key}/{reader_hash}'.encode())
    for t in (y, ref, w):
        digest.update(str((tuple(t.shape), t.dtype)).encode())
        digest.update(memoryview(t.detach().contiguous().cpu().numpy()).cast('B'))
    return digest.hexdigest()


@dataclass(frozen=True)
class Teacher:
    key: int
    signature: torch.Tensor
    reference: torch.Tensor
    weight: torch.Tensor
    unit: torch.Tensor
    valid: torch.Tensor
    identity: str
    source: str
    reader: object
    reader_hash: str


def fixed_teacher(ref, w, y, reader, *, key, reader_hash):
    """G0 and G1 use the same fixed teacher."""
    token = fingerprint(key, y, ref, w, reader_hash)
    g, _ = input_gradients(reader, ref, y, _views(False, ref.device, ref.dtype))
    result = guidance(g, w, 1e-6, 2e-6)
    require(result['kkt_residual'][:, 0].max() <= 2e-6, 'teacher KKT')
    return Teacher(key, y.detach().clone(), ref.detach().clone(), w.detach().clone(),
                   result['unit'][:, 0].contiguous(), result['valid'][:, 0].contiguous(),
                   token, LEGACY, reader, reader_hash)


def message(z, y):
    require(z.ndim == 2 and z.shape[1] == 48 and torch.isfinite(z).all(), 'logits')
    b = torch.nn.functional.binary_cross_entropy_with_logits(z, y.expand_as(z), reduction='none')
    a = b[:, :32]
    shift = a.detach().amax(1, keepdim=True)
    hard = shift[:, 0] + .125 * (torch.logsumexp((a-shift)*8, 1) - math.log(32))
    return .75 * b.mean(1) + .25 * hard


def objective(arm, step, x, ref, w, y, reader, lp, *, key, teacher=None):
    """Zero-based update. The reference, HILL weights and teacher remain frozen."""
    schedule(arm, step)
    _key(key, y)
    require(x.ndim == 4 and x.shape == ref.shape and x.size(1) == 3 and x.numel()
            and w.shape == x[:, :1].shape and x.dtype in (torch.float32, torch.float64)
            and all(t.device == x.device and t.dtype == x.dtype for t in (ref, w, y)), 'paired batch')
    require(((x >= 0) & (x <= 1) & (ref >= 0) & (ref <= 1)).all()
            and ((w > 0) & w.isfinite()).all(), 'image or cost')
    require(not any(module.training or any(p.requires_grad for p in module.parameters())
                    for module in (reader, lp)), 'frozen reader and quality')
    ref, w = ref.detach(), w.detach()
    r = x - ref
    axes = (1, 2, 3)
    delta = r
    if arm[0] == 'G':
        t = teacher
        require(isinstance(t, Teacher) and t.source == LEGACY and t.reader is reader
                and t.key == key and torch.equal(t.signature, y) and torch.equal(t.reference, ref)
                and torch.equal(t.weight, w), 'teacher binding')
        require(t.identity == fingerprint(key, y, ref, w, t.reader_hash), 'cache fingerprint')
        require(t.valid.shape == (len(x),) and t.valid.dtype == torch.bool
                and t.unit.shape == x.shape and t.unit.dtype == x.dtype
                and t.valid.device == t.unit.device == x.device and torch.isfinite(t.unit).all(),
                'teacher shape')
        u = torch.where(t.valid[:, None, None, None], t.unit.detach(), 0.)
        require((((w * u.square()).mean(axes) - t.valid.to(x)).abs() < 2e-5).all(), 'unit energy')
        delta = r - (2/255) * u
    else:
        require(teacher is None, 'unregistered teacher')
        if arm[0] == 'U':
            w = torch.ones_like(w)
    mixed = arm[1] == '1'
    a = _views(mixed, x.device, x.dtype)(x, step)
    z = logits(reader, torch.cat((x, a)) if mixed else a)
    m = message(z, y)
    if mixed:
        clean, attacked = m.chunk(2)
        m = (clean + 2 * attacked) / 3
    quality = lp(2*x-1, 2*ref-1).reshape(len(x))
    excess = torch.relu(r.square().mean(axes) - .001)
    loss = m + 1.25 * quality + 20 * excess + 20 * (w * delta.square()).mean(axes)
    require(loss.isfinite().all(), 'nonfinite training loss')
    return loss.mean()
