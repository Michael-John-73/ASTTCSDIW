"""Batched R3 mathematics. No model loading, network, or CUDA use on import.

Shapes: gradients [B,3,C,H,W], HILL costs [B,1,H,W].
Only the small 3x3 QP uses float64; image-sized tensors use float32.
"""
import math
from contextlib import contextmanager
import torch
import torch.nn.functional as F



@contextmanager
def exact_matmul():
    """Disable TF32 for Gram/KKT calculations; restore caller's setting."""
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


@torch.no_grad()
def hill_cost(x, cfg):
    """Separable box filtering, same reflect boundary and normalization as HILL."""
    from .costs import normalize_cost
    if x.ndim != 4 or x.shape[1] != 3 or min(x.shape[-2:]) <= 7:
        raise ValueError("HILL requires RGB BCHW with height/width > 7")
    if not torch.isfinite(x).all():
        raise ValueError("Non-finite HILL input")
    y = (x.float() * x.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1, keepdim=True)
    kernel = y.new_tensor([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]])[None, None]
    residual = F.conv2d(F.pad(y, (1, 1, 1, 1), mode="reflect"), kernel).abs()
    local = F.avg_pool2d(F.pad(residual, (1, 1, 1, 1), mode="reflect"), 3, stride=1)
    inverse = (local + cfg["epsilon"]).reciprocal()
    horizontal = F.avg_pool2d(F.pad(inverse, (7, 7, 0, 0), mode="reflect"), (1, 15), stride=1)
    rho = F.avg_pool2d(F.pad(horizontal, (0, 0, 7, 7), mode="reflect"), (15, 1), stride=1)
    return normalize_cost(rho, cfg).detach()


@torch.no_grad()
def simplex3(q, tolerance=2e-6):
    """Solve min alpha' Q alpha, alpha>=0, sum alpha=1 without iterations.

    Enumerates all 3 vertices, 3 edge minima, and the interior stationary
    point. Singular reduced Hessians have a minimizer on a boundary face.
    Input is a finite PSD Gram matrix, [B,3,3]. Returns alpha and diagnostics.
    """
    if q.ndim != 3 or q.shape[-2:] != (3, 3) or not torch.isfinite(q).all():
        raise ValueError("Expected finite [B,3,3] Gram matrices")
    if not 0 < tolerance < .01:
        raise ValueError("Invalid QP tolerance")
    q = (q.double() + q.double().transpose(1, 2)) * .5
    scale = q.abs().amax((1, 2))
    qn = q / scale.clamp_min(torch.finfo(torch.float64).tiny)[:, None, None]
    # Small-matrix check only. An indefinite supplied matrix is not this problem.
    if (torch.linalg.eigvalsh(qn)[:, 0] < -tolerance).any():
        raise ValueError("QP requires a positive semidefinite Gram matrix")
    batch = q.shape[0]
    vertices = torch.eye(3, device=q.device, dtype=q.dtype)[None].expand(batch, -1, -1)
    ii = torch.tensor([0, 0, 1], device=q.device)
    jj = torch.tensor([1, 2, 2], device=q.device)
    denom = qn[:, ii, ii] + qn[:, jj, jj] - 2 * qn[:, ii, jj]
    numer = qn[:, jj, jj] - qn[:, ii, jj]
    safe = denom > 32 * torch.finfo(q.dtype).eps
    fraction = torch.where(safe, numer / torch.where(safe, denom, torch.ones_like(denom)),
                           torch.ones_like(denom)).clamp(0, 1)
    edges = fraction[..., None] * vertices[:, ii] + (1 - fraction[..., None]) * vertices[:, jj]
    a = qn[:, 0, 0] + qn[:, 2, 2] - 2 * qn[:, 0, 2]
    b = qn[:, 0, 1] - qn[:, 0, 2] - qn[:, 1, 2] + qn[:, 2, 2]
    c = qn[:, 1, 1] + qn[:, 2, 2] - 2 * qn[:, 1, 2]
    h0, h1 = qn[:, 2, 2] - qn[:, 0, 2], qn[:, 2, 2] - qn[:, 1, 2]
    det = a * c - b.square()
    regular = det > 32 * torch.finfo(q.dtype).eps * (a.abs() * c.abs() + b.square()).clamp_min(1e-30)
    divisor = torch.where(regular, det, torch.ones_like(det))
    beta0, beta1 = (c * h0 - b * h1) / divisor, (a * h1 - b * h0) / divisor
    interior = torch.stack((beta0, beta1, 1 - beta0 - beta1), dim=1)
    feasible = regular & (interior >= -1e-12).all(1) & torch.isfinite(interior).all(1)
    interior = interior.clamp_min(0)
    interior = interior / interior.sum(1, keepdim=True).clamp_min(1e-30)
    candidates = torch.cat((vertices, edges, interior[:, None]), dim=1)
    with exact_matmul():
        scores = torch.einsum("bki,bij,bkj->bk", candidates, qn, candidates)
    scores[:, -1] = torch.where(feasible, scores[:, -1], torch.full_like(scores[:, -1], float("inf")))
    chosen = scores.argmin(1)  # fixed vertex/edge/interior order breaks exact ties
    alpha = candidates[torch.arange(batch, device=q.device), chosen]
    qa = torch.bmm(qn, alpha[..., None]).squeeze(-1)
    objective = (alpha * qa).sum(1)
    gap = qa - objective[:, None]
    residual = (-gap).clamp_min(0).amax(1)
    if (residual > tolerance).any():
        raise FloatingPointError("QP failed KKT check; do not silently use an approximate guide")
    return alpha, {"kkt_residual": residual, "objective": objective * scale, "face": chosen}


@torch.no_grad()
def guidance(gradients, rho, zero_tolerance=1e-6, qp_tolerance=2e-6):
    """Compute three directions. The fixed teacher uses only the first, HILL-weighted solution.

    A common positive per-image gradient scaling cancels from alpha and the
    normalized direction. It avoids underflow without changing the objectives.
    """
    if gradients.ndim != 5 or gradients.shape[1] != 3:
        raise ValueError("Expected [B,3,C,H,W] gradients")
    batch, _, channels, height, width = gradients.shape
    if rho.shape != (batch, 1, height, width):
        raise ValueError("HILL map shape mismatch")
    if not torch.isfinite(gradients).all() or not torch.isfinite(rho).all() or (rho <= 0).any():
        raise ValueError("Finite gradients and strictly positive HILL costs required")
    dtype = torch.float64 if gradients.dtype == torch.float64 else torch.float32
    g = gradients.detach().to(dtype).flatten(2)
    common_scale = g.abs().amax((1, 2))
    g = g / common_scale.clamp_min(torch.finfo(dtype).tiny)[:, None, None]
    w = rho.detach().to(dtype).expand(-1, channels, -1, -1).reshape(batch, 1, -1)
    weighted = g * w.rsqrt()
    with exact_matmul():
        qh = torch.bmm(weighted, weighted.transpose(1, 2)) / g.shape[-1]
        qe = torch.bmm(g, g.transpose(1, 2)) / g.shape[-1]
    both_alpha, diagnostics = simplex3(torch.cat((qh, qe), 0), qp_tolerance)
    alpha = torch.stack((both_alpha[:batch], both_alpha[batch:],
                         torch.full_like(both_alpha[:batch], 1/3)), 1).to(dtype)
    with exact_matmul():
        directions = -torch.bmm(alpha, g)
    metric_inverse = torch.cat((w.reciprocal(), torch.ones_like(w), w.reciprocal()), 1)
    directions = directions * metric_inverse
    energy = (directions.square() * w).mean(2)
    scale_energy = torch.stack((qh.diagonal(dim1=1, dim2=2).amax(1),
                               (g.square() * w).mean(2).amax(1),
                               qh.diagonal(dim1=1, dim2=2).amax(1)), 1)
    valid = (energy > zero_tolerance**2 * scale_energy) & (common_scale[:, None] > 0)
    unit = torch.where(valid[..., None],
                       directions / energy.sqrt().clamp_min(torch.finfo(dtype).tiny)[..., None],
                       torch.zeros_like(directions))
    with exact_matmul():
        slopes = torch.bmm(g, directions.transpose(1, 2)).transpose(1, 2) / g.shape[-1]
    return {
        "unit": unit.reshape(batch, 3, channels, height, width),
        "valid": valid,
        "alpha": alpha,
        "energy_before_normalization": energy,
        "directional_derivatives_scaled": slopes,
        "gradient_scale": common_scale,
        "kkt_residual": torch.stack((diagnostics["kkt_residual"][:batch],
                                     diagnostics["kkt_residual"][batch:]), 1),
    }
