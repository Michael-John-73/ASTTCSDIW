import torch


def normalize_cost(rho, cfg):
    rho = torch.nan_to_num(rho, nan=1.0, posinf=1e6, neginf=1.0).clamp_min(cfg["epsilon"])
    rho = rho / rho.mean((-2, -1), keepdim=True)
    rho = rho.clamp(cfg["clip_min"], cfg["clip_max"])
    return rho / rho.mean((-2, -1), keepdim=True)
