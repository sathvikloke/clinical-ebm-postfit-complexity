

import numpy as np
import torch
from torch.nn import functional as F


def _zero(*tensors):

    return sum(t.reshape(-1)[:0].sum() for t in tensors)


def _temperature(value):
    if not np.isfinite(value) or value <= 0:
        raise ValueError("temperature must be finite and positive")


def pair_infonce(z_anchor, z_positive, z_negative, negative_mask, temperature=0.1):






    _temperature(temperature)
    if z_anchor.ndim != 2 or z_positive.shape != z_anchor.shape:
        raise ValueError("anchor and positive must have matching [N,D] shapes")
    if (z_negative.ndim != 3 or z_negative.shape[0] != z_anchor.shape[0]
            or z_negative.shape[2] != z_anchor.shape[1]):
        raise ValueError("negative must have shape [N,K,D]")
    mask = torch.as_tensor(negative_mask, dtype=torch.bool, device=z_anchor.device)
    if mask.shape != z_negative.shape[:2]:
        raise ValueError("negative_mask must have shape [N,K]")
    keep = mask.any(dim=1)
    if not keep.any():
        return _zero(z_anchor, z_positive, z_negative)
    anchor = F.normalize(z_anchor[keep], dim=-1)
    positive = F.normalize(z_positive[keep], dim=-1)
    mask = mask[keep]
    negative = z_negative[keep].masked_fill(~mask[..., None], 0)
    negative = F.normalize(negative, dim=-1)
    pos_logits = (anchor * positive).sum(-1, keepdim=True) / temperature
    neg_logits = (anchor[:, None] * negative).sum(-1) / temperature
    neg_logits = neg_logits.masked_fill(~mask, -torch.inf)
    logits = torch.cat((pos_logits, neg_logits), dim=1)
    return (torch.logsumexp(logits, dim=1) - pos_logits[:, 0]).mean()


def phenotype_soft_loss(z, y, ef, wall, patient_ids, complete, train_mean,
                        train_std, temperature=0.1, top_k=8):









    _temperature(temperature)
    if z.ndim != 2:
        raise ValueError("z must have shape [N,D]")
    if not isinstance(top_k, (int, np.integer)) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    n = len(z)


    target_dtype = torch.float32 if z.device.type == "mps" else torch.float64
    def metadata(value, dtype=target_dtype):
        tensor = torch.as_tensor(value, dtype=dtype, device=z.device).detach()
        if tensor.ndim != 1 or len(tensor) != n:
            raise ValueError("phenotype arrays must be one-dimensional and match z")
        return tensor
    y, ef, wall = metadata(y), metadata(ef), metadata(wall)
    complete = metadata(complete, torch.bool)
    mean = torch.as_tensor(train_mean, dtype=target_dtype, device=z.device).detach()
    std = torch.as_tensor(train_std, dtype=target_dtype, device=z.device).detach()
    if mean.shape != (2,) or std.shape != (2,):
        raise ValueError("training mean/std must have two entries: [EF, wall]")
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or not (std > 0).all():
        raise ValueError("training statistics must be finite and standard deviations positive")
    if isinstance(patient_ids, torch.Tensor):
        patient_ids = patient_ids.detach().cpu().numpy()
    patient_ids = np.asarray(patient_ids)
    if patient_ids.ndim != 1 or len(patient_ids) != n:
        raise ValueError("patient_ids must be one-dimensional and match z")
    _, codes = np.unique(patient_ids, return_inverse=True)
    patients = torch.as_tensor(codes, device=z.device)
    valid = complete & torch.isfinite(ef) & torch.isfinite(wall) & ((y == 0) | (y == 1))
    if valid.sum() < 2:
        return _zero(z)
    zv = F.normalize(z[valid], dim=-1)
    phenotype = (torch.stack((ef[valid], wall[valid]), dim=1) - mean) / std
    d2 = (phenotype[:, None] - phenotype[None, :]).square().mean(dim=-1)
    off_diagonal = ~torch.eye(len(zv), dtype=torch.bool, device=z.device)
    positive_distances = d2[off_diagonal & (d2 > 0)]
    sigma2 = torch.quantile(positive_distances, 0.5) if positive_distances.numel() else d2.new_tensor(1.)
    continuous = torch.exp(-d2 / (2 * sigma2))
    categorical = torch.exp(-2.0 * (y[valid, None] != y[valid][None, :]).to(d2.dtype))
    similarity = (continuous + categorical) / 2
    patients = patients[valid]
    allowed = off_diagonal & (patients[:, None] != patients[None, :])
    active = allowed.any(dim=1)
    if not active.any():
        return _zero(z)

    ranked = similarity.masked_fill(~allowed, -torch.inf).argsort(dim=1, descending=True, stable=True)
    chosen = torch.zeros_like(allowed).scatter(1, ranked[:, :min(top_k, len(zv))], True) & allowed
    targets = similarity.masked_fill(~chosen, 0)[active]
    targets = targets / targets.sum(dim=1, keepdim=True)
    logits = (zv @ zv.T)[active] / temperature
    logits = logits.masked_fill(~allowed[active], -torch.inf)
    log_prob = F.log_softmax(logits, dim=1).masked_fill(~allowed[active], 0)
    return -(targets.to(log_prob.dtype) * log_prob).sum(dim=1).mean()
