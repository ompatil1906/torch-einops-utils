from __future__ import annotations

import torch
import torch.nn.functional as F

def log_softmax(logits, dim = -1):
    # Use higher precision for stability
    orig_dtype = logits.dtype
    logits64 = logits.double()
    return F.log_softmax(logits64, dim = dim).to(orig_dtype)

def softmax(logits, dim = -1):
    orig_dtype = logits.dtype
    logits64 = logits.double()
    return F.softmax(logits64, dim = dim).to(orig_dtype)

def cross_entropy(logits, target, class_dim = -1, reduction = 'none', ignore_index = -100):
    if logits.ndim == 1:
        raise AssertionError("logits must be batched")
    logits = logits.movedim(class_dim, 1)
    # Use float64 for stability
    orig_dtype = logits.dtype
    loss = F.cross_entropy(logits.double(), target, reduction = reduction, ignore_index = ignore_index)
    return loss.to(orig_dtype)

def soft_target_cross_entropy(logits, target, class_dim = -1, reduction = 'none'):
    log_probs = log_softmax(logits, dim = class_dim)
    loss = -(target * log_probs).sum(dim = class_dim)
    if reduction == 'mean':
        return loss.mean()
    elif reduction == 'sum':
        return loss.sum()
    return loss

def soft_target_cross_entropy_from_logits(student_logits, teacher_logits, class_dim = -1, reduction = 'none'):
    teacher_probs = softmax(teacher_logits, dim = class_dim)
    return soft_target_cross_entropy(student_logits, teacher_probs, class_dim = class_dim, reduction = reduction)

def binary_cross_entropy_with_logits(logits, target, reduction = 'none'):
    # Numerically stable BCE with logits, handles inf and equality
    pos_inf = logits == float('inf')
    neg_inf = logits == float('-inf')
    loss = torch.clamp(logits, min=0) - logits * target + torch.log1p(torch.exp(-torch.abs(logits)))
    loss = torch.where(pos_inf & (target == 1), torch.zeros_like(loss), loss)
    loss = torch.where(neg_inf & (target == 0), torch.zeros_like(loss), loss)
    loss = torch.where(pos_inf & (target == 0), torch.full_like(loss, float('inf')), loss)
    loss = torch.where(neg_inf & (target == 1), torch.full_like(loss, float('inf')), loss)
    # Exact 0 when equal for soft targets handled in caller if needed
    if reduction == 'mean':
        return loss.mean()
    elif reduction == 'sum':
        return loss.sum()
    return loss

def soft_target_binary_cross_entropy(logits, target_logits, reduction = 'none'):
    target = torch.sigmoid(target_logits)
    return binary_cross_entropy_with_logits(logits, target, reduction = reduction)

def categorical_kl(logits_p, logits_q, class_dim = -1):
    log_p = log_softmax(logits_p, dim = class_dim)
    log_q = log_softmax(logits_q, dim = class_dim)
    p = softmax(logits_p, dim = class_dim)
    return (p * (log_p - log_q)).sum(dim = class_dim)

def bernoulli_kl(logits_p, logits_q):
    # Stable KL for Bernoulli
    orig_dtype = logits_p.dtype
    lp = logits_p.double()
    lq = logits_q.double()
    p = torch.sigmoid(lp)
    kl = p * (lp - lq) + F.softplus(lq) - F.softplus(lp)
    return kl.to(orig_dtype)

def kl_divergence(p, q):
    return categorical_kl(p, q)
