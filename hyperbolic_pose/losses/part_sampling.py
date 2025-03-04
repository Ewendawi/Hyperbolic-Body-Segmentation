# hyperbolic_pose/losses/part_sampling.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch


@dataclass
class PartSampleBatch:
    """
    Pixel / prototype sampling results.

    For pixel sampling:
      feats:  (B, N, C)   where N = num_classes * samples_per_part
      labels: (B, N)      int64 label ids
      valid:  (B, N)      bool mask, True if the sampled slot corresponds to a real GT pixel

    For prototype sampling:
      protos: (B, L, C)   one prototype per class per image
      proto_valid: (B, L) True if that class exists in the image

    counts: (B, L) number of GT pixels per class in each image (before sampling)
    """
    feats: torch.Tensor
    labels: torch.Tensor
    valid: torch.Tensor
    counts: torch.Tensor


def _sample_indices(idx: torch.Tensor, k: int, *, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """
    idx: 1D tensor of indices
    return: 1D tensor of length k, sampled (with replacement if needed)
    """
    n = int(idx.numel())
    if n <= 0:
        return idx  # empty
    if n >= k:
        # without replacement
        perm = torch.randperm(n, device=idx.device, generator=generator)[:k]
        return idx[perm]
    # with replacement
    pick = torch.randint(0, n, (k,), device=idx.device, generator=generator)
    return idx[pick]


def sample_gt_pixels_per_part(
    feats_bchw: torch.Tensor,
    gt_bhw: torch.Tensor,
    *,
    num_classes: int,
    samples_per_part: int,
    ignore_index: Optional[int] = 0,
    generator: Optional[torch.Generator] = None,
) -> PartSampleBatch:
    """
    Option S: pixel-level sampling (controlled).

    Args:
      feats_bchw: (B, C, H, W) float
      gt_bhw:     (B, H, W) long, values in [0..num_classes-1]
      num_classes: L
      samples_per_part: K
      ignore_index: label to ignore (usually background=0). If None, include all labels.
      generator: torch.Generator for reproducibility

    Returns:
      PartSampleBatch where:
        feats  : (B, L*K, C)
        labels : (B, L*K)
        valid  : (B, L*K)
        counts : (B, L)
    """
    assert feats_bchw.dim() == 4, f"feats_bchw must be (B,C,H,W), got {tuple(feats_bchw.shape)}"
    assert gt_bhw.dim() == 3, f"gt_bhw must be (B,H,W), got {tuple(gt_bhw.shape)}"
    B, C, H, W = feats_bchw.shape
    assert gt_bhw.shape[0] == B and gt_bhw.shape[1] == H and gt_bhw.shape[2] == W

    device = feats_bchw.device
    N = num_classes * samples_per_part

    # Flatten spatial
    feats_flat = feats_bchw.permute(0, 2, 3, 1).reshape(B, H * W, C)  # (B, HW, C)
    gt_flat = gt_bhw.reshape(B, H * W)  # (B, HW)

    out_feats = torch.zeros((B, N, C), device=device, dtype=feats_bchw.dtype)
    out_labels = torch.zeros((B, N), device=device, dtype=torch.long)
    out_valid = torch.zeros((B, N), device=device, dtype=torch.bool)
    counts = torch.zeros((B, num_classes), device=device, dtype=torch.long)

    for b in range(B):
        for lab in range(num_classes):
            if ignore_index is not None and lab == ignore_index:
                continue
            idx = torch.nonzero(gt_flat[b] == lab, as_tuple=False).squeeze(1)  # (n,)
            counts[b, lab] = idx.numel()

            slot0 = lab * samples_per_part
            slot1 = slot0 + samples_per_part
            out_labels[b, slot0:slot1] = lab

            if idx.numel() == 0:
                # keep valid False, feats = 0
                continue

            pick = _sample_indices(idx, samples_per_part, generator=generator)
            out_feats[b, slot0:slot1] = feats_flat[b, pick]  # (K, C)
            out_valid[b, slot0:slot1] = True

    return PartSampleBatch(out_feats, out_labels, out_valid, counts)


def sample_gt_prototypes_per_part(
    feats_bchw: torch.Tensor,
    gt_bhw: torch.Tensor,
    *,
    num_classes: int,
    samples_per_part: int,
    ignore_index: Optional[int] = 0,
    mean_then_project: bool = True,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Option P: prototype sampling (recommended start).

    We sample K pixels within each GT part and average them to get one Euclidean prototype z_k.
    Later you can do h_k = Exp0(z_k) (recommended: mean->Exp0, i.e., mean_then_project=True).

    Args:
      feats_bchw: (B, C, H, W)
      gt_bhw: (B, H, W)
      num_classes: L
      samples_per_part: K
      ignore_index: label to ignore (usually background=0). If None, include all labels.
      mean_then_project: kept for API clarity; projection happens outside this function.
      generator: torch.Generator

    Returns:
      protos_blc: (B, L, C) Euclidean prototypes (zeros for missing classes)
      valid_bl:   (B, L) bool, True if class exists in image
      counts_bl:  (B, L) long, number of pixels in GT for that class
    """
    _ = mean_then_project  # projection happens outside; keep flag so config matches Plan.md

    assert feats_bchw.dim() == 4
    assert gt_bhw.dim() == 3
    B, C, H, W = feats_bchw.shape
    device = feats_bchw.device

    feats_flat = feats_bchw.permute(0, 2, 3, 1).reshape(B, H * W, C)
    gt_flat = gt_bhw.reshape(B, H * W)

    protos = torch.zeros((B, num_classes, C), device=device, dtype=feats_bchw.dtype)
    valid = torch.zeros((B, num_classes), device=device, dtype=torch.bool)
    counts = torch.zeros((B, num_classes), device=device, dtype=torch.long)

    for b in range(B):
        for lab in range(num_classes):
            if ignore_index is not None and lab == ignore_index:
                continue
            idx = torch.nonzero(gt_flat[b] == lab, as_tuple=False).squeeze(1)
            counts[b, lab] = idx.numel()
            if idx.numel() == 0:
                continue
            pick = _sample_indices(idx, samples_per_part, generator=generator)
            protos[b, lab] = feats_flat[b, pick].mean(dim=0)
            valid[b, lab] = True

    return protos, valid, counts