# hyperbolic_pose/losses/hierarchy_loss.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


TensorLike = Union[torch.Tensor, list]


def _quantiles(x: torch.Tensor, qs=(0.5, 0.9, 0.99)) -> Dict[str, float]:
    if x.numel() == 0:
        return {f"p{int(q*100)}": float("nan") for q in qs}
    x = x.detach().flatten()
    out = {}
    for q in qs:
        out[f"p{int(q*100)}"] = float(torch.quantile(x, torch.tensor(q, device=x.device)).item())
    return out


class PoincareBall:
    """
    Poincaré ball model with curvature -c (c>0).
    Implemented in a self-contained way so you don't depend on external manifold libs.
    """

    @staticmethod
    def project(x: torch.Tensor, *, c: float = 1.0, eps: float = 1e-5) -> torch.Tensor:
        # Ensure ||x|| < 1/sqrt(c)
        if c <= 0:
            raise ValueError("curvature c must be > 0 for Poincaré ball distance")
        max_norm = (1.0 - eps) / (c ** 0.5)
        norm = torch.linalg.norm(x, dim=-1, keepdim=True).clamp_min(1e-12)
        scale = torch.clamp(max_norm / norm, max=1.0)
        return x * scale

    @staticmethod
    def dist(x: torch.Tensor, y: torch.Tensor, *, c: float = 1.0, eps: float = 1e-5) -> torch.Tensor:
        """
        d_c(x,y) = (1/sqrt(c)) * arcosh(1 + 2c||x-y||^2 / ((1-c||x||^2)(1-c||y||^2)))
        """
        x = PoincareBall.project(x, c=c, eps=eps)
        y = PoincareBall.project(y, c=c, eps=eps)

        x2 = (x * x).sum(dim=-1)
        y2 = (y * y).sum(dim=-1)
        xy2 = ((x - y) ** 2).sum(dim=-1)

        # denom = (1 - c||x||^2)(1 - c||y||^2)
        denom = (1.0 - c * x2).clamp_min(eps) * (1.0 - c * y2).clamp_min(eps)
        z = 1.0 + 2.0 * c * xy2 / denom
        z = z.clamp_min(1.0 + eps)

        # torch.acosh is fine with clamp. Keep stable.
        return torch.acosh(z) / (c ** 0.5)


def _sample_pairs_per_image(
    valid_idx: torch.Tensor,
    n_pairs: int,
    *,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    valid_idx: (M,) indices
    return a_idx, b_idx of shape (n_pairs,)
    """
    m = int(valid_idx.numel())
    if m < 2 or n_pairs <= 0:
        return valid_idx.new_empty((0,)), valid_idx.new_empty((0,))
    # sample with replacement is OK; prevents corner cases
    ia = torch.randint(0, m, (n_pairs,), device=valid_idx.device, generator=generator)
    ib = torch.randint(0, m, (n_pairs,), device=valid_idx.device, generator=generator)
    return valid_idx[ia], valid_idx[ib]


def _sample_triplets_per_image(
    valid_idx: torch.Tensor,
    labels: torch.Tensor,
    tree_dist: torch.Tensor,
    n_triplets: int,
    *,
    generator: Optional[torch.Generator] = None,
    max_tries: int = 10,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sample triplets (a,p,n) such that tree_dist(a,p) < tree_dist(a,n).
    Works for both prototype and pixel sampling, since labels define the taxonomy leaf id.

    Returns empty tensors if not enough valid points.
    """
    m = int(valid_idx.numel())
    if m < 3 or n_triplets <= 0:
        e = valid_idx.new_empty((0,))
        return e, e, e

    # Pre-fetch label ids for the valid positions
    labs = labels[valid_idx]  # (m,)

    a_list, p_list, n_list = [], [], []
    # light Python loop: n_triplets is typically <= 1024, OK
    for _ in range(n_triplets):
        ok = False
        for _try in range(max_tries):
            ia = torch.randint(0, m, (1,), device=valid_idx.device, generator=generator).item()
            ip = torch.randint(0, m, (1,), device=valid_idx.device, generator=generator).item()
            in_ = torch.randint(0, m, (1,), device=valid_idx.device, generator=generator).item()
            if ia == ip or ia == in_ or ip == in_:
                continue
            la = int(labs[ia].item())
            lp = int(labs[ip].item())
            ln = int(labs[in_].item())
            dap = int(tree_dist[la, lp].item())
            dan = int(tree_dist[la, ln].item())
            if dap == dan:
                continue
            # define near/far
            if dap < dan:
                a_list.append(valid_idx[ia])
                p_list.append(valid_idx[ip])
                n_list.append(valid_idx[in_])
                ok = True
                break
            elif dan < dap:
                a_list.append(valid_idx[ia])
                p_list.append(valid_idx[in_])
                n_list.append(valid_idx[ip])
                ok = True
                break
        if not ok:
            # if we fail too often, just stop early
            break

    if len(a_list) == 0:
        e = valid_idx.new_empty((0,))
        return e, e, e
    return torch.stack(a_list), torch.stack(p_list), torch.stack(n_list)


@dataclass
class HierarchyLossStats:
    alpha: float
    nan_count: int
    d_stats: Dict[str, float]
    norm_stats: Dict[str, float]
    num_pairs: int
    num_triplets: int


class HierarchyLoss(nn.Module):
    """
    Hierarchy loss for embeddings with either Poincaré-ball (hyperbolic) or Euclidean distance.

    Inputs:
      x      : (B, N, D) embeddings
      labels : (B, N) int64 label ids in [0..L-1]
      valid  : (B, N) bool mask (optional); True = use this sample for hierarchy loss

    Modes:
      - regression: Huber between d(xi,xj) and alpha * tree_dist(label_i,label_j)
      - ranking: triplet margin enforcing tree_dist(a,p) < tree_dist(a,n) => d(a,p) < d(a,n)

    Notes:
      - Use prototype sampling first (N=L) to keep it cheap and stable.
      - This module avoids O(N^2) by sampling pairs/triplets.
    """

    def __init__(
        self,
        tree_dist: TensorLike,
        *,
        mode: str = "regression",  # "regression" | "ranking"
        geometry: str = "poincare",  # "poincare" | "euclidean"
        curvature: float = 1.0,
        eps: float = 1e-5,
        # sampling
        pairs_per_batch: int = 1024,
        triplets_per_batch: int = 1024,
        # regression
        huber_beta: float = 1.0,
        alpha_init: Optional[float] = 0.0,  # None/<=0 means estimate from batch
        alpha_ema: float = 0.9,  # EMA update factor
        alpha_warmup_steps: int = 50,  # steps to start EMA update
        same_class_target: float = 0.1,  # avoid collapse on D=0 pairs
        # ranking
        margin: float = 0.2,
        # misc
        nan_to_num: bool = True,
    ):
        super().__init__()
        td = torch.as_tensor(tree_dist, dtype=torch.long)
        if td.dim() != 2 or td.shape[0] != td.shape[1]:
            raise ValueError(f"tree_dist must be (L,L), got {tuple(td.shape)}")
        self.register_buffer("tree_dist", td, persistent=True)

        self.mode = mode
        self.geometry = str(geometry).lower().strip()
        self.curvature = float(curvature)
        self.eps = float(eps)

        self.pairs_per_batch = int(pairs_per_batch)
        self.triplets_per_batch = int(triplets_per_batch)

        self.huber_beta = float(huber_beta)
        self.same_class_target = float(same_class_target)

        self.margin = float(margin)
        self.nan_to_num = bool(nan_to_num)

        # alpha scaling: estimate from batch if not provided
        alpha_init_v = 0.0 if alpha_init is None else float(alpha_init)
        init = 1.0 if alpha_init_v <= 0.0 else float(alpha_init_v)
        self.register_buffer("alpha", torch.tensor(init, dtype=torch.float32), persistent=True)
        self.is_dynamic_alpha = alpha_init_v <= 0.0
        self.alpha_ema = float(alpha_ema)
        self.alpha_warmup_steps = int(alpha_warmup_steps)
        self.register_buffer("step", torch.tensor(0, dtype=torch.long), persistent=False)

        if self.geometry not in {"poincare", "euclidean"}:
            raise ValueError(f"Unknown geometry: {geometry!r} (expected 'poincare' or 'euclidean')")

    def _dist(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if self.geometry == "poincare":
            return PoincareBall.dist(a, b, c=self.curvature, eps=self.eps)
        # Euclidean
        return torch.linalg.norm(a - b, dim=-1)

    def _maybe_update_alpha(self, d: torch.Tensor, Dij: torch.Tensor):
        """
        Estimate alpha = median(d) / median(Dij>0) and EMA update.
        """
        if not self.is_dynamic_alpha:
            return
        # Only update after warmup
        self.step += 1
        if int(self.step.item()) < self.alpha_warmup_steps:
            return

        Dij_pos = Dij.detach().float()
        mask = Dij_pos > 0
        if mask.sum().item() < 8:
            return

        d_med = torch.median(d.detach().float())
        D_med = torch.median(Dij_pos[mask])
        if torch.isfinite(d_med) and torch.isfinite(D_med) and D_med.item() > 0:
            new_alpha = (d_med / D_med).clamp(1e-3, 1e3)
            next_alpha = self.alpha_ema * self.alpha + (1.0 - self.alpha_ema) * new_alpha
            self.alpha = torch.clamp(next_alpha, min=0.2)

    def forward(
        self,
        x: torch.Tensor,
        labels: torch.Tensor,
        *,
        valid: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
        return_stats: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, HierarchyLossStats]]:
        """
        Returns:
          loss or (loss, stats)
        """
        if x.dim() != 3:
            raise ValueError(f"x must be (B,N,D), got {tuple(x.shape)}")
        if labels.dim() != 2:
            raise ValueError(f"labels must be (B,N), got {tuple(labels.shape)}")
        B, N, D = x.shape
        if labels.shape[0] != B or labels.shape[1] != N:
            raise ValueError("labels must match x in (B,N)")

        if valid is None:
            valid = torch.ones((B, N), device=x.device, dtype=torch.bool)
        else:
            if valid.shape != (B, N):
                raise ValueError(f"valid must be (B,N)={B,N}, got {tuple(valid.shape)}")
            valid = valid.bool()

        # project once to be safe (hyperbolic only)
        if self.geometry == "poincare":
            x = PoincareBall.project(x, c=self.curvature, eps=self.eps)

        # stats helpers
        nan_count = 0
        norm = torch.linalg.norm(x, dim=-1)
        norm_stats = _quantiles(norm, qs=(0.5, 0.9, 0.99))
        norm_max = float(norm.detach().max().item()) if norm.numel() else float("nan")
        norm_stats["max"] = norm_max

        if self.mode == "regression":
            # sample pairs
            per_img = max(1, self.pairs_per_batch // max(B, 1))
            a_all, b_all, ba_all = [], [], []
            for b in range(B):
                vidx = torch.nonzero(valid[b], as_tuple=False).squeeze(1)
                ai, bi = _sample_pairs_per_image(vidx, per_img, generator=generator)
                if ai.numel() == 0:
                    continue
                a_all.append(ai)
                b_all.append(bi)
                ba_all.append(torch.full_like(ai, b))

            if len(a_all) == 0:
                loss = x.sum() * 0.0
                stats = HierarchyLossStats(
                    alpha=float(self.alpha.item()),
                    nan_count=0,
                    d_stats=_quantiles(x.new_empty((0,))),
                    norm_stats=norm_stats,
                    num_pairs=0,
                    num_triplets=0,
                )
                return (loss, stats) if return_stats else loss

            a_idx = torch.cat(a_all, dim=0)
            b_idx = torch.cat(b_all, dim=0)
            batch_idx = torch.cat(ba_all, dim=0)

            xa = x[batch_idx, a_idx]  # (P,D)
            xb = x[batch_idx, b_idx]  # (P,D)

            d = self._dist(xa, xb)

            la = labels[batch_idx, a_idx].clamp_min(0).clamp_max(self.tree_dist.shape[0] - 1)
            lb = labels[batch_idx, b_idx].clamp_min(0).clamp_max(self.tree_dist.shape[0] - 1)
            Dij = self.tree_dist[la, lb].to(d.dtype)  # (P,)

            # avoid collapse from Dij==0 pairs
            if self.same_class_target > 0:
                Dij = torch.where(Dij == 0, torch.full_like(Dij, self.same_class_target), Dij)

            target = self.alpha.to(d.dtype) * Dij
            loss = F.smooth_l1_loss(d, target, beta=self.huber_beta, reduction="mean")

            if self.nan_to_num:
                if torch.isnan(loss) or torch.isinf(loss):
                    nan_count += 1
                    loss = torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)

            # update alpha from batch statistics (detach)
            self._maybe_update_alpha(d, Dij)

            d_stats = _quantiles(d, qs=(0.5, 0.9, 0.99))
            d_stats["mean"] = float(d.detach().mean().item())
            d_stats["max"] = float(d.detach().max().item())

            stats = HierarchyLossStats(
                alpha=float(self.alpha.item()),
                nan_count=nan_count,
                d_stats=d_stats,
                norm_stats=norm_stats,
                num_pairs=int(d.numel()),
                num_triplets=0,
            )
            return (loss, stats) if return_stats else loss

        elif self.mode == "ranking":
            per_img = max(1, self.triplets_per_batch // max(B, 1))
            a_all, p_all, n_all, ba_all = [], [], [], []
            for b in range(B):
                vidx = torch.nonzero(valid[b], as_tuple=False).squeeze(1)
                ai, pi, ni = _sample_triplets_per_image(
                    vidx, labels[b], self.tree_dist, per_img, generator=generator
                )
                if ai.numel() == 0:
                    continue
                a_all.append(ai)
                p_all.append(pi)
                n_all.append(ni)
                ba_all.append(torch.full_like(ai, b))

            if len(a_all) == 0:
                loss = x.sum() * 0.0
                stats = HierarchyLossStats(
                    alpha=float(self.alpha.item()),
                    nan_count=0,
                    d_stats=_quantiles(x.new_empty((0,))),
                    norm_stats=norm_stats,
                    num_pairs=0,
                    num_triplets=0,
                )
                return (loss, stats) if return_stats else loss

            a_idx = torch.cat(a_all, dim=0)
            p_idx = torch.cat(p_all, dim=0)
            n_idx = torch.cat(n_all, dim=0)
            batch_idx = torch.cat(ba_all, dim=0)

            xa = x[batch_idx, a_idx]
            xp = x[batch_idx, p_idx]
            xn = x[batch_idx, n_idx]

            d_ap = self._dist(xa, xp)
            d_an = self._dist(xa, xn)

            loss = F.relu(self.margin + d_ap - d_an).mean()

            if self.nan_to_num:
                if torch.isnan(loss) or torch.isinf(loss):
                    nan_count += 1
                    loss = torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)

            # for logging only
            d = torch.cat([d_ap.detach(), d_an.detach()], dim=0)
            d_stats = _quantiles(d, qs=(0.5, 0.9, 0.99))
            d_stats["mean"] = float(d.mean().item())
            d_stats["max"] = float(d.max().item())

            stats = HierarchyLossStats(
                alpha=float(self.alpha.item()),
                nan_count=nan_count,
                d_stats=d_stats,
                norm_stats=norm_stats,
                num_pairs=0,
                num_triplets=int(d_ap.numel()),
            )
            return (loss, stats) if return_stats else loss

        else:
            raise ValueError(f"Unknown mode: {self.mode} (expected 'regression' or 'ranking')")
