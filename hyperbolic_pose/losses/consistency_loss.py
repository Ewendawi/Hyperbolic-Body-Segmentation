# hyperbolic_pose/losses/consistency_loss.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


TensorLike = Union[torch.Tensor, list]


class PoincareBallOps:
    """Small, self-contained Poincaré ball ops (curvature c>0)."""

    @staticmethod
    def project(x: torch.Tensor, *, c: float = 1.0, eps: float = 1e-5) -> torch.Tensor:
        if c <= 0:
            raise ValueError("curvature c must be > 0")
        max_norm = (1.0 - eps) / (c**0.5)
        n = torch.linalg.norm(x, dim=-1, keepdim=True).clamp_min(1e-12)
        scale = torch.clamp(max_norm / n, max=1.0)
        return x * scale

    @staticmethod
    def dist(x: torch.Tensor, y: torch.Tensor, *, c: float = 1.0, eps: float = 1e-5) -> torch.Tensor:
        # same as in hierarchy_loss.py
        x = PoincareBallOps.project(x, c=c, eps=eps)
        y = PoincareBallOps.project(y, c=c, eps=eps)

        x2 = (x * x).sum(dim=-1)
        y2 = (y * y).sum(dim=-1)
        xy2 = ((x - y) ** 2).sum(dim=-1)

        denom = (1.0 - c * x2).clamp_min(eps) * (1.0 - c * y2).clamp_min(eps)
        z = 1.0 + 2.0 * c * xy2 / denom
        z = z.clamp_min(1.0 + eps)
        return torch.acosh(z) / (c**0.5)

    @staticmethod
    def exp0(v: torch.Tensor, *, c: float = 1.0, eps: float = 1e-5) -> torch.Tensor:
        # Exp at origin: tanh(sqrt(c)||v||) * v / (sqrt(c)||v||)
        if c <= 0:
            raise ValueError("curvature c must be > 0")
        vnorm = torch.linalg.norm(v, dim=-1, keepdim=True).clamp_min(eps)
        sc = c**0.5
        out = torch.tanh(sc * vnorm) * v / (sc * vnorm)
        return PoincareBallOps.project(out, c=c, eps=eps)

    @staticmethod
    def log0(x: torch.Tensor, *, c: float = 1.0, eps: float = 1e-5) -> torch.Tensor:
        # Log at origin: artanh(sqrt(c)||x||) * x / (sqrt(c)||x||)
        if c <= 0:
            raise ValueError("curvature c must be > 0")
        x = PoincareBallOps.project(x, c=c, eps=eps)
        xnorm = torch.linalg.norm(x, dim=-1, keepdim=True).clamp_min(eps)
        sc = c**0.5
        # torch.atanh exists in modern torch; use stable fallback otherwise
        if hasattr(torch, "atanh"):
            a = torch.atanh(sc * xnorm).clamp_max(1e6)
        else:
            z = (sc * xnorm).clamp_max(1 - eps)
            a = 0.5 * (torch.log1p(z) - torch.log1p(-z))
        return a * x / (sc * xnorm)

    @staticmethod
    def tangent_mean(h: torch.Tensor, *, c: float = 1.0, eps: float = 1e-5) -> torch.Tensor:
        """
        Approximate Fréchet mean by averaging in tangent space at origin:
          mean = Exp0( mean(Log0(h_i)) )
        h: (..., M, D)
        return: (..., D)
        """
        v = PoincareBallOps.log0(h, c=c, eps=eps)
        vbar = v.mean(dim=-2)
        return PoincareBallOps.exp0(vbar, c=c, eps=eps)


def _invert_label_to_leaf(label_to_leaf: Dict[int, str]) -> Dict[str, int]:
    inv: Dict[str, int] = {}
    for k, name in label_to_leaf.items():
        inv[str(name)] = int(k)
    return inv


def build_internal_groups_from_taxonomy(
    taxonomy: Dict[str, object],
    *,
    exclude_root: bool = True,
    exclude_full_set: bool = True,
) -> List[List[int]]:
    """
    Build label-id groups for internal nodes:
      group(node) = all leaf labels under that node (size >= 2)

    taxonomy expects keys:
      - parent: Dict[str,str]
      - children: Dict[str, List[str]]
      - label_to_leaf: Dict[int,str]
      - num_labels: int
    """
    parent: Dict[str, str] = taxonomy.get("parent", {})  # type: ignore
    children: Dict[str, List[str]] = taxonomy.get("children", {})  # type: ignore
    label_to_leaf: Dict[int, str] = taxonomy.get("label_to_leaf", {})  # type: ignore
    num_labels: int = int(taxonomy.get("num_labels", len(label_to_leaf)))

    inv_leaf = _invert_label_to_leaf(label_to_leaf)

    # roots = nodes that are never a child
    roots = []
    for n in children.keys():
        if n not in parent:
            roots.append(n)

    groups: List[List[int]] = []
    for node, chs in children.items():
        if not chs:
            continue  # leaf node
        if exclude_root and node in roots:
            continue

        # collect leaf labels under node
        stack = [node]
        leaf_labels: List[int] = []
        seen = set()
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            if u in inv_leaf:
                leaf_labels.append(inv_leaf[u])
                continue
            for v in children.get(u, []):
                stack.append(v)

        leaf_labels = sorted(set(leaf_labels))
        if len(leaf_labels) < 2:
            continue
        if exclude_full_set and len(leaf_labels) >= num_labels:
            continue
        groups.append(leaf_labels)

    # dedupe identical groups
    uniq = []
    seen = set()
    for g in groups:
        key = tuple(g)
        if key not in seen:
            seen.add(key)
            uniq.append(g)
    return uniq


@dataclass
class ConsistencyLossStats:
    mode: str
    groups_total: int
    groups_used: int
    edges_total: int
    edges_used: int
    proto_coverage: float  # % labels with prototypes per batch (avg)
    nan_count: int


class ConsistencyLoss(nn.Module):
    """
    Consistency loss using hyperbolic samples.

    Inputs:
      x      : (B, N, D) hyperbolic embeddings (Poincaré ball)
      labels : (B, N) label ids in [0..L-1]
      valid  : (B, N) boolean mask

    Modes:
      - tangent_mean (recommended): for each internal group G, compute barycenter and pull members to it
      - edge (simple): for near label pairs (tree_dist == edge_hops), pull them close (hinge or pull)

    This is purposely prototype-level (computed from sampled pixels) to avoid O((HW)^2).
    """

    def __init__(
        self,
        *,
        num_classes: int,
        taxonomy: Optional[Dict[str, object]] = None,
        tree_dist: Optional[TensorLike] = None,
        mode: str = "tangent_mean",  # tangent_mean | edge
        curvature: float = 1.0,
        eps: float = 1e-6,
        ignore_index: Optional[int] = 0,
        # tangent_mean mode
        min_children: int = 2,
        # edge mode
        edge_hops: int = 2,
        edge_pairs_per_image: int = 128,
        edge_loss: str = "hinge",  # hinge | pull
        edge_tau: float = 1.0,
        nan_to_num: bool = True,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.mode = str(mode)
        self.curvature = float(curvature)
        self.eps = float(eps)
        self.ignore_index = ignore_index
        self.min_children = int(min_children)
        self.nan_to_num = bool(nan_to_num)

        self.groups: List[List[int]] = []
        if taxonomy is not None:
            self.groups = build_internal_groups_from_taxonomy(taxonomy)

        # edge adjacency (optional)
        self.edge_hops = int(edge_hops)
        self.edge_pairs_per_image = int(edge_pairs_per_image)
        self.edge_loss = str(edge_loss)
        self.edge_tau = float(edge_tau)

        edge_pairs: List[Tuple[int, int]] = []
        if tree_dist is not None:
            td = torch.as_tensor(tree_dist, dtype=torch.long)
            if td.dim() != 2 or td.shape[0] != td.shape[1]:
                raise ValueError(f"tree_dist must be (L,L), got {tuple(td.shape)}")
            if td.shape[0] != self.num_classes:
                # allow mismatch but warn via runtime use; keep consistent in config ideally
                pass
            # build label-label pairs at given hop distance (usually 2 for leaf siblings)
            for i in range(min(td.shape[0], self.num_classes)):
                for j in range(i + 1, min(td.shape[1], self.num_classes)):
                    if ignore_index is not None and (i == ignore_index or j == ignore_index):
                        continue
                    if int(td[i, j].item()) == self.edge_hops:
                        edge_pairs.append((i, j))
        self.register_buffer(
            "edge_pairs",
            torch.tensor(edge_pairs, dtype=torch.long) if edge_pairs else torch.empty((0, 2), dtype=torch.long),
            persistent=True,
        )

    def _compute_label_prototypes(
        self,
        x: torch.Tensor,
        labels: torch.Tensor,
        valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Build per-label hyperbolic prototypes via tangent mean of sampled points.
        Returns:
          protos: (B, L, D)
          proto_valid: (B, L)
        """
        B, N, D = x.shape
        L = self.num_classes

        protos = torch.zeros((B, L, D), device=x.device, dtype=x.dtype)
        proto_valid = torch.zeros((B, L), device=x.device, dtype=torch.bool)

        x = PoincareBallOps.project(x, c=self.curvature, eps=self.eps)

        for b in range(B):
            for k in range(L):
                if self.ignore_index is not None and k == int(self.ignore_index):
                    continue
                m = valid[b] & (labels[b] == k)
                if m.any():
                    hk = x[b, m]  # (M,D)
                    protos[b, k] = PoincareBallOps.tangent_mean(hk.unsqueeze(0), c=self.curvature, eps=self.eps)[0]
                    proto_valid[b, k] = True

        return protos, proto_valid

    def forward(
        self,
        x: torch.Tensor,
        labels: torch.Tensor,
        *,
        valid: Optional[torch.Tensor] = None,
        return_stats: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, ConsistencyLossStats]]:
        if x.dim() != 3:
            raise ValueError(f"x must be (B,N,D), got {tuple(x.shape)}")
        if labels.dim() != 2:
            raise ValueError(f"labels must be (B,N), got {tuple(labels.shape)}")
        B, N, D = x.shape
        if labels.shape != (B, N):
            raise ValueError("labels must match x in (B,N)")

        if valid is None:
            valid = torch.ones((B, N), device=x.device, dtype=torch.bool)
        else:
            valid = valid.bool()

        nan_count = 0

        protos, proto_valid = self._compute_label_prototypes(x, labels, valid)
        # coverage (avg over batch): fraction of labels that appear
        coverage = proto_valid.float().mean(dim=1).mean().item() if proto_valid.numel() else 0.0

        if self.mode == "tangent_mean":
            groups_total = len(self.groups)
            groups_used = 0
            loss_sum = x.new_tensor(0.0)

            if groups_total == 0:
                # no taxonomy groups available => no-op loss
                loss = loss_sum
                stats = ConsistencyLossStats(
                    mode=self.mode,
                    groups_total=0,
                    groups_used=0,
                    edges_total=int(self.edge_pairs.shape[0]),
                    edges_used=0,
                    proto_coverage=float(coverage),
                    nan_count=0,
                )
                return (loss, stats) if return_stats else loss

            for b in range(B):
                for g in self.groups:
                    idx = [k for k in g if proto_valid[b, k].item()]
                    if len(idx) < self.min_children:
                        continue
                    h_members = protos[b, idx]  # (m,D)
                    h_bar = PoincareBallOps.tangent_mean(h_members.unsqueeze(0), c=self.curvature, eps=self.eps)[0]
                    d = PoincareBallOps.dist(h_members, h_bar.unsqueeze(0).expand_as(h_members),
                                             c=self.curvature, eps=self.eps)
                    loss_sum = loss_sum + d.mean()
                    groups_used += 1

            loss = loss_sum / max(groups_used, 1)

            if self.nan_to_num and (torch.isnan(loss) or torch.isinf(loss)):
                nan_count += 1
                loss = torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)

            stats = ConsistencyLossStats(
                mode=self.mode,
                groups_total=groups_total,
                groups_used=groups_used,
                edges_total=int(self.edge_pairs.shape[0]),
                edges_used=0,
                proto_coverage=float(coverage),
                nan_count=nan_count,
            )
            return (loss, stats) if return_stats else loss

        elif self.mode == "edge":
            edges_total = int(self.edge_pairs.shape[0])
            edges_used = 0
            loss_sum = x.new_tensor(0.0)

            if edges_total == 0:
                loss = loss_sum
                stats = ConsistencyLossStats(
                    mode=self.mode,
                    groups_total=len(self.groups),
                    groups_used=0,
                    edges_total=0,
                    edges_used=0,
                    proto_coverage=float(coverage),
                    nan_count=0,
                )
                return (loss, stats) if return_stats else loss

            pairs = self.edge_pairs  # (P,2)
            for b in range(B):
                # filter to pairs where both protos exist
                pv = proto_valid[b]  # (L,)
                ok = pv[pairs[:, 0]] & pv[pairs[:, 1]]
                idx = torch.nonzero(ok, as_tuple=False).squeeze(1)
                if idx.numel() == 0:
                    continue

                # sample a subset to keep it cheap
                K = min(self.edge_pairs_per_image, int(idx.numel()))
                if K < int(idx.numel()):
                    sel = idx[torch.randperm(idx.numel(), device=idx.device)[:K]]
                else:
                    sel = idx

                ij = pairs[sel]  # (K,2)
                hi = protos[b, ij[:, 0]]  # (K,D)
                hj = protos[b, ij[:, 1]]  # (K,D)
                d = PoincareBallOps.dist(hi, hj, c=self.curvature, eps=self.eps)

                if self.edge_loss == "pull":
                    l = d.mean()
                else:  # hinge
                    l = F.relu(d - self.edge_tau).mean()

                loss_sum = loss_sum + l
                edges_used += 1

            loss = loss_sum / max(edges_used, 1)

            if self.nan_to_num and (torch.isnan(loss) or torch.isinf(loss)):
                nan_count += 1
                loss = torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)

            stats = ConsistencyLossStats(
                mode=self.mode,
                groups_total=len(self.groups),
                groups_used=0,
                edges_total=edges_total,
                edges_used=edges_used,
                proto_coverage=float(coverage),
                nan_count=nan_count,
            )
            return (loss, stats) if return_stats else loss

        else:
            raise ValueError(f"Unknown mode={self.mode} (expected 'tangent_mean' or 'edge')")