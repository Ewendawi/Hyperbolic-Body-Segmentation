"""hyperbolic_head.py
Notation:
  - Input feature map: F ∈ R^{B,C,H,W}
  - Euclidean latent:  Z ∈ R^{B,d,H,W}
  - Hyperbolic embed:  H ∈ R^{B,d,H,W}, with ||H|| < 1/sqrt(c)

References (conceptual): Poincaré ball model, exp map at origin.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class HyperbolicStats:
    """Lightweight stats for debugging / logging."""

    z_norm_mean: float
    z_norm_max: float
    h_norm_mean: float
    h_norm_max: float


def _safe_norm(x: torch.Tensor, dim: int = 1, keepdim: bool = True, eps: float = 1e-6) -> torch.Tensor:
    """Euclidean norm with eps for stability."""

    # torch.linalg.norm is fine but a tad slower on some builds; keep it simple.
    return torch.sqrt(torch.clamp((x * x).sum(dim=dim, keepdim=keepdim), min=eps * eps))


def _inv_softplus(y: float) -> torch.Tensor:
    """Inverse of softplus for positive initialization."""
    # softplus(x) = log(1+exp(x)); inverse: x = log(exp(y)-1)
    y_t = torch.tensor(float(y))
    return torch.log(torch.expm1(y_t).clamp_min(1e-12))

def _as_scalar_tensor(x: float | torch.Tensor, *, like: torch.Tensor) -> torch.Tensor:
    """Convert x to a scalar tensor on like's device/dtype."""
    if isinstance(x, torch.Tensor):
        return x.to(device=like.device, dtype=like.dtype)
    return torch.tensor(float(x), device=like.device, dtype=like.dtype)

def _atanh(x: torch.Tensor) -> torch.Tensor:
    # Stable atanh for |x| < 1.
    return 0.5 * (torch.log1p(x) - torch.log1p(-x))


def project_to_poincare_ball(x: torch.Tensor, *, c: float = 1.0, clip_r: float = 1.0 - 1e-5) -> torch.Tensor:
    """Project points to the open Poincaré ball of radius 1/sqrt(c).

    Args:
        x: Tensor (..., d)
        c: Positive curvature parameter (ball radius = 1/sqrt(c)).
        clip_r: A safety margin in (0, 1). Points are scaled to have
                ||x|| <= clip_r * (1/sqrt(c)).

    Returns:
        Tensor with the same shape as x, guaranteed to be strictly inside the ball.
    """

    if isinstance(c, torch.Tensor):
        if torch.any(c.detach() <= 0):
            raise ValueError("Curvature c must be > 0")
    elif c <= 0:
        raise ValueError(f"Curvature c must be > 0, got {c}")

    # radius of the ball
    c_t = _as_scalar_tensor(c, like=x)
    radius = 1.0 / torch.sqrt(c_t)
    max_norm = clip_r * radius

    # norm over last dimension
    x_norm = torch.linalg.norm(x, dim=-1, keepdim=True)
    # scale factor <= 1
    scale = torch.minimum(max_norm / (x_norm + 1e-12), torch.ones_like(x_norm))
    return x * scale


def expmap0_poincare(z: torch.Tensor, *, c: float = 1.0, eps: float = 1e-6, clip_r: float = 1.0 - 1e-5) -> torch.Tensor:
    """Exponential map at origin for the Poincaré ball.

    For curvature c, exp_0 maps Euclidean tangent vectors z to the manifold:

        h = tanh( sqrt(c) * ||z|| ) * z / ( sqrt(c) * ||z|| )

    Then we clip to stay strictly inside the ball.

    Args:
        z: Tensor of shape (..., d)
        c: Positive curvature
        eps: Stability epsilon for division
        clip_r: Safety margin for projection

    Returns:
        h: Tensor (..., d) on the Poincaré ball.
    """

    if isinstance(c, torch.Tensor):
        if torch.any(c.detach() <= 0):
            raise ValueError("Curvature c must be > 0")
    elif c <= 0:
        raise ValueError(f"Curvature c must be > 0, got {c}")

    z_norm = torch.linalg.norm(z, dim=-1, keepdim=True)
    c_t = _as_scalar_tensor(c, like=z)
    sc = torch.sqrt(c_t)
    # denominator: sqrt(c) * ||z||
    denom = torch.clamp(sc * z_norm, min=eps)
    factor = torch.tanh(sc * z_norm) / denom
    h = factor * z
    # Keep strictly inside the ball
    h = project_to_poincare_ball(h, c=c, clip_r=clip_r)
    return h


def logmap0_poincare(x: torch.Tensor, *, c: float = 1.0, eps: float = 1e-6) -> torch.Tensor:
    """Log map at the origin for the Poincaré ball.

    Args:
        x: Tensor (..., d) inside the ball
        c: curvature > 0
        eps: numeric stability

    Returns:
        v in the tangent space at 0 with same shape as x

    Formula:
        log_0^c(x) = (1/sqrt(c)) * artanh(sqrt(c)||x||) * x / ||x||
    """

    if isinstance(c, torch.Tensor):
        if torch.any(c.detach() <= 0):
            raise ValueError("Curvature c must be > 0")
    elif c <= 0:
        raise ValueError(f"Curvature c must be > 0, got {c}")

    c_t = _as_scalar_tensor(c, like=x)
    sqrt_c = torch.sqrt(c_t)

    norm = torch.linalg.norm(x, dim=-1, keepdim=True).clamp_min(eps)
    scaled = (sqrt_c * norm).clamp_max(1.0 - eps)
    coef = _atanh(scaled) / scaled.clamp_min(eps)
    return (coef / sqrt_c) * x


def mobius_add_poincare(x: torch.Tensor, y: torch.Tensor, *, c: float = 1.0, eps: float = 1e-6) -> torch.Tensor:
    """Möbius addition on the Poincaré ball (curvature c).

    Args:
        x, y: Tensors (..., d) broadcastable to same shape
        c: curvature > 0
        eps: numeric stability
    """

    if isinstance(c, torch.Tensor):
        if torch.any(c.detach() <= 0):
            raise ValueError("Curvature c must be > 0")
    elif c <= 0:
        raise ValueError(f"Curvature c must be > 0, got {c}")

    c_t = _as_scalar_tensor(c, like=x)
    xy = (x * y).sum(dim=-1, keepdim=True)
    x2 = (x * x).sum(dim=-1, keepdim=True)
    y2 = (y * y).sum(dim=-1, keepdim=True)

    num = (1.0 + 2.0 * c_t * xy + c_t * y2) * x + (1.0 - c_t * x2) * y
    denom = 1.0 + 2.0 * c_t * xy + (c_t * c_t) * x2 * y2
    return num / denom.clamp_min(eps)


def poincare_distance(x: torch.Tensor, y: torch.Tensor, *, c: float = 1.0, eps: float = 1e-6) -> torch.Tensor:
    """Geodesic distance on the Poincaré ball.

    d(x,y) = (1/sqrt(c)) * arcosh( 1 + 2c * ||x-y||^2 / ((1-c||x||^2)(1-c||y||^2)) )

    Args:
        x, y: Tensors with the same shape (..., d)
        c: curvature (>0)
        eps: numeric stability

    Returns:
        distance tensor with shape (...,)

    Notes:
        This is intended for debug / metrics. For large-scale pairwise distances,
        you should vectorize carefully to avoid O(N^2) blowups.
    """

    if isinstance(c, torch.Tensor):
        if torch.any(c.detach() <= 0):
            raise ValueError("Curvature c must be > 0")
    elif c <= 0:
        raise ValueError(f"Curvature c must be > 0, got {c}")

    # Ensure inputs are inside ball (soft safety). This avoids NaNs in early debug.
    x = project_to_poincare_ball(x, c=c)
    y = project_to_poincare_ball(y, c=c)

    c_t = _as_scalar_tensor(c, like=x)
    x2 = (x * x).sum(dim=-1)
    y2 = (y * y).sum(dim=-1)
    diff2 = ((x - y) * (x - y)).sum(dim=-1)

    one = torch.ones((), device=x.device, dtype=x.dtype)
    # denominators must be positive
    denom = (one - c_t * x2) * (one - c_t * y2)
    denom = torch.clamp(denom, min=eps)

    arg = one + 2.0 * c_t * diff2 / denom
    # arcosh(x) is defined for x >= 1
    arg = torch.clamp(arg, min=1.0 + eps)

    # torch.acosh exists in modern torch
    return (1.0 / torch.sqrt(c_t)) * torch.acosh(arg)


class HyperbolicProjectionHead(nn.Module):
    """Per-pixel hyperbolic projection head for feature maps.

    Usage:
        head = HyperbolicProjectionHead(in_channels=C, embed_dim=32, curvature=1.0)
        h, z = head(F, return_z=True)

    The head does NOT implement any hyperbolic losses; it only provides the
    hyperbolic embeddings.
    """

    def __init__(
        self,
        in_channels: int,
        embed_dim: int = 32,
        curvature: float = 1.0,
        eps: float = 1e-6,
        clip_r: float = 1.0 - 1e-5,
        scale_init: float = 0.1,
        trainable_scale: bool = False,
        bias: bool = True,
        trainable_curvature: bool = False,
    ) -> None:
        super().__init__()

        if in_channels <= 0:
            raise ValueError(f"in_channels must be > 0, got {in_channels}")
        if embed_dim <= 0:
            raise ValueError(f"embed_dim must be > 0, got {embed_dim}")
        if curvature <= 0:
            raise ValueError(f"curvature must be > 0, got {curvature}")

        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=1, bias=bias)

        self.eps = float(eps)
        self.clip_r = float(clip_r)

        # Scale controls the magnitude of Z before expmap; prevents early tanh saturation.
        if scale_init <= 0:
            raise ValueError(f"scale_init must be > 0, got {scale_init}")

        if trainable_scale:
            self._scale_raw = nn.Parameter(_inv_softplus(scale_init))
            self._trainable_scale = True
        else:
            self.register_buffer("_scale", torch.tensor(float(scale_init)), persistent=False)
            self._trainable_scale = False

        if trainable_curvature:
            # Keep positivity via softplus; store inverse-softplus for correct initialization.
            self._curv_raw = nn.Parameter(_inv_softplus(curvature))
            self._trainable_curv = True
        else:
            self.register_buffer("_curv", torch.tensor(float(curvature)), persistent=False)
            self._trainable_curv = False


    def forward(self, feats: torch.Tensor, *, return_z: bool = False, return_stats: bool = False):
        """Project Euclidean features to Poincaré ball embeddings.

        Args:
            feats: (B, C, H, W) feature map
            return_z: whether to also return Euclidean latent Z
            return_stats: whether to also return HyperbolicStats

        Returns:
            If return_z and return_stats:
                (H, Z, stats)
            If return_z only:
                (H, Z)
            If return_stats only:
                (H, stats)
            Else:
                H
        """

        if feats.dim() != 4:
            raise ValueError(f"Expected feats of shape (B,C,H,W), got {tuple(feats.shape)}")

        z = self.proj(feats)  # (B, d, H, W)

        # Apply scale to avoid expmap tanh saturation (and boundary hugging).
        if self._trainable_scale:
            s_t = F.softplus(self._scale_raw).to(device=z.device, dtype=z.dtype)
        else:
            s_t = self._scale.to(device=z.device, dtype=z.dtype)
        z = z * s_t

        if self._trainable_curv:
            c_t = F.softplus(self._curv_raw).to(device=z.device, dtype=z.dtype)
        else:
            c_t = self._curv.to(device=z.device, dtype=z.dtype)

        # Exp map expects last dim as d; reshape to (..., d)
        z_perm = z.permute(0, 2, 3, 1).contiguous()  # (B, H, W, d)
        h_perm = expmap0_poincare(z_perm, c=c_t, eps=self.eps, clip_r=self.clip_r)
        h = h_perm.permute(0, 3, 1, 2).contiguous()  # (B, d, H, W)

        outs = []
        stats: Optional[HyperbolicStats] = None

        if return_stats:
            with torch.no_grad():
                z_norm = _safe_norm(z, dim=1, keepdim=False, eps=self.eps)  # (B,H,W)
                h_norm = _safe_norm(h, dim=1, keepdim=False, eps=self.eps)
                stats = HyperbolicStats(
                    z_norm_mean=float(z_norm.mean().cpu().item()),
                    z_norm_max=float(z_norm.max().cpu().item()),
                    h_norm_mean=float(h_norm.mean().cpu().item()),
                    h_norm_max=float(h_norm.max().cpu().item()),
                )

        if not return_z and not return_stats:
            return h

        outs.append(h)
        if return_z:
            outs.append(z)
        if return_stats:
            outs.append(stats)
        return tuple(outs)

    def curvature(self, *, like: torch.Tensor) -> torch.Tensor:
        if self._trainable_curv:
            return F.softplus(self._curv_raw).to(device=like.device, dtype=like.dtype)
        return self._curv.to(device=like.device, dtype=like.dtype)

    def curvature_item(self) -> float:
        if self._trainable_curv:
            # softplus keeps it positive
            return float(F.softplus(self._curv_raw).detach().cpu().item())
        return float(self._curv.detach().cpu().item())

    def _scale_item(self) -> float:
        """Return the current positive scale applied to Z before expmap."""
        if self._trainable_scale:
            return float(F.softplus(self._scale_raw).detach().cpu().item())
        return float(self._scale.detach().cpu().item())

    @torch.no_grad()
    def debug_checks(self, h: torch.Tensor) -> Dict[str, float]:
        """Quick checks you can call from training to ensure geometry sanity."""

        c = self.curvature_item() 
        radius = 1.0 / (c ** 0.5)
        h_perm = h.permute(0, 2, 3, 1).contiguous()
        h_norm = torch.linalg.norm(h_perm, dim=-1)
        return {
            "curvature": float(c),
            "scale": float(self._scale_item()),
            "radius": float(radius),
            "h_norm_mean": float(h_norm.mean().cpu().item()),
            "h_norm_max": float(h_norm.max().cpu().item()),
            "inside_ball": float((h_norm < radius).float().mean().cpu().item()),
        }


class HyperbolicPrototypeClassifier(nn.Module):
    def __init__(
        self,
        *,
        num_classes: int,
        embed_dim: int,
        temperature: float = 1.0,
        eps: float = 1e-6,
        clip_r: float = 1.0 - 1e-5,
        init_scale: float = 1e-3,
    ) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError(f"num_classes must be > 0, got {num_classes}")
        if embed_dim <= 0:
            raise ValueError(f"embed_dim must be > 0, got {embed_dim}")
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if init_scale <= 0:
            raise ValueError(f"init_scale must be > 0, got {init_scale}")

        self.num_classes = int(num_classes)
        self.embed_dim = int(embed_dim)
        self.temperature = float(temperature)
        self.eps = float(eps)
        self.clip_r = float(clip_r)

        self.prototype_tangent = nn.Parameter(init_scale * torch.randn(self.num_classes, self.embed_dim))
        self._last_proto_stats: Dict[str, float] | None = None

    @torch.no_grad()
    def get_last_proto_stats(self) -> Dict[str, float] | None:
        return None if self._last_proto_stats is None else dict(self._last_proto_stats)

    def forward(self, h: torch.Tensor, *, c: float | torch.Tensor) -> torch.Tensor:
        if h.dim() != 4:
            raise ValueError(f"Expected h of shape (B,d,H,W), got {tuple(h.shape)}")
        if h.shape[1] != self.embed_dim:
            raise ValueError(f"Expected h with d={self.embed_dim}, got d={h.shape[1]}")

        proto = expmap0_poincare(self.prototype_tangent, c=c, eps=self.eps, clip_r=self.clip_r)  # (K, d)
        with torch.no_grad():
            pn = torch.linalg.norm(proto, dim=-1)  # (K,)
            self._last_proto_stats = {
                "proto_norm_mean": float(pn.mean().detach().cpu().item()),
                "proto_norm_max": float(pn.max().detach().cpu().item()),
            }
        h_perm = h.permute(0, 2, 3, 1).contiguous()  # (B, H, W, d)

        dist = poincare_distance(
            h_perm.unsqueeze(-2),  # (B, H, W, 1, d)
            proto.view(1, 1, 1, self.num_classes, self.embed_dim),  # (1, 1, 1, K, d)
            c=c,
            eps=self.eps,
        )  # (B, H, W, K)

        logits = -dist / self.temperature
        return logits.permute(0, 3, 1, 2).contiguous()  # (B, K, H, W)


class HyperbolicGyroplaneClassifier(nn.Module):
    """Gyroplane (hyperbolic hyperplane) classifier in the Poincaré ball.

    For each class k, learns:
      - a normal vector a_k in the tangent space at 0 (unconstrained)
      - an anchor point p_k on the ball (stored in tangent, mapped by expmap0)

    Logits are computed via a gyroplane decision function:
        logit_k(x) = < a_k, log_0( (-p_k) ⊕ x ) > / T + b_k

    where ⊕ is Möbius addition and log_0 is the log map at the origin.
    """

    def __init__(
        self,
        *,
        num_classes: int,
        embed_dim: int,
        temperature: float = 1.0,
        eps: float = 1e-6,
        clip_r: float = 1.0 - 1e-5,
        init_p_scale: float = 1e-3,
        init_a_scale: float = 1e-2,
        bias: bool = True,
        num_chunk: int | None = None,
    ) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError(f"num_classes must be > 0, got {num_classes}")
        if embed_dim <= 0:
            raise ValueError(f"embed_dim must be > 0, got {embed_dim}")
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if init_p_scale <= 0:
            raise ValueError(f"init_p_scale must be > 0, got {init_p_scale}")
        if init_a_scale <= 0:
            raise ValueError(f"init_a_scale must be > 0, got {init_a_scale}")
        if num_chunk is not None and num_chunk <= 0:
            raise ValueError(f"num_chunk must be > 0, got {num_chunk}")

        self.num_classes = int(num_classes)
        self.embed_dim = int(embed_dim)
        self.temperature = float(temperature)
        self.eps = float(eps)
        self.clip_r = float(clip_r)
        self.num_chunk = None if num_chunk is None else int(num_chunk)

        self.p_tangent = nn.Parameter(init_p_scale * torch.randn(self.num_classes, self.embed_dim))
        self.a = nn.Parameter(init_a_scale * torch.randn(self.num_classes, self.embed_dim))
        self.bias = nn.Parameter(torch.zeros(self.num_classes)) if bias else None
        self._last_state: Dict[str, float] | None = None

    @torch.no_grad()
    def get_last_state(self) -> Dict[str, float] | None:
        return None if self._last_state is None else dict(self._last_state)

    # Compatibility with train.py logging hook (prototype classifier exposes this name).
    @torch.no_grad()
    def get_last_proto_stats(self) -> Dict[str, float] | None:
        return self.get_last_state()

    def forward(self, h: torch.Tensor, *, c: float | torch.Tensor) -> torch.Tensor:
        if h.dim() != 4:
            raise ValueError(f"Expected h of shape (B,d,H,W), got {tuple(h.shape)}")
        if h.shape[1] != self.embed_dim:
            raise ValueError(f"Expected h with d={self.embed_dim}, got d={h.shape[1]}")

        # p on the ball: (K, d)
        p = expmap0_poincare(self.p_tangent, c=c, eps=self.eps, clip_r=self.clip_r)
        with torch.no_grad():
            p_norm = torch.linalg.norm(p, dim=-1)  # (K,)
            a_norm = torch.linalg.norm(self.a, dim=-1)  # (K,)

            st: Dict[str, float] = {
                "p_norm_mean": float(p_norm.mean().detach().cpu().item()),
                "p_norm_max": float(p_norm.max().detach().cpu().item()),
                "a_norm_mean": float(a_norm.mean().detach().cpu().item()),
                "a_norm_max": float(a_norm.max().detach().cpu().item()),
            }
            if self.bias is not None:
                b = self.bias.detach()
                st.update({
                    "bias_mean": float(b.mean().cpu().item()),
                    "bias_absmax": float(b.abs().max().cpu().item()),
                })
            self._last_state = st

        h_perm = h.permute(0, 2, 3, 1).contiguous()  # (B, H, W, d)

        chunk_size: int | None
        if self.num_chunk is None or self.num_chunk <= 1:
            chunk_size = None
        else:
            # ceil(num_classes / num_chunk)
            chunk_size = (self.num_classes + self.num_chunk - 1) // self.num_chunk

        if chunk_size is None or chunk_size >= self.num_classes:
            # u = (-p) ⊕ h -> (B, H, W, K, d)
            u = mobius_add_poincare(
                (-p).view(1, 1, 1, self.num_classes, self.embed_dim),
                h_perm.unsqueeze(-2),
                c=c,
                eps=self.eps,
            )
            v = logmap0_poincare(u, c=c, eps=self.eps)  # (B, H, W, K, d)

            a = self.a.view(1, 1, 1, self.num_classes, self.embed_dim)
            logits = (v * a).sum(dim=-1) / self.temperature  # (B, H, W, K)
            if self.bias is not None:
                logits = logits + self.bias.view(1, 1, 1, self.num_classes)
        else:
            # Chunk over classes to reduce peak memory from O(B*H*W*K*d) to O(B*H*W*chunk*d).
            logits_chunks: list[torch.Tensor] = []
            for start in range(0, self.num_classes, chunk_size):
                end = min(self.num_classes, start + chunk_size)
                k = end - start

                p_k = p[start:end]  # (k, d)
                a_k = self.a[start:end]  # (k, d)

                u = mobius_add_poincare(
                    (-p_k).view(1, 1, 1, k, self.embed_dim),
                    h_perm.unsqueeze(-2),
                    c=c,
                    eps=self.eps,
                )
                v = logmap0_poincare(u, c=c, eps=self.eps)  # (B, H, W, k, d)

                logits_k = (v * a_k.view(1, 1, 1, k, self.embed_dim)).sum(dim=-1) / self.temperature
                if self.bias is not None:
                    logits_k = logits_k + self.bias[start:end].view(1, 1, 1, k)
                logits_chunks.append(logits_k)

            logits = torch.cat(logits_chunks, dim=-1)  # (B, H, W, K)
        return logits.permute(0, 3, 1, 2).contiguous()  # (B, K, H, W)
