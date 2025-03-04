"""radial_penalty_loss.py

Standalone radial penalty loss for hyperbolic (Poincaré ball) prototypes.

This is intentionally independent from any particular classifier module. It
operates on prototype parameters in the tangent space at the origin.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from hyperbolic_pose.models.hyperbolic_head import _as_scalar_tensor, expmap0_poincare, project_to_poincare_ball


class RadialPenaltyLoss(nn.Module):
    """Soft constraint discouraging prototype boundary-hugging.

    Computes a scalar penalty from prototype tangent vectors by mapping them to
    the Poincaré ball with `expmap0_poincare` and penalizing large radius
    fractions.
    """

    def __init__(
        self,
        *,
        r0: float = 0.95,
        mode: str = "hinge",
        eps: float = 1e-6,
        clip_r: float = 1.0 - 1e-5,
    ) -> None:
        super().__init__()
        if not (0.0 < float(r0) < 1.0):
            raise ValueError(f"r0 must be in (0,1), got {r0}")
        if mode not in ("hinge", "barrier"):
            raise ValueError(f"mode must be 'hinge' or 'barrier', got {mode}")
        if eps <= 0:
            raise ValueError(f"eps must be > 0, got {eps}")
        if not (0.0 < float(clip_r) < 1.0):
            raise ValueError(f"clip_r must be in (0,1), got {clip_r}")

        self.r0 = float(r0)
        self.mode = str(mode)
        self.eps = float(eps)
        self.clip_r = float(clip_r)

    def forward(
        self,
        prototype_tangent: torch.Tensor,
        *,
        c: float | torch.Tensor,
        return_stats: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        if prototype_tangent.dim() != 2:
            raise ValueError(
                f"Expected prototype_tangent of shape (K,d), got {tuple(prototype_tangent.shape)}"
            )

        proto = expmap0_poincare(
            prototype_tangent,
            c=c,
            eps=self.eps,
            clip_r=self.clip_r,
        )  # (K, d)
        c_t = _as_scalar_tensor(c, like=proto)
        radius = 1.0 / torch.sqrt(c_t)
        proto_norm = torch.linalg.norm(proto, dim=-1)  # (K,)
        r_frac = (proto_norm / radius).clamp_max(1.0 - self.eps)  # normalized to (0,1)

        if self.mode == "hinge":
            loss = F.relu(r_frac - self.r0).mean()
        else:
            # Barrier that grows quickly near the boundary.
            loss = (-torch.log((1.0 - r_frac.pow(2)).clamp_min(self.eps))).mean()

        if not return_stats:
            return loss

        with torch.no_grad():
            over = (r_frac > self.r0).float()
            stats = {
                "mode": self.mode,
                "r0": float(self.r0),
                "c": float(_as_scalar_tensor(c, like=proto).detach().cpu().item()),
                "radius": float(radius.detach().cpu().item()),
                "r_frac_mean": float(r_frac.mean().detach().cpu().item()),
                "r_frac_max": float(r_frac.max().detach().cpu().item()),
                "frac_over_r0": float(over.mean().detach().cpu().item()),
            }
        return loss, stats

    @staticmethod
    def merge_states(states: list[dict] | None) -> dict | None:
        """Merge a list of per-step stats dicts into a compact epoch-level state.

        Intended for logging/debugging (e.g., writing into eval_report.json).
        """
        if not states:
            return None

        def _is_number(x) -> bool:
            return isinstance(x, (int, float)) and not isinstance(x, bool)

        merged: dict = {
            "n": int(len(states)),
            # "first": states[0],
            # "last": states[-1],
        }

        # Aggregate numeric keys that appear in all states (mean/min/max).
        common_keys = set(states[0].keys())
        for s in states[1:]:
            common_keys &= set(s.keys())

        exclued_keys = {"c", "radius", "mode", "r0"}

        for k in sorted(common_keys):
            if k in exclued_keys:
                continue
            vals = [s.get(k) for s in states]
            if all(_is_number(v) for v in vals):
                vf = [float(v) for v in vals]
                merged[f"{k}_mean"] = float(sum(vf) / max(1, len(vf)))
                # merged[f"{k}_min"] = float(min(vf))
                # merged[f"{k}_max"] = float(max(vf))
                # merged[f"{k}_std"] = float(torch.tensor(vf).std(unbiased=False).detach().cpu().item())
                # merged[f"{k}_var"] = float(torch.tensor(vf).var(unbiased=False).detach().cpu().item())
                merged[f"{k}_median"] = float(torch.median(torch.tensor(vf)).detach().cpu().item())

        # Also include the set of seen modes (if present) for quick sanity checks.
        if "mode" in common_keys:
            merged["modes"] = sorted({str(s.get("mode")) for s in states})

        return merged

class RadialPenaltyOnBallLoss(nn.Module):
    """Soft constraint discouraging boundary-hugging for points already on the ball.

    This is the "pixel-level" analogue of `RadialPenaltyLoss`, but it assumes the
    input is already in Poincaré ball coordinates (e.g., per-pixel embeddings).
    """

    def __init__(
        self,
        *,
        r0: float = 0.95,
        mode: str = "hinge",
        eps: float = 1e-6,
        clip_r: float = 1.0 - 1e-5,
    ) -> None:
        super().__init__()
        if not (0.0 < float(r0) < 1.0):
            raise ValueError(f"r0 must be in (0,1), got {r0}")
        if mode not in ("hinge", "barrier"):
            raise ValueError(f"mode must be 'hinge' or 'barrier', got {mode}")
        if eps <= 0:
            raise ValueError(f"eps must be > 0, got {eps}")
        if not (0.0 < float(clip_r) < 1.0):
            raise ValueError(f"clip_r must be in (0,1), got {clip_r}")

        self.r0 = float(r0)
        self.mode = str(mode)
        self.eps = float(eps)
        self.clip_r = float(clip_r)

    def forward(
        self,
        points: torch.Tensor,
        *,
        c: float | torch.Tensor,
        return_stats: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        if points.dim() != 2:
            raise ValueError(f"Expected points of shape (N,d), got {tuple(points.shape)}")

        # Soft safety: keep strictly inside the ball to avoid NaNs when computing norms/logs near boundary.
        points = project_to_poincare_ball(points, c=c, clip_r=self.clip_r)

        c_t = _as_scalar_tensor(c, like=points)
        radius = 1.0 / torch.sqrt(c_t)
        p_norm = torch.linalg.norm(points, dim=-1)  # (N,)
        r_frac = (p_norm / radius).clamp_max(1.0 - self.eps)  # normalized to (0,1)

        if self.mode == "hinge":
            loss = F.relu(r_frac - self.r0).mean()
        else:
            loss = (-torch.log((1.0 - r_frac.pow(2)).clamp_min(self.eps))).mean()

        if not return_stats:
            return loss

        with torch.no_grad():
            over = (r_frac > self.r0).float()
            stats = {
                "mode": self.mode,
                "r0": float(self.r0),
                "c": float(_as_scalar_tensor(c, like=points).detach().cpu().item()),
                "radius": float(radius.detach().cpu().item()),
                "h_norm_mean": float(p_norm.mean().detach().cpu().item()),
                "h_norm_max": float(p_norm.max().detach().cpu().item()),
                "r_frac_mean": float(r_frac.mean().detach().cpu().item()),
                "r_frac_max": float(r_frac.max().detach().cpu().item()),
                "frac_over_r0": float(over.mean().detach().cpu().item()),
            }
        return loss, stats
