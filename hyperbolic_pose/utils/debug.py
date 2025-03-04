import torch
import torch.nn as nn


def _get_backbone_module(model: nn.Module):
    """Return the underlying backbone module, handling DataParallel if present."""
    if isinstance(model, nn.DataParallel):
        model = model.module
    return getattr(model, "backbone", None)


def print_trainable_backbone_params(model: nn.Module):
    """Print names and shapes of trainable backbone parameters (for quick sanity checks)."""
    backbone = _get_backbone_module(model)
    if backbone is None:
        return

    print("[debug/backbone_grad] Trainable backbone parameters:")
    for name, p in backbone.named_parameters():
        if p.requires_grad:
            print(f"  - {name}: shape={tuple(p.shape)}")


class BackboneGradDebugger:
    """
    Lightweight helper to inspect backbone gradients / parameter updates
    for the first few training steps.
    """

    def __init__(self, enabled: bool, max_steps: int = 3) -> None:
        self.enabled = bool(enabled)
        self.max_steps = int(max_steps)
        self._tracked_name: str | None = None
        self._tracked_before: torch.Tensor | None = None

    def log_step(self, model: nn.Module, *, epoch: int, step: int):
        """
        Log gradient mean and parameter delta for a single backbone parameter.

        Should be called after optimizer.step() so that parameter updates are visible.
        """
        if not self.enabled or epoch != 1 or step > self.max_steps:
            return

        backbone = _get_backbone_module(model)
        if backbone is None:
            return

        for name, p in backbone.named_parameters():
            if p.requires_grad and p.grad is None:
                print(f"[debug/backbone_grad] WARNING: param={name} has requires_grad=True but grad is None")

            if not p.requires_grad or p.grad is None:
                continue

            grad_mean = p.grad.detach().abs().mean().item()
            print(f"[debug/backbone_grad] ep={epoch} it={step} param={name} grad_mean={grad_mean:.3e}")

            if self._tracked_name is None:
                self._tracked_name = name
                self._tracked_before = p.detach().clone()
                print(f"[debug/backbone_grad] tracking param={name} for delta checks")
            elif name == self._tracked_name and self._tracked_before is not None:
                delta_max = (p.detach() - self._tracked_before).abs().max().item()
                print(f"[debug/backbone_grad] ep={epoch} it={step} param={name} delta_max={delta_max:.3e}")
                self._tracked_before = p.detach().clone()

            break

