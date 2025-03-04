"""hrnet_w18_seg.py: HRNet-W18 backbone
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from hyperbolic_pose.models.hyperbolic_head import (
    HyperbolicProjectionHead,
    HyperbolicStats,
    poincare_distance,
    HyperbolicPrototypeClassifier,
    HyperbolicGyroplaneClassifier,
)


class HRNetW18SegBase(nn.Module):
    """
    Shared HRNet-W18 backbone + fusion + classifier.

    Subclasses can override `forward` if they need extra heads; they should
    typically call `extract_features` and then apply their own heads.
    """

    def __init__(
        self,
        num_classes: int,
        backbone_name: str = "hrnet_w18_small",
        pretrained: bool = True,
        head_channels: int = 256,
        dropout: float = 0.0,
        freeze_backbone: bool = True,
        backbone_train_keys: list[str] | None = None,
    ):
        super().__init__()
        self.freeze_backbone = freeze_backbone
        self.backbone_train_keys = list(backbone_train_keys) if backbone_train_keys else []

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3),
        )
        chs = self.backbone.feature_info.channels()
        in_ch = sum(chs)

        self.fuse = nn.Sequential(
            nn.Conv2d(in_ch, head_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(head_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )
        self.classifier = nn.Conv2d(head_channels, num_classes, 1)

        # Configure which backbone parameters are trainable.
        # Priority:
        #   - if backbone_train_keys is non-empty: only params whose name contains any key are trainable
        #   - elif freeze_backbone is True: freeze all backbone params
        #   - else: train all backbone params
        if self.backbone_train_keys:
            for p in self.backbone.parameters():
                p.requires_grad = False
            for name, p in self.backbone.named_parameters():
                if any(k in name for k in self.backbone_train_keys):
                    p.requires_grad = True
        elif self.freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        # When any backbone params are trainable, we must not wrap backbone forward
        # in torch.no_grad(); use a separate flag for that behavior.
        self._use_no_grad_for_backbone = bool(self.freeze_backbone and not self.backbone_train_keys)
        self._last_feature_map: torch.Tensor | None = None

    def _forward_backbone(self, x: torch.Tensor):
        if self._use_no_grad_for_backbone:
            self.backbone.eval()

        if self._use_no_grad_for_backbone:
            with torch.no_grad():
                feats = self.backbone(x)
        else:
            feats = self.backbone(x)
        return feats

    def _fuse_features(self, feats: list[torch.Tensor]) -> torch.Tensor:
        ref = feats[0]
        H, W = ref.shape[-2], ref.shape[-1]

        ups = []
        for f in feats:
            if f.shape[-2:] != (H, W):
                f = F.interpolate(f, size=(H, W), mode="bilinear", align_corners=False)
            ups.append(f)

        y = torch.cat(ups, dim=1)
        y = self.fuse(y)
        return y

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return fused HRNet feature map (B, head_channels, H, W)."""
        feats = self._forward_backbone(x)
        y = self._fuse_features(feats)
        self._last_feature_map = y
        return y

    def get_last_features(self):
        """Return last fused feature map (B, head_channels, H, W) computed in forward."""
        return self._last_feature_map

    def _head(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        logits = self.classifier(y)
        logits = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.extract_features(x)
        return self._head(y, x)


class HRNetW18SimpleSeg(HRNetW18SegBase):
    """
    HRNet-W18 backbone (pretrained) + simple fusion head:
      - take multi-scale features from HRNet
      - upsample to highest resolution
      - concat -> 3x3 conv -> 1x1 classifier
      - upsample to input size
    """

    def __init__(
        self,
        num_classes: int,
        backbone_name: str = "hrnet_w18_small",
        pretrained: bool = True,
        head_channels: int = 256,
        dropout: float = 0.0,
        freeze_backbone: bool = True,
        backbone_train_keys: list[str] | None = None,
    ):
        super().__init__(
            num_classes=num_classes,
            backbone_name=backbone_name,
            pretrained=pretrained,
            head_channels=head_channels,
            dropout=dropout,
            freeze_backbone=freeze_backbone,
            backbone_train_keys=backbone_train_keys,
        )


class HRNetW18HyperbolicSimpleSeg(HRNetW18SegBase):
    """HRNet-W18 backbone + Euclidean segmentation head + Hyperbolic projection head.

    This model produces a hyperbolic embedding per pixel from the fused feature map.
    Segmentation logits are computed as negative hyperbolic distance to a learned
    prototype point per class (single-prototype classifier in the Poincaré ball).

    The hyperbolic embedding is intended for Day 10–11 hierarchy/consistency
    losses and for Day 8–9 sanity checks (||h|| distribution, inside_ball, etc.).

    Forward returns logits only (to stay compatible with train.py). The latest
    hyperbolic stats can be fetched via `get_last_hyperbolic_stats()`.
    """

    def __init__(
        self,
        num_classes: int,
        backbone_name: str = "hrnet_w18_small",
        pretrained: bool = True,
        head_channels: int = 256,
        dropout: float = 0.0,
        freeze_backbone: bool = True,
        backbone_train_keys: list[str] | None = None,
        # hyperbolic head
        hyper_dim: int = 32,
        curvature: float = 1.0,
        eps: float = 1e-6,
        clip_r: float = 1.0 - 1e-5,
        scale_init: float = 0.1,
        trainable_scale: bool = False,
        trainable_curvature: bool = False,
        dh_sample_k: int = 1024,

        use_hyper_distance_classifier: bool = True,
        hyper_distance_temperature: float = 1.0,
        use_hyper_gyroplane_classifier: bool = False,
        hyper_gyroplane_temperature: float = 1.0,
        hyper_gyroplane_num_chunk: int | None = None,
        enable_debug_checks: bool = False,
    ):
        super().__init__(
            num_classes=num_classes,
            backbone_name=backbone_name,
            pretrained=pretrained,
            head_channels=head_channels,
            dropout=dropout,
            freeze_backbone=freeze_backbone,
            backbone_train_keys=backbone_train_keys,
        )

        # Hyperbolic projection head operates on fused Euclidean feature y
        self.hyp = HyperbolicProjectionHead(
            in_channels=head_channels,
            embed_dim=hyper_dim,
            curvature=curvature,
            eps=eps,
            clip_r=clip_r,
            bias=True,
            trainable_curvature=trainable_curvature,
            scale_init=scale_init,
            trainable_scale=trainable_scale,
        )

        self.enable_debug_checks = enable_debug_checks
        self._last_h_stats: HyperbolicStats | None = None
        self._last_h_debug: dict | None = None
        # latest hyperbolic embedding map (B, hyper_dim, H, W) for training-side losses
        self._last_h_map: torch.Tensor | None = None
        # latest fused Euclidean feature map (B, head_channels, H, W) if needed for debugging
        self._last_y_map: torch.Tensor | None = None

        self.dh_sample_k = int(dh_sample_k)

        self.use_hyper_gyroplane_classifier = bool(use_hyper_gyroplane_classifier)
        self.use_hyper_distance_classifier = bool(use_hyper_distance_classifier)

        if self.use_hyper_gyroplane_classifier and self.use_hyper_distance_classifier:
            raise ValueError(
                "Choose exactly one hyperbolic classifier: "
                "set use_hyper_gyroplane_classifier=True and use_hyper_distance_classifier=False, "
                "or keep use_hyper_distance_classifier=True for prototype-distance logits."
            )

        self.hyp_classifier = (
            HyperbolicPrototypeClassifier(
                num_classes=num_classes,
                embed_dim=hyper_dim,
                temperature=float(hyper_distance_temperature),
                eps=eps,
                clip_r=clip_r,
            )
            if self.use_hyper_distance_classifier
            else None
        )

        self.hyp_gyroplane_classifier = (
            HyperbolicGyroplaneClassifier(
                num_classes=num_classes,
                embed_dim=hyper_dim,
                temperature=float(hyper_gyroplane_temperature),
                num_chunk=hyper_gyroplane_num_chunk,
                eps=eps,
                clip_r=clip_r,
            )
            if self.use_hyper_gyroplane_classifier
            else None
        )

    def get_last_hyperbolic_stats(self):
        """Return latest HyperbolicStats and debug checks collected in forward."""
        return {
            "stats": None if self._last_h_stats is None else {
                "z_norm_mean": self._last_h_stats.z_norm_mean,
                "z_norm_max": self._last_h_stats.z_norm_max,
                "h_norm_mean": self._last_h_stats.h_norm_mean,
                "h_norm_max": self._last_h_stats.h_norm_max,
            },
            "debug": self._last_h_debug,
        }

    def get_last_hyperbolic_features(self):
        """Return last hyperbolic embedding map (B, D, H, W) computed in forward."""
        return self._last_h_map

    def _debug_check(self, h: torch.Tensor):
        """Collect cheap debug stats from already-computed hyperbolic map h."""
        self._last_h_debug = self.hyp.debug_checks(h)

        # Sample hyperbolic distances (for eval sanity): p50/p90/p99 of d_H.
        # IMPORTANT: keep it O(K) not O((HW)^2).
        try:
            with torch.no_grad():
                B, d, HH, WW = h.shape
                hs = h.permute(0, 2, 3, 1).contiguous().view(B, -1, d)  # (B, HW, d)
                HWn = hs.shape[1]
                K = min(self.dh_sample_k, HWn)
                if K >= 2:
                    idx1 = torch.randint(0, HWn, (B, K), device=h.device)
                    idx2 = torch.randint(0, HWn, (B, K), device=h.device)
                    a = hs.gather(1, idx1.unsqueeze(-1).expand(-1, -1, d))
                    b = hs.gather(1, idx2.unsqueeze(-1).expand(-1, -1, d))
                    c = self.hyp.curvature_item()
                    dist = poincare_distance(a, b, c=c)  # (B, K)
                    dist_flat = dist.reshape(-1)
                    q = torch.quantile(dist_flat, torch.tensor([0.5, 0.9, 0.99], device=dist_flat.device))
                    self._last_h_debug.update({
                        "dh_p50": float(q[0].cpu().item()),
                        "dh_p90": float(q[1].cpu().item()),
                        "dh_p99": float(q[2].cpu().item()),
                    })
        except Exception:
            # Never break training/eval due to debug stats.
            pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.extract_features(x)  # (B, head_channels, H, W)
        self._last_y_map = y

        # Always compute hyperbolic embedding map once per forward so train-side losses can access it.
        h, _, hstats = self.hyp(y, return_z=True, return_stats=True)
        self._last_h_map = h
        self._last_h_stats = hstats

        if self.enable_debug_checks:
            self._debug_check(h)

        if self.use_hyper_gyroplane_classifier and self.hyp_gyroplane_classifier is not None:
            c_t = self.hyp.curvature(like=h)
            logits = self.hyp_gyroplane_classifier(h, c=c_t)
            logits = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
            return logits

        if self.use_hyper_distance_classifier and self.hyp_classifier is not None:
            c_t = self.hyp.curvature(like=h)
            logits = self.hyp_classifier(h, c=c_t)
            logits = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
            return logits

        logits = self._head(y, x)  # Euclidean head logits
        return logits
