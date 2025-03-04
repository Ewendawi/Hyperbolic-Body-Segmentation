"""
Training script for human part segmentation models.
"""

import os, json, time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
import yaml
from tqdm import tqdm

from hyperbolic_pose.datasets.list_dataset import ListSegDataset
from hyperbolic_pose.datasets.transforms import Compose, ResizeToSquare, RandomOcclusion
from hyperbolic_pose.models.hrnet_w18_seg import HRNetW18SimpleSeg, HRNetW18HyperbolicSimpleSeg
from hyperbolic_pose.metrics.segmentation import confusion_matrix, miou_from_cm
from hyperbolic_pose.metrics.hierarchy import tde, hcs_from_logits
from hyperbolic_pose.taxonomy.human_parts import (
    compute_tree_distance_matrix as compute_tree_distance_matrix_hp,
)
from hyperbolic_pose.taxonomy.human_parts import taxonomy_info as taxonomy_info_hp
from hyperbolic_pose.taxonomy.pascal_person_part import (
    compute_tree_distance_matrix as compute_tree_distance_matrix_ppp,
)
from hyperbolic_pose.taxonomy.pascal_person_part import taxonomy_info as taxonomy_info_ppp
# --- hierarchy / consistency loss imports ---
from hyperbolic_pose.losses.hierarchy_loss import HierarchyLoss
from hyperbolic_pose.losses.consistency_loss import ConsistencyLoss
from hyperbolic_pose.losses.radial_penalty_loss import RadialPenaltyLoss, RadialPenaltyOnBallLoss
from hyperbolic_pose.losses.part_sampling import sample_gt_pixels_per_part, sample_gt_prototypes_per_part
from hyperbolic_pose.utils.seed import set_seed
from hyperbolic_pose.utils.io import ensure_dir, save_json
from hyperbolic_pose.utils.debug import (
    print_trainable_backbone_params,
    BackboneGradDebugger,
)

def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def _autoscaled_penalty_term(
    *,
    penalty: torch.Tensor,
    ref_loss: torch.Tensor,
    ratio01: float,
    eps: float = 1e-12,
):
    """
    Scale a penalty so that its contribution equals `ratio01 * ref_loss` (using detached scaling).

    Returns: (term, multiplier)
      - term: penalty * multiplier
      - multiplier: ratio01 * ref_loss.detach() / (penalty.detach() + eps)
    """
    if ratio01 <= 0.0:
        return None, None
    if penalty is None or ref_loss is None:
        return None, None
    if not isinstance(penalty, torch.Tensor) or not isinstance(ref_loss, torch.Tensor):
        return None, None

    p = penalty.detach().float()
    r = ref_loss.detach().float()
    if not torch.isfinite(p) or not torch.isfinite(r):
        return None, None
    if float(p.abs().item()) < eps:
        return None, None

    multiplier = (ratio01 * r) / (p + eps)
    return penalty.float() * multiplier, multiplier


def get_model_state_dict(model: nn.Module):
    """
    Helper to strip DataParallel wrapper when saving.
    """
    if isinstance(model, nn.DataParallel):
        return model.module.state_dict()
    return model.state_dict()


def build_model(cfg, num_classes):
    name = cfg["model"]["name"]
    if name == "hrnet_w18" or name == "hrnet_w18_simple":
        return HRNetW18SimpleSeg(
            num_classes=num_classes,
            backbone_name=cfg["model"].get("backbone_name", "hrnet_w18_small"),
            pretrained=cfg["model"].get("pretrained", True),
            head_channels=cfg["model"].get("head_channels", 256),
            dropout=cfg["model"].get("dropout", 0.0),
            freeze_backbone=cfg["model"].get("freeze_backbone", True),
            backbone_train_keys=cfg["model"].get("backbone_train_keys", None),
        )
    if name == "hrnet_w18_hyperbolic":
        hcfg = cfg.get("hyperbolic", {})
        return HRNetW18HyperbolicSimpleSeg(
            num_classes=num_classes,
            backbone_name=cfg["model"].get("backbone_name", "hrnet_w18_small"),
            pretrained=cfg["model"].get("pretrained", True),
            head_channels=cfg["model"].get("head_channels", 256),
            dropout=cfg["model"].get("dropout", 0.0),
            freeze_backbone=cfg["model"].get("freeze_backbone", True),
            backbone_train_keys=cfg["model"].get("backbone_train_keys", None),

            hyper_dim=hcfg.get("dim", 32),
            curvature=hcfg.get("curvature", 1.0),
            eps=hcfg.get("eps", 1e-6),
            clip_r=hcfg.get("clip_r", 1.0 - 1e-5),
            scale_init=hcfg.get("scale_init", 0.1),
            trainable_scale=hcfg.get("trainable_scale", False),
            trainable_curvature=hcfg.get("trainable_curvature", False),
            dh_sample_k=hcfg.get("dh_sample_k", 1024),
            enable_debug_checks=hcfg.get("enable_debug", False),

            use_hyper_distance_classifier=bool(hcfg.get("use_distance_classifier", True)),
            hyper_distance_temperature=float(hcfg.get("distance_temperature", 1.0)),

            use_hyper_gyroplane_classifier=bool(hcfg.get("use_gyroplane_classifier", False)),
            hyper_gyroplane_temperature=float(hcfg.get("gyroplane_temperature", 1.0)),
            hyper_gyroplane_num_chunk=(
                None if hcfg.get("gyroplane_num_chunk", None) is None else int(hcfg.get("gyroplane_num_chunk"))
            ),
            )
    raise ValueError(f"Unknown model: {name}")

@torch.no_grad()
def evaluate(model, loader, num_classes, dist_mat, device):
    model.eval()
    cm = torch.zeros((num_classes, num_classes), dtype=torch.int64, device=device)
    tde_list = []
    hcs_list = []
    hyp_acc = {
        "h_norm_mean": 0.0,
        "h_norm_max": 0.0,
        "inside_ball": 0.0,
        "dh_p50": 0.0,
        "dh_p90": 0.0,
        "dh_p99": 0.0,
        "scale": 0.0,
        "curvature": 0.0,
    }
    hyp_n = 0
    hyp_param_n = 0

    for batch in tqdm(loader, desc="Eval", leave=False):
        img = batch["image"].to(device)
        mask = batch["mask"].to(device)
        use_amp = device.type == "cuda"
        with autocast(enabled=use_amp, device_type=device.type):
            logits = model(img)  # (N,C,H,W)
        logits = logits.float()

        if hasattr(model, "get_last_hyperbolic_stats"):
            info = model.get_last_hyperbolic_stats()
            dbg = (info or {}).get("debug") or {}
            if "h_norm_mean" in dbg and "h_norm_max" in dbg and "inside_ball" in dbg:
                hyp_acc["h_norm_mean"] += float(dbg["h_norm_mean"])
                hyp_acc["h_norm_max"] += float(dbg["h_norm_max"])
                hyp_acc["inside_ball"] += float(dbg["inside_ball"])
                if "dh_p50" in dbg and "dh_p90" in dbg and "dh_p99" in dbg:
                    hyp_acc["dh_p50"] += float(dbg["dh_p50"])
                    hyp_acc["dh_p90"] += float(dbg["dh_p90"])
                    hyp_acc["dh_p99"] += float(dbg["dh_p99"])
                if "scale" in dbg and "curvature" in dbg:
                    hyp_acc["scale"] += float(dbg["scale"])
                    hyp_acc["curvature"] += float(dbg["curvature"])
                    hyp_param_n += 1
                hyp_n += 1

        pred = logits.argmax(1)

        cm += confusion_matrix(pred, mask, num_classes).to(device)
        tde_list.append(tde(pred, mask, dist_mat))
        hcs_list.append(hcs_from_logits(logits, mask, dist_mat, topk=8, sample_k=8))

    miou = miou_from_cm(cm.cpu())
    hyp = None
    if hyp_n > 0:
        hyp = {
            "h_norm_mean": hyp_acc["h_norm_mean"] / hyp_n,
            "h_norm_max": hyp_acc["h_norm_max"] / hyp_n,
            "inside_ball": hyp_acc["inside_ball"] / hyp_n,
            "dh_p50": hyp_acc["dh_p50"] / hyp_n,
            "dh_p90": hyp_acc["dh_p90"] / hyp_n,
            "dh_p99": hyp_acc["dh_p99"] / hyp_n,
            "scale": (hyp_acc["scale"] / hyp_param_n) if hyp_param_n > 0 else None,
            "curvature": (hyp_acc["curvature"] / hyp_param_n) if hyp_param_n > 0 else None,
        }
    return {
        "miou": miou,
        "tde": float(sum(tde_list) / max(1, len(tde_list))),
        "hcs": float(sum(hcs_list) / max(1, len(hcs_list))),
        "cm": cm.cpu().tolist(),
        "hyperbolic": hyp,
    }


def _apply_hierarchy_loss(
    model,
    mask,
    num_classes,
    hier_samples_per_part,
    hier_ignore_index,
    hier_sampling,
    ce_loss,
    hier_weight,
    hier_loss_fn,
):
    return _apply_feature_loss(
        model=model,
        mask=mask,
        num_classes=num_classes,
        samples_per_part=hier_samples_per_part,
        ignore_index=hier_ignore_index,
        sampling=hier_sampling,
        base_loss=ce_loss,
        weight=hier_weight,
        loss_fn=hier_loss_fn,
        task_name="hierarchy",
    )


def _apply_feature_loss(
    model,
    mask,
    num_classes,
    samples_per_part,
    ignore_index,
    sampling,
    base_loss,
    weight,
    loss_fn,
    task_name: str,
):
    loss_val = None
    stats = None
    total_loss = base_loss

    feat_map = None
    # Try hyperbolic embedding map first (if model provides it).
    if hasattr(model, "get_last_hyperbolic_features"):
        feat_map = model.get_last_hyperbolic_features()
    # Fallback to generic feature map for non-hyperbolic models.
    elif hasattr(model, "get_last_features"):
        feat_map = model.get_last_features()

    # allow dict-like returns
    if isinstance(feat_map, dict):
        feat_map = (
            feat_map.get("h")
            or feat_map.get("h_map")
            or feat_map.get("features")
            or feat_map.get("y")
            or feat_map.get("feat_map")
        )

    # expected shape: (B, D, H, W)
    if feat_map is not None and isinstance(feat_map, torch.Tensor) and feat_map.dim() == 4:
        # sample GT pixels per part from hyperbolic feature map
        # ensure GT mask matches the spatial resolution of h_map
        gt_for_h = mask
        if gt_for_h.dim() == 4 and gt_for_h.shape[1] == 1:
            gt_for_h = gt_for_h[:, 0]
        if gt_for_h.dim() != 3:
            raise ValueError(f"Unsupported GT shape for {task_name} sampling: {tuple(gt_for_h.shape)}")
        if gt_for_h.shape[1] != feat_map.shape[2] or gt_for_h.shape[2] != feat_map.shape[3]:
            gt_for_h = F.interpolate(
                gt_for_h.unsqueeze(1).float(),
                size=feat_map.shape[-2:],
                mode="nearest",
            ).long().squeeze(1)

        if sampling == "pixel":
            sb = sample_gt_pixels_per_part(
                feats_bchw=feat_map,
                gt_bhw=gt_for_h,
                num_classes=num_classes,
                samples_per_part=samples_per_part,
                ignore_index=ignore_index,
            )
            loss_val, stats = loss_fn(
                sb.feats,
                sb.labels,
                valid=sb.valid,
                return_stats=True,
            )
            total_loss = base_loss + weight * loss_val
        elif sampling == "prototype":
            protos, valid, _counts = sample_gt_prototypes_per_part(
                feats_bchw=feat_map,
                gt_bhw=gt_for_h,
                num_classes=num_classes,
                samples_per_part=samples_per_part,
                ignore_index=ignore_index,
            )
            B, L, _D = protos.shape
            device = protos.device
            labels = torch.arange(L, device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)
            loss_val, stats = loss_fn(
                protos,
                labels,
                valid=valid,
                return_stats=True,
            )
            total_loss = base_loss + weight * loss_val
        else:
            raise ValueError(
                f"Unknown {task_name} sampling mode: {sampling} (expected 'pixel' or 'prototype')"
            )

    return total_loss, loss_val, stats


def _apply_consistency_loss(
    model,
    mask,
    num_classes,
    samples_per_part,
    ignore_index,
    sampling,
    ce_loss,
    weight,
    loss_fn,
):
    return _apply_feature_loss(
        model=model,
        mask=mask,
        num_classes=num_classes,
        samples_per_part=samples_per_part,
        ignore_index=ignore_index,
        sampling=sampling,
        base_loss=ce_loss,
        weight=weight,
        loss_fn=loss_fn,
        task_name="consistency",
    )



def train(cfg: dict):
    set_seed(cfg["seed"])
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
    # if device.type == "cpu" and torch.mps.is_available():
    #     device = torch.device("mps")

    num_classes = cfg["data"]["num_classes"]
    img_size = cfg["data"]["image_size"]

    # data transforms: optional occlusion + resize
    tfm_list = []
    occ_cfg = cfg["data"].get("occlusion", {})
    if occ_cfg.get("enable", False):
        tfm_list.append(
            RandomOcclusion(
                p=float(occ_cfg.get("p", 0.0)),
                num_holes=int(occ_cfg.get("num_holes", 1)),
                per_image_prob=float(occ_cfg.get("per_image_prob", 1.0)),
                fill_value=occ_cfg.get("fill_value", 0),
                mask_only=bool(occ_cfg.get("mask_only", False)),
                mask_bg_value=int(occ_cfg.get("mask_bg_value", 0)),
                max_tries_per_hole=int(occ_cfg.get("max_tries_per_hole", 20)),
                apply_to_mask=bool(occ_cfg.get("apply_to_mask", False)),
                ignore_index=int(occ_cfg.get("ignore_index", 0)),
            )
        )
    tfm_list.append(ResizeToSquare(img_size))
    tfm = Compose(tfm_list)

    train_ds = ListSegDataset(cfg["data"]["train_list"], transform=tfm, num_classes=num_classes, limit=cfg["data"].get("train_limit", None), prefix=cfg["data"].get("prefix", ""))
    val_ds = ListSegDataset(cfg["data"]["val_list"], transform=tfm, num_classes=num_classes, limit=cfg["data"].get("val_limit", None), prefix=cfg["data"].get("prefix", ""))

    train_loader = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"], shuffle=True,
                              num_workers=cfg["num_workers"], pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["train"]["batch_size"], shuffle=False,
                            num_workers=cfg["num_workers"], pin_memory=True)

    model = build_model(cfg, num_classes).to(device)

    # Use all available GPUs via DataParallel (if more than one GPU).
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs with DataParallel.")
        model = nn.DataParallel(model)

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {n_train/1e6:.2f}M / {n_all/1e6:.2f}M")

    # Set up optimizer with separate LR for backbone vs. non-backbone params (if backbone exists).
    train_cfg = cfg.get("train", {})
    base_lr = float(train_cfg.get("lr", 1e-3))
    backbone_lr = float(train_cfg.get("backbone_lr", base_lr))

    backbone = getattr(model, "backbone", None)

    if backbone is None:
        # No explicit backbone attribute: fall back to a single param group.
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable_params, lr=base_lr, weight_decay=train_cfg.get("weight_decay", 1.0e-4))
    else:
        backbone_params = {p for p in backbone.parameters() if p.requires_grad}
        backbone_group = []
        other_group = []
        for p in model.parameters():
            if not p.requires_grad:
                continue
            if p in backbone_params:
                backbone_group.append(p)
            else:
                other_group.append(p)

        param_groups = []
        if other_group:
            param_groups.append({"params": other_group, "lr": base_lr})
        if backbone_group:
            param_groups.append({"params": backbone_group, "lr": backbone_lr})

        opt = torch.optim.AdamW(param_groups, weight_decay=train_cfg.get("weight_decay", 1.0e-4))

    criterion = nn.CrossEntropyLoss()

    debug_cfg = cfg.get("debug", {})

    use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"
    scaler = GradScaler(enabled=use_amp)
    print(f"Using AMP (mixed precision): {use_amp}")

    # Optional backbone training debug helpers.
    debug_backbone_grad = bool(debug_cfg.get("backbone_grad", False))
    debug_backbone_grad_steps = int(debug_cfg.get("backbone_grad_steps", 3))
    backbone_grad_debugger = BackboneGradDebugger(
        enabled=debug_backbone_grad,
        max_steps=debug_backbone_grad_steps,
    )
    if debug_backbone_grad:
        print_trainable_backbone_params(model)

    if cfg["data"].get("dataset", "cihp") == "cihp":
        taxonomy = taxonomy_info_hp(num_classes)
        dist_mat = torch.tensor(taxonomy["tree_dist"], device=device, dtype=torch.long)
    else:  # pascal-person-part
        taxonomy = taxonomy_info_ppp(num_classes)
        dist_mat = torch.tensor(taxonomy["tree_dist"], device=device, dtype=torch.long)

    # --------------------------------
    # radius penalty weight for hyperbolic distance classifier prototypes
    # -------------------------------
    hyp_cfg = cfg.get("hyperbolic", {})
    distance_proto_radial_penalty_weight_raw = float(hyp_cfg.get("distance_proto_radial_penalty_weight", 0.0))
    distance_proto_radial_penalty_weight = _clamp01(distance_proto_radial_penalty_weight_raw)
    if distance_proto_radial_penalty_weight_raw != distance_proto_radial_penalty_weight:
        print(
            f"[warn] hyperbolic.distance_proto_radial_penalty_weight={distance_proto_radial_penalty_weight_raw:g} "
            f"clamped to {distance_proto_radial_penalty_weight:g} (expected ratio in [0,1] vs ce_loss)"
        )
    distance_proto_radial_penalty_r0 = float(hyp_cfg.get("distance_proto_radial_penalty_r0", 0.95))
    distance_proto_radial_penalty_mode = str(hyp_cfg.get("distance_proto_radial_penalty_mode", "hinge"))
    proto_radial_loss_fn = (
        RadialPenaltyLoss(
            r0=distance_proto_radial_penalty_r0,
            mode=distance_proto_radial_penalty_mode,
            eps=float(hyp_cfg.get("eps", 1e-6)),
            clip_r=float(hyp_cfg.get("clip_r", 1.0 - 1e-5)),
        ).to(device)
        if distance_proto_radial_penalty_weight > 0.0
        else None
    )

    # --------------------------------
    # radius penalty for per-pixel hyperbolic embeddings (soft constraint against boundary hugging)
    # -------------------------------
    pixel_radial_penalty_weight_raw = float(hyp_cfg.get("pixel_radial_penalty_weight", 0.0))
    pixel_radial_penalty_weight = _clamp01(pixel_radial_penalty_weight_raw)
    if pixel_radial_penalty_weight_raw != pixel_radial_penalty_weight:
        print(
            f"[warn] hyperbolic.pixel_radial_penalty_weight={pixel_radial_penalty_weight_raw:g} "
            f"clamped to {pixel_radial_penalty_weight:g} (expected ratio in [0,1] vs ce_loss)"
        )
    pixel_radial_penalty_r0 = float(hyp_cfg.get("pixel_radial_penalty_r0", 0.95))
    pixel_radial_penalty_mode = str(hyp_cfg.get("pixel_radial_penalty_mode", "hinge"))
    pixel_radial_penalty_sample_k = int(hyp_cfg.get("pixel_radial_penalty_sample_k", 8192))

    pixel_radial_loss_fn = (
        RadialPenaltyOnBallLoss(
            r0=pixel_radial_penalty_r0,
            mode=pixel_radial_penalty_mode,
            eps=float(hyp_cfg.get("eps", 1e-6)),
            clip_r=float(hyp_cfg.get("clip_r", 1.0 - 1e-5)),
        ).to(device)
        if pixel_radial_penalty_weight > 0.0
        else None
    )

    # -------------------------------
    # hierarchy loss (hyperbolic)
    # -------------------------------
    hcfg = cfg.get("hierarchy_loss", {})
    hier_enabled = bool(hcfg.get("enable", False))
    hier_weight = float(hcfg.get("weight", 0.1))
    hier_ignore_index = hcfg.get("ignore_index", 0)

    hier_loss_fn = None
    if hier_enabled:
        hier_loss_fn = HierarchyLoss(
            tree_dist=dist_mat,
            mode=hcfg.get("mode", "regression"),
            geometry=hcfg.get("geometry", "poincare"),
            curvature=float(cfg.get("hyperbolic", {}).get("curvature", 1.0)),
            eps=float(cfg.get("hyperbolic", {}).get("eps", 1e-6)),
            pairs_per_batch=int(hcfg.get("pairs_per_batch", 1024)),
            triplets_per_batch=int(hcfg.get("triplets_per_batch", 1024)),
            huber_beta=float(hcfg.get("huber_beta", 1.0)),
            alpha_init=hcfg.get("alpha_init", None),
            alpha_ema=float(hcfg.get("alpha_ema", 0.9)),
            alpha_warmup_steps=int(hcfg.get("alpha_warmup_steps", 50)),
            same_class_target=float(hcfg.get("same_class_target", 0.1)),
            margin=float(hcfg.get("margin", 0.2)),
            nan_to_num=bool(hcfg.get("nan_to_num", True)),
        ).to(device)

    # sampling params (pixel-level sampling by default)
    hier_samples_per_part = int(hcfg.get("samples_per_part", 16))
    hier_sampling = hcfg.get("sampling", "prototype")

    # -------------------------------
    # consistency loss (hyperbolic)
    # -------------------------------
    ccfg = cfg.get("consistency_loss", {})
    cons_enabled = bool(ccfg.get("enable", False))
    cons_weight = float(ccfg.get("weight", 0.1))
    cons_ignore_index = ccfg.get("ignore_index", 0)
    cons_samples_per_part = int(ccfg.get("samples_per_part", hier_samples_per_part))
    cons_sampling = ccfg.get("sampling", "pixel")

    cons_loss_fn = None
    if cons_enabled:
        cons_loss_fn = ConsistencyLoss(
            num_classes=num_classes,
            taxonomy=taxonomy,
            tree_dist=dist_mat,
            mode=ccfg.get("mode", "tangent_mean"),
            curvature=float(cfg.get("hyperbolic", {}).get("curvature", 1.0)),
            eps=float(cfg.get("hyperbolic", {}).get("eps", 1e-6)),
            ignore_index=cons_ignore_index,
            min_children=int(ccfg.get("min_children", 2)),
            edge_hops=int(ccfg.get("edge_hops", 2)),
            edge_pairs_per_image=int(ccfg.get("edge_pairs_per_image", 128)),
            edge_loss=str(ccfg.get("edge_loss", "hinge")),
            edge_tau=float(ccfg.get("edge_tau", 1.0)),
            nan_to_num=bool(ccfg.get("nan_to_num", True)),
        ).to(device)

    save_dir = cfg["train"]["save_dir"]
    # add time stamp
    save_dir = f"{save_dir}_{time.strftime('%Y%m%d_%H%M%S')}"
    ensure_dir(save_dir)

    report = {
        "config": cfg,
        "epochs": [],
        "best": {"epoch": -1, "miou": -1.0},
    }

    for epoch in range(1, cfg["train"]["epochs"] + 1):
        model.train()
        t0 = time.time()

        epoch_loss = 0.0
        epoch_ce_loss = 0.0
        epoch_hier_loss = 0.0
        epoch_cons_loss = 0.0
        epoch_proto_penalty = 0.0
        epoch_proto_penalty_mult = 0.0
        epoch_pixel_penalty = 0.0
        epoch_pixel_penalty_mult = 0.0
        epoch_batches = 0
        proto_radial_penalty_states = []
        pixel_radial_penalty_states = []
        proto_classifier_states = []
        gyroplane_classifier_states = []

        # simple per-epoch timing accumulators (seconds)
        t_data_to_device = 0.0
        t_forward = 0.0
        t_loss = 0.0
        t_ce_loss = 0.0
        t_hier_loss = 0.0
        t_cons_loss = 0.0
        t_backward = 0.0
        t_step = 0.0

        for it, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}", leave=False), start=1):
            t_iter_start = time.time()

            t_s = time.time()
            img = batch["image"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            t_data_to_device += time.time() - t_s

            hier_loss_val = None
            hier_stats = None
            cons_loss_val = None
            cons_stats = None
            proto_penalty = None
            pixel_penalty = None
            proto_penalty_mult = None
            pixel_penalty_mult = None
            opt.zero_grad(set_to_none=True)
            t_s = time.time()
            with autocast(enabled=use_amp, device_type=device.type):
                logits = model(img)
            t_forward += time.time() - t_s

            t_s = time.time()
            with autocast(enabled=use_amp, device_type=device.type):
                t_ce_s = time.time()
                ce_loss = criterion(logits, mask)
                t_ce_loss += time.time() - t_ce_s

                # hierarchy loss (only if enabled + model exposes hyperbolic feature map)
                total_loss = ce_loss
                if hier_loss_fn is not None:
                    t_hier_s = time.time()
                    total_loss, hier_loss_val, hier_stats = _apply_hierarchy_loss(
                        model=model,
                        mask=mask,
                        num_classes=num_classes,
                        hier_samples_per_part=hier_samples_per_part,
                        hier_ignore_index=hier_ignore_index,
                        hier_sampling=hier_sampling,
                        ce_loss=ce_loss,
                        hier_weight=hier_weight,
                        hier_loss_fn=hier_loss_fn,
                    )
                    t_hier_loss += time.time() - t_hier_s

                # consistency loss (uses same hyperbolic features)
                if cons_loss_fn is not None:
                    t_cons_s = time.time()
                    total_loss, cons_loss_val, cons_stats = _apply_consistency_loss(
                        model=model,
                        mask=mask,
                        num_classes=num_classes,
                        samples_per_part=cons_samples_per_part,
                        ignore_index=cons_ignore_index,
                        sampling=cons_sampling,
                        ce_loss=total_loss,
                        weight=cons_weight,
                        loss_fn=cons_loss_fn,
                    )
                    t_cons_loss += time.time() - t_cons_s

                # optional prototype radial penalty (soft constraint against boundary hugging)
                if proto_radial_loss_fn is not None:
                    m_for_pen = model.module if isinstance(model, nn.DataParallel) else model
                    hyp_classifier = getattr(m_for_pen, "hyp_classifier", None)
                    hyp_gyroplane_classifier = getattr(m_for_pen, "hyp_gyroplane_classifier", None)
                    prototype_tangent = getattr(hyp_classifier, "prototype_tangent", None)
                    gyroplane_p_tangent = getattr(hyp_gyroplane_classifier, "p_tangent", None)
                    penalty_tangent = None
                    penalty_kind = None
                    if isinstance(prototype_tangent, torch.Tensor):
                        penalty_tangent = prototype_tangent
                        penalty_kind = "prototype"
                    elif isinstance(gyroplane_p_tangent, torch.Tensor):
                        penalty_tangent = gyroplane_p_tangent
                        penalty_kind = "gyroplane_p"
                    hyp_head = getattr(m_for_pen, "hyp", None)
                    if isinstance(penalty_tangent, torch.Tensor) and hyp_head is not None:
                        # Compute this penalty in fp32 (disable AMP autocast) for numerical stability:
                        # it uses norm/div/log near the ball boundary and can produce inf/NaN in fp16/bf16.
                        with autocast(enabled=False, device_type=device.type):
                            c_t = hyp_head.curvature(like=penalty_tangent)
                            want_stats = True
                            out = proto_radial_loss_fn(
                                penalty_tangent.float(),
                                c=c_t.float(),
                                return_stats=want_stats,
                            )
                            if want_stats:
                                proto_penalty, proto_penalty_stats = out
                                proto_radial_penalty_states.append({
                                    "kind": penalty_kind,
                                    **proto_penalty_stats,
                                })
                            else:
                                proto_penalty = out

                            # `distance_proto_radial_penalty_weight` is a ratio in [0,1] vs `ce_loss`;
                            # auto-scale multiplier so the contribution matches the ratio.
                            proto_term, proto_penalty_mult = _autoscaled_penalty_term(
                                penalty=proto_penalty,
                                ref_loss=ce_loss,
                                ratio01=distance_proto_radial_penalty_weight,
                            )
                            if proto_term is not None:
                                total_loss = total_loss + proto_term

                # always collect prototype stats from classifier (if available) for logging
                try:
                    m_for_stats = model.module if isinstance(model, nn.DataParallel) else model
                    hyp_classifier = getattr(m_for_stats, "hyp_classifier", None)
                    hyp_gyroplane_classifier = getattr(m_for_stats, "hyp_gyroplane_classifier", None)
                    for clf, state_list in ((hyp_classifier, proto_classifier_states), (hyp_gyroplane_classifier, gyroplane_classifier_states)):
                        if clf is not None and hasattr(clf, "get_last_proto_stats"):
                            s = clf.get_last_proto_stats()
                            if isinstance(s, dict) and s:
                                state_list.append(s)
                                break
                except Exception:
                    pass

                # optional per-pixel radial penalty on hyperbolic embedding map (discourage boundary hugging)
                if pixel_radial_loss_fn is not None:
                    m_for_pen = model.module if isinstance(model, nn.DataParallel) else model
                    hyp_head = getattr(m_for_pen, "hyp", None)

                    h_map = None
                    if hasattr(m_for_pen, "get_last_hyperbolic_features"):
                        h_map = m_for_pen.get_last_hyperbolic_features()

                    if isinstance(h_map, dict):
                        h_map = h_map.get("h") or h_map.get("h_map") or h_map.get("features")

                    if isinstance(h_map, torch.Tensor) and h_map.dim() == 4 and hyp_head is not None:
                        # Compute this penalty in fp32 (disable AMP autocast) for numerical stability.
                        with autocast(enabled=False, device_type=device.type):
                            B, D, HH, WW = h_map.shape
                            pts = h_map.permute(0, 2, 3, 1).contiguous().view(-1, D)  # (B*HW, D)
                            n = int(pts.shape[0])
                            k = int(pixel_radial_penalty_sample_k)
                            if k > 0 and n > k:
                                idx = torch.randint(0, n, (k,), device=pts.device)
                                pts = pts.index_select(0, idx)

                            c_t = hyp_head.curvature(like=pts)
                            pixel_penalty, pixel_penalty_stats = pixel_radial_loss_fn(
                                pts.float(),
                                c=c_t.float(),
                                return_stats=True,
                            )
                            pixel_radial_penalty_states.append({**pixel_penalty_stats})

                        # `pixel_radial_penalty_weight` is a ratio in [0,1] vs `ce_loss`;
                        # auto-scale multiplier so the contribution matches the ratio.
                        pixel_term, pixel_penalty_mult = _autoscaled_penalty_term(
                            penalty=pixel_penalty,
                            ref_loss=ce_loss,
                            ratio01=pixel_radial_penalty_weight,
                        )
                        if pixel_term is not None:
                            total_loss = total_loss + pixel_term

                loss = total_loss
            t_loss += time.time() - t_s

            t_s = time.time()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            t_backward += time.time() - t_s

            t_step += time.time() - t_iter_start

            # Lightweight debug: log backbone gradients / parameter deltas
            # on the first few steps of the first epoch.
            backbone_grad_debugger.log_step(model, epoch=epoch, step=it)

            epoch_loss += loss.item()
            epoch_ce_loss += ce_loss.item()
            if hier_loss_val is not None:
                epoch_hier_loss += hier_loss_val.item()
            if cons_loss_val is not None:
                epoch_cons_loss += cons_loss_val.item()
            if proto_penalty is not None and proto_penalty_mult is not None:
                epoch_proto_penalty += (proto_penalty * proto_penalty_mult).detach().item()
                epoch_proto_penalty_mult += proto_penalty_mult.detach().item()
            if pixel_penalty is not None and pixel_penalty_mult is not None:
                epoch_pixel_penalty += (pixel_penalty * pixel_penalty_mult).detach().item()
                epoch_pixel_penalty_mult += pixel_penalty_mult.detach().item()
            epoch_batches += 1

        msg = f"[ep {epoch:03d}] loss={epoch_loss/epoch_batches:.4f} ce={epoch_ce_loss/epoch_batches:.4f}"
        if hier_loss_val is not None:
            msg += f" hier={epoch_hier_loss/epoch_batches:.4f} hw={hier_weight:g}"
        if cons_loss_val is not None:
            msg += f" cons={epoch_cons_loss/epoch_batches:.4f} cw={cons_weight:g}"
        if proto_penalty is not None:
            msg += f" ppen={epoch_proto_penalty/epoch_batches:.4f} pr={distance_proto_radial_penalty_weight:g} pm={epoch_proto_penalty_mult/epoch_batches:.4f}"
        if pixel_penalty is not None:
            msg += f" xpen={epoch_pixel_penalty/epoch_batches:.4f} xr={pixel_radial_penalty_weight:g} xm={epoch_pixel_penalty_mult/epoch_batches:.4f}"
        print(msg)
        if proto_radial_penalty_states:
            penalty_state = RadialPenaltyLoss.merge_states(proto_radial_penalty_states)
            print(f"    proto_radial_penalty_state: {json.dumps(penalty_state, indent=4)}")
        if pixel_radial_penalty_states:
            pixel_penalty_state = RadialPenaltyLoss.merge_states(pixel_radial_penalty_states)
            print(f"    pixel_radial_penalty_state: {json.dumps(pixel_penalty_state, indent=4)}")
        if proto_classifier_states:
            proto_classifier_state = RadialPenaltyLoss.merge_states(proto_classifier_states)
            print(f"    proto_classifier_state: {json.dumps(proto_classifier_state, indent=4)}")
        if gyroplane_classifier_states:
            gyroplane_classifier_state = RadialPenaltyLoss.merge_states(gyroplane_classifier_states)
            print(f"    gyroplane_classifier_state: {json.dumps(gyroplane_classifier_state, indent=4)}")

        # epoch-level timing summary
        if epoch_batches > 0 and cfg["debug"].get("print_timing", False):
            print(
                f"[ep {epoch:03d}] timing_per_iter "
                f"data={t_data_to_device/epoch_batches*1000:.1f}ms "
                f"fwd={t_forward/epoch_batches*1000:.1f}ms "
                f"loss={t_loss/epoch_batches*1000:.1f}ms "
                f"ce={t_ce_loss/epoch_batches*1000:.1f}ms "
                f"hier={t_hier_loss/epoch_batches*1000:.1f}ms "
                f"cons={t_cons_loss/epoch_batches*1000:.1f}ms "
                f"bwd+opt={t_backward/epoch_batches*1000:.1f}ms "
                f"iter_total={t_step/epoch_batches*1000:.1f}ms"
            )

        # eval
        if epoch % cfg["train"]["eval_every"] == 0:
            metrics = evaluate(model, val_loader, num_classes, dist_mat, device)
            avg_train_loss = epoch_loss / max(1, epoch_batches)
            dt = time.time() - t0
            hyp_msg = ""
            if metrics.get("hyperbolic") is not None:
                hyp = metrics["hyperbolic"]
                hyp_msg = (
                    f" hyp_hnorm_mean={hyp['h_norm_mean']:.3f} hyp_hnorm_max={hyp['h_norm_max']:.3f} inside_ball={hyp['inside_ball']:.3f}"
                    f" dh_p50={hyp.get('dh_p50', float('nan')):.2f} dh_p90={hyp.get('dh_p90', float('nan')):.2f} dh_p99={hyp.get('dh_p99', float('nan')):.2f}"
                )
            print(f"[ep {epoch:03d}] loss={avg_train_loss:.4f} miou={metrics['miou']:.4f} tde={metrics['tde']:.4f} hcs={metrics['hcs']:.4f}{hyp_msg} time={dt:.1f}s")

            report["epochs"].append({
                "epoch": epoch,
                "metrics": {
                    "loss": avg_train_loss,
                    "miou": metrics["miou"],
                    "tde": metrics["tde"],
                    "hcs": metrics["hcs"],
                        "hyperbolic": metrics.get("hyperbolic"),
                        "ce_loss": epoch_ce_loss / max(1, epoch_batches),
                    "proto_radial_penalty": epoch_proto_penalty / max(1, epoch_batches),
                    "proto_radial_penalty_state": RadialPenaltyLoss.merge_states(proto_radial_penalty_states),
                    "pixel_radial_penalty": epoch_pixel_penalty / max(1, epoch_batches),
                    "pixel_radial_penalty_state": RadialPenaltyLoss.merge_states(pixel_radial_penalty_states),
                    "proto_classifier_state": RadialPenaltyLoss.merge_states(proto_classifier_states),
                    "gyroplane_classifier_state": RadialPenaltyLoss.merge_states(gyroplane_classifier_states),
                    "hierarchy_loss": (float(hier_loss_val.item()) if hier_loss_val is not None else None),
                    "hierarchy_stats": (
                        {
                            "alpha": hier_stats.alpha,
                            "nan_count": hier_stats.nan_count,
                            "d_stats": hier_stats.d_stats,
                            "norm_stats": hier_stats.norm_stats,
                            "num_pairs": hier_stats.num_pairs,
                            "num_triplets": hier_stats.num_triplets,
                        }
                        if hier_stats is not None
                        else None
                    ),
                    "consistency_loss": (float(cons_loss_val.item()) if cons_loss_val is not None else None),
                    "consistency_stats": (
                        {
                            "groups_total": cons_stats.groups_total,
                            "groups_used": cons_stats.groups_used,
                            "edges_total": cons_stats.edges_total,
                            "edges_used": cons_stats.edges_used,
                            "proto_coverage": cons_stats.proto_coverage,
                            "nan_count": cons_stats.nan_count,
                        }
                        if cons_stats is not None
                        else None
                    ),
                },
            })
            save_json(os.path.join(save_dir, "eval_report.json"), report)

            # best ckpt by miou
            if metrics["miou"] > report["best"]["miou"]:
                report["best"] = {"epoch": epoch, "miou": metrics["miou"]}
                save_json(os.path.join(save_dir, "eval_report.json"), report)
                torch.save({"model": get_model_state_dict(model), "epoch": epoch, "cfg": cfg},
                           os.path.join(save_dir, "best.pt"))

        # periodic ckpt
        torch.save({"model": get_model_state_dict(model), "epoch": epoch, "cfg": cfg},
                   os.path.join(save_dir, "last.pt"))

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/baseline_ci_hp.yaml")
    args = p.parse_args()

    config_path = args.config
    # config_path = "configs/baseline_ppp_hrnet.yaml"

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    # cfg["data"]["train_limit"] = 32
    # cfg["data"]["val_limit"] = 16
    # cfg["train"]["batch_size"] = 16

    train(cfg)
