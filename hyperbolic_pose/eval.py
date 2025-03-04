"""Entry point for offline evaluation.

Usage examples
--------------

CIHP baseline (HRNet, 20k 子集配置) 在 val 上评估 best checkpoint::

    python -m hyperbolic_pose.eval \\
        --config configs/baseline_ci_hp.yaml \\
        --ckpt runs/baseline_ci_hp/best.pt \\
        --split val

Pascal-Person-Part baseline 在 val 上评估::

    python -m hyperbolic_pose.eval \\
        --config configs/baseline_ppp_hrnet.yaml \\
        --ckpt runs/baseline_ppp_hrnet/best.pt \\
        --split val

遮挡鲁棒性实验 (Day 17–19，p ∈ {0, 0.1, 0.2, 0.3})::

    python -m hyperbolic_pose.eval \\
        --config configs/baseline_ci_hp.yaml \\
        --ckpt runs/baseline_ci_hp/best.pt \\
        --split val \\
        --occ-p-list 0 0.1 0.2 0.3 \\
"""

import argparse
import os
from typing import Optional, List

import torch
import yaml
from datetime import datetime

from hyperbolic_pose.datasets.list_dataset import ListSegDataset
from hyperbolic_pose.datasets.transforms import Compose, ResizeToSquare, RandomOcclusion
from hyperbolic_pose.train import build_model, evaluate
from hyperbolic_pose.taxonomy.human_parts import (
    compute_tree_distance_matrix as compute_tree_distance_matrix_hp,
)
from hyperbolic_pose.taxonomy.pascal_person_part import (
    compute_tree_distance_matrix as compute_tree_distance_matrix_ppp,
)
from hyperbolic_pose.utils.io import ensure_dir, save_json
from hyperbolic_pose.utils.seed import set_seed


def load_config(path: str):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def build_loader(
    cfg,
    split: str,
    limit: Optional[int] = None,
    occlusion_p: Optional[float] = None,
    occlusion_cfg: Optional[dict] = None,
):
    assert split in {"train", "val"}
    num_classes = cfg["data"]["num_classes"]
    img_size = cfg["data"]["image_size"]

    # data transforms: optional occlusion + resize
    tfm_list = []
    occ_cfg = occlusion_cfg

    # CLI override for occlusion strength (used in robustness experiments).
    # When occlusion_p is provided, we force-enable occlusion if p>0,
    # while reusing any other config fields (num_holes, fill_value, ...).
    if occlusion_p is not None and occlusion_p > 0.0:
        if occ_cfg is None:
            raise ValueError("When occlusion_p is provided, occlusion_cfg must also be provided.")

        tfm_list.append(
            RandomOcclusion(
                p = float(occlusion_p),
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

    list_key = "val_list" if split == "val" else "train_list"
    list_path = cfg["data"][list_key]

    # 默认沿用 config 里的 limit，但可以通过 CLI override
    if limit is None:
        if split == "val":
            limit = cfg["data"].get("val_limit", None)
        else:
            limit = cfg["data"].get("train_limit", None)

    dataset = ListSegDataset(
        list_path,
        transform=tfm,
        num_classes=num_classes,
        limit=limit,
        prefix=cfg["data"].get("prefix", ""),
    )

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=cfg["train"]["batch_size"],
        shuffle=False,
        num_workers=cfg.get("num_workers", 4),
        pin_memory=True,
    )
    return loader


def build_dist_mat(cfg, device: torch.device):
    """Choose the correct taxonomy distance matrix for the dataset."""
    dataset_name = cfg["data"].get("dataset", "cihp")
    num_classes = cfg["data"]["num_classes"]

    if dataset_name == "cihp":
        dist = compute_tree_distance_matrix_hp(num_classes)
    else:  # pascal-person-part (ppp)
        dist = compute_tree_distance_matrix_ppp(num_classes)

    return torch.tensor(dist, device=device, dtype=torch.long)


def run_eval(
    ckpt_path: str,
    split: str = "val",
    limit: Optional[int] = None,
    data_prefix: Optional[str] = None,
    output_path: Optional[str] = None,
):
    if ckpt_path is None:
        raise ValueError("Please provide ckpt_path for evaluation.")
    
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ckpt.get("cfg", None)
    if cfg is None:
        raise ValueError("Checkpoint does not contain 'cfg' key.")

    if data_prefix is not None:
        cfg["data"]["prefix"] = data_prefix

    set_seed(cfg.get("seed", 42))

    device = torch.device(cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")

    num_classes = cfg["data"]["num_classes"]

    loader = build_loader(cfg, split=split, limit=limit)

    # build model + load checkpoint
    model = build_model(cfg, num_classes=num_classes).to(device)
    state_dict = ckpt.get("model", ckpt)
    model.load_state_dict(state_dict)

    dist_mat = build_dist_mat(cfg, device=device)

    metrics = evaluate(model, loader, num_classes=num_classes, dist_mat=dist_mat, device=device)

    print(
        f"[EVAL] split={split} "
        f"miou={metrics['miou']:.4f} "
        f"tde={metrics['tde']:.4f} "
        f"hcs={metrics['hcs']:.4f}"
    )

    if output_path is None:
        output_dir = os.path.dirname(ckpt_path) or "."
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(output_dir, f"eval_report_{timestamp}.json")

    if output_path is not None:
        ensure_dir(os.path.dirname(output_path) or ".")
        # 单次评估时也输出与 train.py 中 eval_report.json 结构兼容的格式，
        # 方便后续统一处理（epochs[0].metrics.*）。
        report = {
            "config": cfg,
            "checkpoint": ckpt_path,
            "split": split,
            "epochs": [
                {
                    "epoch": 0,
                    "metrics": {
                        "loss": None,
                        "miou": metrics["miou"],
                        "tde": metrics["tde"],
                        "hcs": metrics["hcs"],
                        "hyperbolic": metrics.get("hyperbolic"),
                        "hierarchy_loss": None,
                        "hierarchy_stats": None,
                        "consistency_loss": None,
                        "consistency_stats": None,
                    },
                }
            ],
            "best": {"epoch": 0, "miou": metrics["miou"]},
        }
        save_json(output_path, report)
        print(f"[EVAL] saved metrics (train.py-compatible) to {output_path}")


def run_occlusion_sweep(
    ckpt_path: str,
    split: str,
    p_list: List[float],
    occlusion_cfg: Optional[dict] = None,
    limit: Optional[int] = None,
    data_prefix: Optional[str] = None,
    output_path: Optional[str] = None,
):
    if ckpt_path is None:
        raise ValueError("Please provide ckpt_path for evaluation.")
    
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ckpt.get("cfg", None)
    if cfg is None:
        raise ValueError("Checkpoint does not contain 'cfg' key.")

    if data_prefix is not None:
        cfg["data"]["prefix"] = data_prefix

    if not p_list:
        raise ValueError("p_list must not be empty for occlusion sweep.")

    set_seed(cfg.get("seed", 42))

    device = torch.device(cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    num_classes = cfg["data"]["num_classes"]

    # build model + load checkpoint once
    model = build_model(cfg, num_classes=num_classes).to(device)
    state_dict = ckpt.get("model", ckpt)
    model.load_state_dict(state_dict)

    dist_mat = build_dist_mat(cfg, device=device)

    results = []
    best_miou = -1.0
    best_p = None

    for p_val in p_list:
        loader = build_loader(cfg, split=split, limit=limit, occlusion_p=p_val, occlusion_cfg=occlusion_cfg)
        metrics = evaluate(model, loader, num_classes=num_classes, dist_mat=dist_mat, device=device)

        print(
            f"[EVAL-OCC] split={split} p={p_val:.3f} "
            f"miou={metrics['miou']:.4f} "
            f"tde={metrics['tde']:.4f} "
            f"hcs={metrics['hcs']:.4f}"
        )

        results.append((float(p_val), metrics))
        if metrics["miou"] > best_miou:
            best_miou = metrics["miou"]
            best_p = float(p_val)

    if output_path is None:
        output_dir = os.path.dirname(ckpt_path) or "."
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(output_dir, f"occlusion_eval_report_{timestamp}.json")

    if output_path is not None:
        ensure_dir(os.path.dirname(output_path) or ".")

        epochs = []
        for p_val, metrics in results:
            epochs.append(
                {
                    # 这里使用遮挡比例 p 作为 "epoch" 轴，方便直接复用 vis_seg_results.py
                    "epoch": float(p_val),
                    "p": float(p_val),
                    "metrics": {
                        "loss": None,
                        "miou": metrics["miou"],
                        "tde": metrics["tde"],
                        "hcs": metrics["hcs"],
                        "hyperbolic": metrics.get("hyperbolic"),
                        "hierarchy_loss": None,
                        "hierarchy_stats": None,
                        "consistency_loss": None,
                        "consistency_stats": None,
                    },
                }
            )

        report = {
            "config": cfg,
            "checkpoint": ckpt_path,
            "split": split,
            "occlusion": {
                "p_list": [float(p) for p in p_list],
                # 若 YAML 里已经有 data.occlusion，可以在需要时手动查看原始字段
                "base_config": cfg["data"].get("occlusion", None),
            },
            "epochs": epochs,
            "best": {
                "epoch": float(best_p) if best_p is not None else -1,
                "miou": float(best_miou),
            },
        }

        save_json(output_path, report)
        print(f"[EVAL-OCC] saved occlusion sweep report to {output_path}")


if __name__ == "__main__":
    limit = 200
    split = "val"
    occ_p_list = [0.0, 0.1, 0.2, 0.3]
    ckpt = "runs/baseline_ci_hp_20250515_194353_2k_w12/best.pt"
    occ_cfg = {
        "num_holes": 10,
        "per_image_prob": 1.0,
        "fill_value": 0,
        "mask_only": True,
        "mask_bg_value": 0,
        "max_tries_per_hole": 20,
        "apply_to_mask": False,
        "ignore_index": 0,
    }

    if occ_p_list is not None:
        run_occlusion_sweep(
            ckpt_path=ckpt,
            split=split,
            p_list=occ_p_list,
            limit=limit,
            occlusion_cfg=occ_cfg,
            output_path=None,
        )
    else:
        run_eval(
            ckpt_path=ckpt,
            split=split,
            limit=limit,
            output_path=None,
        )
