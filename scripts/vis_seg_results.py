import os
import argparse
import json
from typing import List, Dict, Any, Optional

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from hyperbolic_pose.datasets.list_dataset import ListSegDataset
from hyperbolic_pose.datasets.transforms import Compose, ResizeToSquare, RandomOcclusion
from hyperbolic_pose.train import build_model
from hyperbolic_pose.eval import run_eval as _run_eval, run_occlusion_sweep as _run_occlusion_sweep


# Utility functions for visualization

def make_color_map(num_classes: int) -> np.ndarray:
    """
    Simple deterministic color map for visualizing segmentation masks.
    Returns (num_classes, 3) uint8 array.
    """
    np.random.seed(42)
    colors = np.zeros((num_classes, 3), dtype=np.uint8)
    # background -> black by default
    for i in range(1, num_classes):
        colors[i] = np.random.randint(0, 255, size=3, dtype=np.uint8)
    return colors


def colorize_mask(mask: np.ndarray, colors: np.ndarray) -> Image.Image:
    """
    mask: (H,W) int
    colors: (C,3) uint8
    """
    h, w = mask.shape
    c = colors.shape[0]
    mask_clamped = np.clip(mask, 0, c - 1)
    rgb = colors[mask_clamped]
    return Image.fromarray(rgb, mode="RGB")


def tensor_to_image(t: torch.Tensor) -> Image.Image:
    """
    t: (3,H,W) float in [0,1]
    """
    t = t.detach().cpu().clamp(0, 1)
    np_img = (t.numpy() * 255).astype(np.uint8)
    np_img = np.transpose(np_img, (1, 2, 0))  # HWC
    return Image.fromarray(np_img, mode="RGB")

# Plotting curves from eval_report.json

def _collect_metrics_from_report(report: Dict[str, Any]) -> Dict[str, List[float]]:
    """
    Flatten metrics from eval_report.json to {metric_name: [values_by_epoch]}.
    Handles scalar metrics (loss/miou/...) and hyperbolic dict metrics.
    and hierarchy_* metrics (hierarchy_loss + hierarchy_stats dict).
    """
    metric_series: Dict[str, List[float]] = {}

    epochs = report.get("epochs", [])
    for ep in epochs:
        m = ep.get("metrics", {})
        for key, val in m.items():
            if key == "hyperbolic" and isinstance(val, dict):
                for hkey, hval in val.items():
                    name = f"hyperbolic.{hkey}"
                    if hval is None:
                        continue
                    metric_series.setdefault(name, []).append(float(hval))
            elif key == "hierarchy_stats" and isinstance(val, dict):
                # flatten hierarchy_stats.{field} and nested dicts like
                # hierarchy_stats.d_stats.p50, hierarchy_stats.norm_stats.p99
                base = "hierarchy_stats"
                for hkey, hval in val.items():
                    if hval is None:
                        continue
                    if isinstance(hval, dict):
                        for skey, sval in hval.items():
                            if sval is None:
                                continue
                            name = f"{base}.{hkey}.{skey}"
                            metric_series.setdefault(name, []).append(float(sval))
                    else:
                        name = f"{base}.{hkey}"
                        metric_series.setdefault(name, []).append(float(hval))
            elif key == "consistency_stats" and isinstance(val, dict):
                for hkey, hval in val.items():
                    name = f"consistency_stats.{hkey}"
                    if hval is None or isinstance(hval, str):
                        continue
                    metric_series.setdefault(name, []).append(float(hval))
            elif key == "proto_classifier_state" and isinstance(val, dict):
                for hkey, hval in val.items():
                    name = f"proto_classifier_state.{hkey}"
                    if hval is None or isinstance(hval, str):
                        continue
                    metric_series.setdefault(name, []).append(float(hval))
            elif key == "gyroplane_classifier_state" and isinstance(val, dict):
                for hkey, hval in val.items():
                    name = f"gyroplane_classifier_state.{hkey}"
                    if hval is None or isinstance(hval, str):
                        continue
                    metric_series.setdefault(name, []).append(float(hval))
            else:
                if val is None:
                    continue
                metric_series.setdefault(key, []).append(float(val))

    return metric_series


def plot_eval_curves(report_path: str, output_path: str) -> None:
    with open(report_path, "r") as f:
        report = json.load(f)

    epochs = [ep.get("epoch", i + 1) for i, ep in enumerate(report.get("epochs", []))]
    if not epochs:
        print("No epochs found in eval_report.json, skip plotting.")
        return

    metric_series = _collect_metrics_from_report(report)
    if not metric_series:
        print("No metrics found in eval_report.json, skip plotting.")
        return

    preferred = ["loss", "miou", "tde", "hcs", "hierarchy_loss"]
    metric_names = [m for m in preferred if m in metric_series]
    others = [m for m in metric_series.keys() if m not in preferred]
    metric_names.extend(sorted(others))

    n_metrics = len(metric_names)
    rows = int(np.ceil(np.sqrt(n_metrics)))
    cols = int(np.ceil(n_metrics / rows))

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows), squeeze=False)

    for idx, name in enumerate(metric_names):
        r = idx // cols
        c = idx % cols
        ax = axes[r][c]

        values = metric_series[name]
        n = min(len(epochs), len(values))
        ax.plot(epochs[:n], values[:n], marker="o", markersize=4)
        ax.set_title(name)
        ax.set_xlabel("epoch")
        ax.grid(True, linestyle="--", alpha=0.3)

    for idx in range(n_metrics, rows * cols):
        r = idx // cols
        c = idx % cols
        fig.delaxes(axes[r][c])

    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved eval curves to {output_path}")


def _select_ckpt_path(run_dir: str) -> str:
    candidates = [
        os.path.join(run_dir, "best.pt"),
        os.path.join(run_dir, "last.pt"),
    ]
    for pth in candidates:
        if os.path.isfile(pth):
            return pth

    # fallback: 任意 .pt
    for name in os.listdir(run_dir):
        if name.endswith(".pt"):
            pth = os.path.join(run_dir, name)
            if os.path.isfile(pth):
                return pth
    return ""

# Occlusion sample preparation and visualization
def _prepare_occlusion_samples(
    num_classes: int,
    img_size: int,
    data_list_path: str,
    data_prefix: str,
    occ_p_list: List[float],
    occ_cfg: dict,
    split: str,
    num_samples: int,
    suffle: bool,
) -> Dict[float, Any]:
    tfm = Compose([ResizeToSquare(img_size)])
    list_path = data_list_path
    prefix = data_prefix
    dataset = ListSegDataset(list_path, transform=tfm, num_classes=num_classes, limit=None, prefix=prefix)
    loader = DataLoader(dataset, batch_size=1, shuffle=suffle, num_workers=2, pin_memory=True)

    base_samples: List[Dict[str, Any]] = []
    for i, batch in enumerate(loader):
        if i >= num_samples:
            break
        img_tensor = batch["image"].squeeze(0).cpu()  # (3,H,W)
        mask_np = batch["mask"].squeeze(0).cpu().numpy().astype(np.int64)
        base_samples.append({"image": img_tensor, "mask": mask_np})

    if not base_samples:
        print("No samples to visualize from dataset, skip mosaic.")
        return {}

    occ_samples: Dict[float, Any] = {}

    for occ_p in occ_p_list:
        occ_transform = None
        if occ_p is not None and occ_p > 0.0:
            occ_transform = RandomOcclusion(
                p=float(occ_p),
                num_holes=occ_cfg.get("num_holes", 10),
                per_image_prob=occ_cfg.get("per_image_prob", 1.0),
                fill_value=occ_cfg.get("fill_value", 0),
                apply_to_mask=occ_cfg.get("apply_to_mask", False),
                ignore_index=occ_cfg.get("ignore_index", 0),
                mask_only=True,
            )

        vis_samples = base_samples
        if occ_transform is not None:
            vis_samples = []
            for sample in base_samples:
                img_vis = tensor_to_image(sample["image"])
                img_np = np.array(img_vis, dtype=np.uint8)
                occ_img_np, _ = occ_transform(img_np, sample["mask"])
                vis_samples.append({**sample, "occ_image": occ_img_np})
        occ_samples[occ_p] = vis_samples

    return occ_samples

def _visualize_segmentation(
    model: torch.nn.Module,
    model_name: str,
    samples: List[Dict[str, Any]],
    device: torch.device,
    colors: np.ndarray,
    output_dir: str,
    split: str,
    rows: int = 4,
    occ_p: Optional[float] = None,
):
    mosaics: List[Image.Image] = []

    with torch.no_grad():
        for sample in samples:
            img_tensor = sample["image"]  # (3,H,W)
            mask_np = sample["mask"]  # (H,W)

            img_vis = tensor_to_image(img_tensor)
            gt_vis = colorize_mask(mask_np, colors)

            occ_img_np = sample.get("occ_image")
            if occ_img_np is not None:
                occ_img_vis = Image.fromarray(occ_img_np.astype(np.uint8), mode="RGB")

                # Run model on occluded image.
                occ_img_tensor = torch.from_numpy(
                    np.transpose(occ_img_np.astype(np.float32) / 255.0, (2, 0, 1))
                ).unsqueeze(0).to(device)
                logits = model(occ_img_tensor)
                pred_np = logits.argmax(1).squeeze(0).cpu().numpy().astype(np.int64)

                pred_vis = colorize_mask(pred_np, colors)
                w, h = img_vis.size
                grid = Image.new("RGB", (w * 4, h))
                grid.paste(img_vis, (0, 0))
                grid.paste(gt_vis, (w, 0))
                grid.paste(occ_img_vis, (2 * w, 0))
                grid.paste(pred_vis, (3 * w, 0))
            else:
                # Original 3-panel visualization (no occlusion).
                img = img_tensor.unsqueeze(0).to(device)
                logits = model(img)
                pred_np = logits.argmax(1).squeeze(0).cpu().numpy().astype(np.int64)
                pred_vis = colorize_mask(pred_np, colors)

                w, h = img_vis.size
                grid = Image.new("RGB", (w * 3, h))
                grid.paste(img_vis, (0, 0))
                grid.paste(gt_vis, (w, 0))
                grid.paste(pred_vis, (2 * w, 0))
            mosaics.append(grid)

    if not mosaics:
        print("No samples to visualize from dataset, skip mosaic.")
        return

    rows = max(1, rows)
    cols = int(np.ceil(len(mosaics) / rows))
    w, h = mosaics[0].size
    canvas = Image.new("RGB", (w * cols, h * rows), color=(0, 0, 0))

    for idx, im in enumerate(mosaics):
        r = idx // cols
        c = idx % cols
        canvas.paste(im, (c * w, r * h))

    if occ_p is None:
        mosaic_name = f"seg_vis_{split}.png"
    else:
        # encode p into filename, e.g. 0.1 -> occ0p1
        p_str = str(occ_p).replace(".", "p")
        mosaic_name = f"seg_vis_{split}_occ{p_str}_{model_name}.png"
    mosaic_output = os.path.join(output_dir, mosaic_name)
    canvas.save(mosaic_output)
    print(f"Saved segmentation visualization to {mosaic_output}")

def visualize_segmentation(
    ckpt_path: str,
    model_name: str,
    occ_samples: Dict[float, Any],
    output_dir: str,
    rows: int,
) -> None:

    if not os.path.isfile(ckpt_path):
        print(f"Checkpoint file {ckpt_path} does not exist, skip visualization.")
        return
    
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ckpt.get("cfg")
    if cfg is None:
        print(f"No 'cfg' found in checkpoint {ckpt_path}, skip segmentation visualization.")
        return

    device = torch.device(cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")

    num_classes = cfg["data"]["num_classes"]

    model = build_model(cfg, num_classes).to(device)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state)
    model.eval()

    colors = make_color_map(num_classes)

    for occ_p, vis_samples in occ_samples.items():
        _visualize_segmentation(
            model=model,
            model_name=model_name,
            samples=vis_samples,
            device=device,
            colors=colors,
            output_dir=output_dir,
            split="val",
            rows=rows,
            occ_p=occ_p,
        )

# Main functions to run from directory or subdirectories            

def run_from_dir(
    run_dir: str,
    occ_p_list: List[float] = [0.0],
    run_eval: bool = False,
    data_prefix: Optional[str] = None,
    output_dir: Optional[str] = None,
    occ_cfg: Optional[dict] = None,
    occ_samples: Optional[Dict[float, Any]] = None,
) -> None:

    run_dir = os.path.abspath(run_dir)

    if output_dir is None:
        output_dir = run_dir
    else:
        output_dir = os.path.abspath(output_dir)
        os.makedirs(output_dir, exist_ok=True)
    
    # 1) plot existing eval curves (skip if run_eval_report is True)
    report_path = os.path.join(run_dir, "eval_report.json")
    if os.path.isfile(report_path):
        curve_output = os.path.join(output_dir, "eval_curves.png")
        plot_eval_curves(report_path, curve_output)
    else:
        print(f"No eval_report.json found in {run_dir}, skip curves.")

    # 2) get ckpt path
    ckpt_path = _select_ckpt_path(run_dir)
    if not ckpt_path:
        print(f"No checkpoint (.pt) found in {run_dir}, skip segmentation visualization.")
        return

    # 3) call hyperbolic_pose/eval.py to generate evaluation report
    if run_eval:
        print("Running evaluation to generate eval_report.json...")
        occ_report_path = os.path.join(output_dir, "occlusion_eval_report.json")

        if occ_p_list is not None and len(occ_p_list) > 0:
            _run_occlusion_sweep(
                ckpt_path=ckpt_path,
                split="val",
                p_list=occ_p_list,
                output_path=occ_report_path,
                occlusion_cfg=occ_cfg,
                data_prefix=data_prefix,
            )
        else:
            _run_eval(
                ckpt_path=ckpt_path,
                split="val",
                output_path=occ_report_path,
                data_prefix=data_prefix,
            )

    # 4) visualize segmentation results with optional occlusion
    visualize_segmentation(
        ckpt_path=ckpt_path,
        model_name='model',
        occ_samples=occ_samples,
        output_dir=output_dir,
        rows=4,
    )

def run_in_subdirs(
    base_dir: str,
    run_eval: bool = False,
    occ_p_list: List[float] = [0.0],
    occ_cfg: dict = {},
    base_output_dir: Optional[str] = None,
    data_prefix: Optional[str] = None,
) -> None:
    base_dir = os.path.abspath(base_dir)

    for name in os.listdir(base_dir):
        dir_path = os.path.join(base_dir, name)
        if not os.path.isdir(dir_path):
            continue
        # output_dir = base_output_dir + "/" + dir_name of dir_path
        output_dir = dir_path
        if base_output_dir is not None:
            output_dir = os.path.join(os.path.abspath(base_output_dir), name)
            os.makedirs(output_dir, exist_ok=True)
        print(f"Processing run directory: {dir_path}, output to: {output_dir}")
        run_from_dir(
            dir_path,
            run_eval=run_eval,
            occ_p_list=occ_p_list,
            occ_cfg=occ_cfg,
            occ_samples=occ_samples,
            output_dir=output_dir,
            data_prefix=data_prefix,
        )

if __name__ == "__main__":
    suffle = False
    run_eval = False
    num_samples = 12
    occ_p_list = [0.0, 0.1, 0.2, 0.3]
    data_prefix = ""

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

    occ_samples = _prepare_occlusion_samples(
        num_classes=20,
        img_size=384,
        data_list_path="data/cihp/val.txt",
        data_prefix=data_prefix,
        occ_p_list=occ_p_list,
        occ_cfg=occ_cfg,
        split="val",
        num_samples=num_samples,
        suffle=suffle,
    )

    # run_dir = "res2/baseline_ci_hp_20250515_194353_2k_w12"
    # run_from_dir(
    #     run_dir,
    #     run_eval=run_eval,
    #     occ_p_list=occ_p_list,
    #     occ_cfg=occ_cfg,
    #     occ_samples=occ_samples,
    # )

    sub_dirs = "results"
    run_in_subdirs(
        sub_dirs,
        run_eval=run_eval,
        occ_p_list=occ_p_list,
        occ_cfg=occ_cfg,
        # base_output_dir="results_vis",
        data_prefix=data_prefix,
    )
