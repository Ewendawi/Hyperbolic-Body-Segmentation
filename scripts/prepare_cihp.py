#!/usr/bin/env python3
import argparse
import os
from pathlib import Path
import random
import shutil
from typing import List, Tuple

import numpy as np
from PIL import Image

EXPECTED_NUM_CLASSES = 20  # CIHP human parsing labels: 0..19

def list_pairs(img_dir: Path, mask_dir: Path, img_exts=(".jpg", ".jpeg", ".png")) -> List[Tuple[Path, Path]]:
    pairs = []
    if not img_dir.exists():
        raise FileNotFoundError(f"Missing image dir: {img_dir}")
    if not mask_dir.exists():
        raise FileNotFoundError(f"Missing mask dir: {mask_dir}")

    imgs = []
    for ext in img_exts:
        imgs.extend(sorted(img_dir.glob(f"*{ext}")))

    for img_path in imgs:
        mask_path = mask_dir / (img_path.stem + ".png")
        if mask_path.exists():
            pairs.append((img_path, mask_path))
    return pairs

def check_mask(mask_path: Path, num_classes: int, allow_rgb_to_gray: bool = True) -> Tuple[bool, str]:
    """
    Returns (ok, message). If allow_rgb_to_gray, we accept RGB masks that are actually single-channel encoded.
    """
    try:
        m = Image.open(mask_path)
        arr = np.array(m)
    except Exception as e:
        return False, f"Failed to read: {e}"

    # handle RGB masks that are actually grayscale duplicated
    if arr.ndim == 3:
        if allow_rgb_to_gray and arr.shape[2] in (3, 4):
            # check if all channels equal (or alpha ignored)
            rgb = arr[:, :, :3]
            if np.all(rgb[:, :, 0] == rgb[:, :, 1]) and np.all(rgb[:, :, 1] == rgb[:, :, 2]):
                arr = rgb[:, :, 0]
            else:
                return False, f"Mask is RGB with differing channels: shape={arr.shape}"
        else:
            return False, f"Mask has 3 dims: shape={arr.shape}"

    if arr.ndim != 2:
        return False, f"Mask not 2D: shape={arr.shape}"

    minv = int(arr.min())
    maxv = int(arr.max())
    if minv < 0 or maxv >= num_classes:
        return False, f"Label out of range: min={minv}, max={maxv}, expected [0,{num_classes-1}]"

    return True, f"OK: shape={arr.shape}, min={minv}, max={maxv}"

def write_list(pairs: List[Tuple[Path, Path]], out_txt: Path, abs_path: bool = True) -> None:
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    with out_txt.open("w", encoding="utf-8") as f:
        for img_path, mask_path in pairs:
            if abs_path:
                f.write(f"{img_path.resolve()} {mask_path.resolve()}\n")
            else:
                f.write(f"{img_path.as_posix()} {mask_path.as_posix()}\n")

def maybe_stage(pairs: List[Tuple[Path, Path]], stage_dir: Path, mode: str = "link") -> List[Tuple[Path, Path]]:
    """
    Create a unified staging directory:
      stage_dir/images/<stem>.<ext>
      stage_dir/masks/<stem>.png

    mode:
      - "copy": physically copy files
      - "link": create symlink (fast, requires filesystem support)
      - "none": do nothing
    Returns staged pairs (paths in stage_dir).
    """
    if mode == "none":
        return pairs

    img_out = stage_dir / "images"
    mask_out = stage_dir / "masks"
    img_out.mkdir(parents=True, exist_ok=True)
    mask_out.mkdir(parents=True, exist_ok=True)

    staged = []
    for img_path, mask_path in pairs:
        dst_img = img_out / img_path.name
        dst_mask = mask_out / mask_path.name

        def do_link(src: Path, dst: Path):
            if dst.exists():
                return
            os.symlink(src.resolve(), dst)

        def do_copy(src: Path, dst: Path):
            if dst.exists():
                return
            shutil.copy2(src, dst)

        if mode == "link":
            do_link(img_path, dst_img)
            do_link(mask_path, dst_mask)
        elif mode == "copy":
            do_copy(img_path, dst_img)
            do_copy(mask_path, dst_mask)
        else:
            raise ValueError(f"Unknown stage mode: {mode}")

        staged.append((dst_img, dst_mask))
    return staged

def main(cihp_root: str = "data/cihp/CIHP", 
         out_dir: str = "data/cihp", 
         sample_check: int = 50, 
         abs_path: bool = True, 
         num_classes: int = EXPECTED_NUM_CLASSES, 
         stage_mode: str = "none", 
         stage_train_dir: str = "", 
         stage_val_dir: str = ""):

    root = Path(cihp_root)
    out_dir = Path(out_dir)

    train_img = root / "Training" / "Images"
    train_mask = root / "Training" / "Category_ids"
    val_img = root / "Validation" / "Images"
    val_mask = root / "Validation" / "Category_ids"

    print("[1/4] Scanning pairs...")
    train_pairs = list_pairs(train_img, train_mask)
    val_pairs = list_pairs(val_img, val_mask)
    print(f"  Train pairs: {len(train_pairs)}")
    print(f"  Val pairs:   {len(val_pairs)}")

    if len(train_pairs) == 0 or len(val_pairs) == 0:
        raise RuntimeError("Found 0 pairs in train/val. Check directory structure and filenames.")

    print("[2/4] Sampling sanity checks...")
    rng = random.Random(42)

    def sample_and_check(pairs, name):
        k = min(sample_check, len(pairs))
        sampled = rng.sample(pairs, k=k)
        bad = 0
        for _, mask_path in sampled:
            ok, msg = check_mask(mask_path, num_classes)
            if not ok:
                bad += 1
                print(f"  [BAD {name}] {mask_path}: {msg}")
        if bad == 0:
            print(f"  {name}: all {k} sampled masks look OK.")
        else:
            raise RuntimeError(f"{name}: {bad}/{k} sampled masks failed checks. Fix masks before training.")

    sample_and_check(train_pairs, "train")
    sample_and_check(val_pairs, "val")

    print("[3/4] Optional staging...")
    if stage_mode != "none":
        if not stage_train_dir or not stage_val_dir:
            raise ValueError("If --stage_mode is link/copy, you must set --stage_train_dir and --stage_val_dir.")
        train_pairs = maybe_stage(train_pairs, Path(stage_train_dir), mode=stage_mode)
        val_pairs = maybe_stage(val_pairs, Path(stage_val_dir), mode=stage_mode)
        print(f"  Staged train to: {stage_train_dir}")
        print(f"  Staged val to:   {stage_val_dir}")

    print("[4/4] Writing train.txt / val.txt ...")
    write_list(train_pairs, out_dir / "train.txt", abs_path=abs_path)
    write_list(val_pairs, out_dir / "val.txt", abs_path=abs_path)
    print(f"  Wrote: {(out_dir / 'train.txt').resolve()}")
    print(f"  Wrote: {(out_dir / 'val.txt').resolve()}")

    print("Done. Now you can train using your ListSegDataset + these txt files.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cihp_root", type=str, default="data/cihp/CIHP", 
                    help="Path to CIHP root folder (contains Training/ Validation/)")
    ap.add_argument("--out_dir", type=str, default="data/cihp", 
                    help="Where to write train.txt/val.txt")
    ap.add_argument("--num_classes", type=int, default=EXPECTED_NUM_CLASSES)
    ap.add_argument("--abs_path", action="store_true", help="Write absolute paths in txt (recommended)")
    ap.add_argument("--sample_check", type=int, default=50, help="How many masks to sample-check per split")
    ap.add_argument("--stage_mode", type=str, default="none", choices=["none", "link", "copy"],
                    help="Optionally stage into a clean directory before writing txt")
    ap.add_argument("--stage_train_dir", type=str, default="", help="If stage_mode != none, stage train here")
    ap.add_argument("--stage_val_dir", type=str, default="", help="If stage_mode != none, stage val here")
    args = ap.parse_args()

    main(
        cihp_root=args.cihp_root,
        out_dir=args.out_dir,
        sample_check=args.sample_check,
        abs_path=args.abs_path,
        num_classes=args.num_classes,
        stage_mode=args.stage_mode,
        stage_train_dir=args.stage_train_dir,
        stage_val_dir=args.stage_val_dir,
    )
    