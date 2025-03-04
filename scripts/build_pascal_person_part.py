#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image
from scipy.io import loadmat


# ---------- MATLAB struct helpers ----------
def is_mat_struct(x: Any) -> bool:
    return hasattr(x, "__dict__") and not isinstance(x, (dict, list, tuple, np.ndarray, str, bytes))

def get_fields(x: Any) -> List[str]:
    if is_mat_struct(x):
        return list(x.__dict__.keys())
    if isinstance(x, dict):
        return list(x.keys())
    return []

def get_attr(x: Any, key: str, default=None):
    if is_mat_struct(x):
        return getattr(x, key, default)
    if isinstance(x, dict):
        return x.get(key, default)
    return default

def squeeze(x: Any):
    if isinstance(x, np.ndarray):
        x = np.squeeze(x)
        if x.shape == ():
            return x.item()
        return x
    return x

def ensure_list(x: Any) -> List[Any]:
    x = squeeze(x)
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return list(x)
    if isinstance(x, np.ndarray):
        return list(x.flatten())
    return [x]

def to_str(x: Any) -> str:
    x = squeeze(x)
    if isinstance(x, bytes):
        return x.decode("utf-8", errors="ignore")
    if isinstance(x, str):
        return x
    if isinstance(x, np.ndarray) and x.dtype.kind in ("U", "S"):
        return str(x)
    return str(x)


# ---------- Part name -> class id mapping ----------
PERSON_PART_TO_ID_8 = {
    # 1: head (incl face)
    "hair": 1,
    "head": 1,
    "lear": 1, "rear": 1,
    "lebrow": 1, "rebrow": 1,
    "leye": 1, "reye": 1,
    "nose": 1,
    "mouth": 1,

    # 2: torso+neck
    "torso": 2,
    "neck": 2,

    # 3: upperarm
    "luarm": 3, "ruarm": 3,

    # 4: lowerarm + hand
    "llarm": 4, "rlarm": 4,
    "lhand": 4, "rhand": 4,

    # 5: upperleg
    "luleg": 5, "ruleg": 5,

    # 6: lowerleg
    "llleg": 6, "rlleg": 6,

    # 7: foot
    "lfoot": 7, "rfoot": 7,
}

def part_name_to_id(name: str, num_classes: int) -> int:
    name = name.strip().lower()
    cid = PERSON_PART_TO_ID_8.get(name, 0)
    # safety: if user sets fewer classes, clip unknowns to bg
    if cid >= num_classes:
        return 0
    return cid


# ---------- Parse record ----------
def find_record(mat: Dict[str, Any]) -> Any:
    # your probe shows top-level key 'anno'
    if "anno" in mat:
        return squeeze(mat["anno"])
    # fallback
    for k, v in mat.items():
        if k.startswith("__"):
            continue
        v = squeeze(v)
        if is_mat_struct(v):
            return v
    raise RuntimeError(f"Cannot find record. Keys={list(mat.keys())}")

def get_image_name(rec: Any) -> str:
    v = get_attr(rec, "imname", None)
    if v is None:
        raise RuntimeError(f"Missing imname. Fields={get_fields(rec)}")
    return Path(to_str(v)).name

def get_objects(rec: Any) -> List[Any]:
    return ensure_list(get_attr(rec, "objects", None))

def get_obj_class(obj: Any) -> str:
    return to_str(get_attr(obj, "class", "")).strip()

def get_parts(obj: Any) -> List[Any]:
    return ensure_list(get_attr(obj, "parts", None))

def get_part_name(part: Any) -> str:
    return to_str(get_attr(part, "part_name", "")).strip()

def get_mask(x: Any) -> Optional[np.ndarray]:
    """
    Extract binary mask from mat field 'mask'.
    Often stored as HxW logical/uint8/uint16.
    """
    m = get_attr(x, "mask", None)
    if m is None:
        return None
    m = squeeze(m)
    if isinstance(m, np.ndarray):
        # sometimes stored as 0/1 or 0/255
        return np.array(m)
    return None

def has_person(rec: Any) -> bool:
    for obj in get_objects(rec):
        if get_obj_class(obj).lower() == "person":
            return True
    return False


# ---------- Build semantic person-part mask ----------
def build_person_part_mask(img_path: Path, rec: Any, num_classes: int) -> Optional[np.ndarray]:
    """
    Create semantic mask for person parts using part.mask.
    Output: HxW int64 in [0, num_classes-1]
    """
    # Use image size as reference
    img = Image.open(img_path).convert("RGB")
    W, H = img.size
    sem = np.zeros((H, W), dtype=np.int64)

    found = False
    for obj in get_objects(rec):
        if get_obj_class(obj).lower() != "person":
            continue

        # iterate parts
        for part in get_parts(obj):
            pname = get_part_name(part)
            if not pname:
                continue
            cid = part_name_to_id(pname, num_classes)
            if cid == 0:
                continue

            pm = get_mask(part)
            if pm is None:
                continue

            # Ensure mask is HxW
            pm = np.array(pm)
            if pm.ndim != 2:
                pm = np.squeeze(pm)
            if pm.shape != (H, W):
                # Some releases store masks transposed or with different dims
                if pm.shape == (W, H):
                    pm = pm.T
                else:
                    # As a last resort, skip inconsistent sample
                    continue

            # binary condition
            on = pm > 0
            sem[on] = cid
            found = True

    if not found:
        return None
    return sem


# ---------- Split handling ----------

def load_split_ids(voc_root: Path, split: str, split_mode: str) -> List[str]:
    """Load image ids (without extension) from VOC ImageSets.

    split_mode:
      - segmentation: ImageSets/Segmentation/{train,val}.txt
      - person_main:  ImageSets/Main/person_{train,val}.txt (fallback to person_trainval.txt for train if needed)
    """
    if split_mode == "segmentation":
        p = voc_root / "ImageSets" / "Segmentation" / f"{split}.txt"
    elif split_mode == "person_main":
        # VOC detection-style split for person category
        # Common files: person_train.txt, person_val.txt, person_trainval.txt
        p = voc_root / "ImageSets" / "Main" / f"person_{split}.txt"
        if (not p.exists()) and split == "train":
            p = voc_root / "ImageSets" / "Main" / "person_trainval.txt"
    else:
        raise ValueError(f"Unknown split_mode: {split_mode}")

    if not p.exists():
        raise FileNotFoundError(f"Split file not found: {p}")

    lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # person_main split files are usually: <image_id> <label>, where label in {-1, 1}
    if split_mode == "person_main":
        ids = []
        for ln in lines:
            parts = ln.split()
            if len(parts) == 1:
                # some VOC versions store only ids
                ids.append(parts[0])
                continue
            img_id, lab = parts[0], parts[1]
            try:
                lab_i = int(float(lab))
            except Exception:
                lab_i = 0
            if lab_i == 1:
                ids.append(img_id)
        return ids

    return lines


def find_mat_for_id(mat_dir: Path, img_id: str) -> Optional[Path]:
    cands = [mat_dir / f"{img_id}.mat", mat_dir / f"{img_id}.jpg.mat"]
    for c in cands:
        if c.exists():
            return c
    hits = list(mat_dir.glob(f"{img_id}*.mat"))
    return hits[0] if hits else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voc_root", default="data/ppp/VOC2010", 
                    type=str)
    ap.add_argument("--mat_dir", default="data/ppp/PASCAL-PART/Annotations_Part", 
                    type=str)
    ap.add_argument("--out_dir", default="data/ppp", 
                    type=str)
    ap.add_argument(
        "--split_mode",
        type=str,
        default="person_main",
        choices=["segmentation", "person_main"],
        help="Which VOC split to use: segmentation (ImageSets/Segmentation) or person_main (ImageSets/Main/person_*).",
    )
    ap.add_argument("--num_classes", type=int, default=8)
    ap.add_argument("--generate_masks", default=True,
                    action="store_true")
    ap.add_argument("--probe_one", type=str, default="")
    args = ap.parse_args()

    voc_root = Path(args.voc_root)
    jpeg_dir = voc_root / "JPEGImages"
    mat_dir = Path(args.mat_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mask_dir = out_dir / "masks"
    if args.generate_masks:
        mask_dir.mkdir(parents=True, exist_ok=True)

    # args.probe_one = "2010_005876"

    if args.probe_one:
        img_id = args.probe_one
        img_path = jpeg_dir / f"{img_id}.jpg"
        mat_path = find_mat_for_id(mat_dir, img_id)
        print("img:", img_path)
        print("mat:", mat_path)
        m = loadmat(mat_path, struct_as_record=False, squeeze_me=True)
        rec = find_record(m)
        print("mat keys:", [k for k in m.keys() if not k.startswith("__")])
        print("record fields:", get_fields(rec))
        print("imname:", get_image_name(rec))
        objs = get_objects(rec)
        print("num objects:", len(objs))
        if objs:
            print("object[0] fields:", get_fields(objs[0]))
            print("object[0] class:", get_obj_class(objs[0]))
            parts = get_parts(objs[0])
            print("num parts in object[0]:", len(parts))
            if parts:
                print("part[0] fields:", get_fields(parts[0]))
                print("part[0] name:", get_part_name(parts[0]))
                pm = get_mask(parts[0])
                print("part[0] mask shape:", None if pm is None else np.array(pm).shape)
        print("has_person:", has_person(rec))

        if args.generate_masks:
            sem = build_person_part_mask(img_path, rec, args.num_classes)
            if sem is not None:
                print("semantic mask shape:", sem.shape)
                print("unique ids in mask:", np.unique(sem))
            else:
                print("no person parts found, sem mask is None")
        return

    train_ids = load_split_ids(voc_root, "train", args.split_mode)
    val_ids = load_split_ids(voc_root, "val", args.split_mode)

    def process(split_ids: List[str], split_name: str) -> int:
        lines = []
        stats = dict(missing_img=0, missing_mat=0, no_person=0, no_mask=0, kept=0)

        count = 0
        for img_id in split_ids:
            img_path = jpeg_dir / f"{img_id}.jpg"
            if not img_path.exists():
                stats["missing_img"] += 1
                continue

            mat_path = find_mat_for_id(mat_dir, img_id)
            if mat_path is None or not mat_path.exists():
                stats["missing_mat"] += 1
                continue

            m = loadmat(mat_path, struct_as_record=False, squeeze_me=True)
            rec = find_record(m)

            if not has_person(rec):
                stats["no_person"] += 1
                continue

            mask_path = mask_dir / f"{img_id}.png"
            if args.generate_masks:
                sem = build_person_part_mask(img_path, rec, args.num_classes)
                if sem is None:
                    stats["no_mask"] += 1
                    continue
                Image.fromarray(sem.astype(np.uint8), mode="L").save(mask_path)
            else:
                if not mask_path.exists():
                    stats["no_mask"] += 1
                    continue

            lines.append(f"{img_path.as_posix()} {mask_path.as_posix()}")
            stats["kept"] += 1
            count += 1
            if count % 200 == 0:
                print(f"[{split_name}] Processed {count}/{len(split_ids)} candidates (kept={stats['kept']}, no_person={stats['no_person']}, no_mask={stats['no_mask']})")

        (out_dir / f"{split_name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[{split_name}] {stats}")
        return stats["kept"]

    ntr = process(train_ids, "train")
    nva = process(val_ids, "val")

    print(f"Done. split_mode={args.split_mode} train={ntr}, val={nva}")
    print(f"Lists in: {out_dir}")
    if args.generate_masks:
        print(f"Masks in: {mask_dir}")

def show_mask_example(file_path: str):
    import numpy as np
    from PIL import Image

    p = "data/ppp/masks/2008_000144.png"
    m = np.array(Image.open(p))
    print("shape:", m.shape, "dtype:", m.dtype)
    print("unique:", np.unique(m)[:50])
    print("min/max:", m.min(), m.max())

    import matplotlib.pyplot as plt
    plt.imshow(m, vmin=0, vmax=7, cmap="tab20")
    plt.colorbar()
    plt.show()

def check_masks():
    from pathlib import Path
    import numpy as np
    from PIL import Image
    import random

    mask_dir = Path("data/ppp/masks")
    paths = list(mask_dir.glob("*.png"))
    print("num masks:", len(paths))

    sample = random.sample(paths, min(300, len(paths)))

    nonempty = 0
    label_hist = {i: 0 for i in range(8)}  # 0..7
    for p in sample:
        m = np.array(Image.open(p))
        mx = int(m.max())
        if mx > 0:
            nonempty += 1
        u, c = np.unique(m, return_counts=True)
        for ui, ci in zip(u.tolist(), c.tolist()):
            if ui in label_hist:
                label_hist[ui] += ci

    print("nonempty:", nonempty, "/", len(sample))
    print("max label seen:", max([i for i,v in label_hist.items() if v>0]))
    print("pixel histogram (sample):", label_hist)



    from pathlib import Path

    train = set([ln.split()[1] for ln in Path("data/ppp/train.txt").read_text().splitlines() if ln.strip()])
    val   = set([ln.split()[1] for ln in Path("data/ppp/val.txt").read_text().splitlines() if ln.strip()])
    listed = train | val
    files  = set([p.as_posix() for p in Path("data/ppp/masks").glob("*.png")])

    print("train", len(train), "val", len(val), "union", len(listed), "mask_files", len(files))
    print("extra mask files:", list(files - listed)[:10])
    print("missing mask files:", list(listed - files)[:10])


if __name__ == "__main__":
    main()
    check_masks()