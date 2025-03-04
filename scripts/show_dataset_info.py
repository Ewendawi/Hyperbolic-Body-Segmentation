#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np
from scipy.io import loadmat


def is_mat_struct(x: Any) -> bool:
    return hasattr(x, "__dict__") and not isinstance(x, (dict, list, tuple, np.ndarray, str, bytes))


def squeeze(x: Any):
    if isinstance(x, np.ndarray):
        x = np.squeeze(x)
        if x.shape == ():
            return x.item()
        return x
    return x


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


def find_record(mat: Dict[str, Any]) -> Any:
    if "anno" in mat:
        return squeeze(mat["anno"])
    for k, v in mat.items():
        if k.startswith("__"):
            continue
        v = squeeze(v)
        if is_mat_struct(v):
            return v
    raise RuntimeError(f"Cannot find record. Keys={list(mat.keys())}")


def get_objects(rec: Any) -> List[Any]:
    return ensure_list(get_attr(rec, "objects", None))


def get_obj_class(obj: Any) -> str:
    return to_str(get_attr(obj, "class", "")).strip()


def get_parts(obj: Any) -> List[Any]:
    return ensure_list(get_attr(obj, "parts", None))


def get_part_name(part: Any) -> str:
    return to_str(get_attr(part, "part_name", "")).strip()


def collect_person_part_names(mat_dir: Path, limit: int = -1) -> Set[str]:
    part_names: Set[str] = set()
    mats = sorted(mat_dir.glob("*.mat"))
    if limit > 0:
        mats = mats[:limit]

    for i, mat_path in enumerate(mats, 1):
        m = loadmat(mat_path, struct_as_record=False, squeeze_me=True)
        rec = find_record(m)

        for obj in get_objects(rec):
            if get_obj_class(obj).lower() != "person":
                continue
            for part in get_parts(obj):
                pname = get_part_name(part)
                if pname:
                    part_names.add(pname)

    return part_names


def main():
    ap = argparse.ArgumentParser(description="Show all part names of PASCAL-Part person class.")
    ap.add_argument(
        "--mat_dir",
        type=str,
        default="data/ppp/PASCAL-PART/Annotations_Part",
        help="Directory containing PASCAL-Part .mat annotation files.",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=-1,
        help="Optional limit on number of .mat files to scan (-1 for all).",
    )
    args = ap.parse_args()

    mat_dir = Path(args.mat_dir)
    if not mat_dir.is_dir():
        raise FileNotFoundError(f"mat_dir not found: {mat_dir}")

    names = collect_person_part_names(mat_dir, limit=args.limit)
    names_sorted = sorted(names)

    print(f"Found {len(names_sorted)} unique part names for class 'person':")
    for n in names_sorted:
        print(n)


if __name__ == "__main__":
    main()

