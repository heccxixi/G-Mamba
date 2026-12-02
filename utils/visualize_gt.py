import os
import argparse
from typing import Optional, Tuple

import numpy as np
from scipy.io import loadmat
from PIL import Image


COMMON_KEYS = [
    "gt", "GT", "label", "labels", "Y", "truth", "map", "Mask"
]


def find_gt_array(mat_dict: dict) -> np.ndarray:
    """Find a suitable 2D label array from a loaded .mat dictionary."""
    candidates = []
    for k, v in mat_dict.items():
        if k.startswith("__"):
            continue
        if isinstance(v, np.ndarray):
            if v.ndim == 2 and v.size > 1:
                candidates.append((k, v))

    # Prefer common keys if present
    for key in COMMON_KEYS:
        if key in mat_dict and isinstance(mat_dict[key], np.ndarray):
            v = mat_dict[key]
            if v.ndim == 2 and v.size > 1:
                return mat_to_int_labels(v)

    # Fallback: take the largest 2D array
    if candidates:
        candidates.sort(key=lambda kv: kv[1].size, reverse=True)
        return mat_to_int_labels(candidates[0][1])

    raise ValueError("未在 .mat 文件中找到合适的 2D 标签数组")


def mat_to_int_labels(arr: np.ndarray) -> np.ndarray:
    """Convert MATLAB style arrays to integer label map (squeeze, cast)."""
    arr = np.array(arr)
    if arr.dtype.kind in {"f"}:
        arr = np.rint(arr).astype(np.int32)
    else:
        arr = arr.astype(np.int32)
    return arr


def build_palette(num_classes: int) -> np.ndarray:
    """Build a color palette for classes. Index 0 reserved for background."""
    base_colors = np.array([
        [0, 0, 0],        # 0 background
        [255, 0, 0],      # 1 red
        [0, 255, 0],      # 2 green
        [0, 0, 255],      # 3 blue
        [255, 255, 0],    # 4 yellow
        [255, 0, 255],    # 5 magenta
        [0, 255, 255],    # 6 cyan
        [255, 128, 0],    # 7 orange
        [128, 0, 255],    # 8 purple
        [0, 128, 255],    # 9 sky
        [128, 255, 0],    # 10 lime
        [255, 0, 128],    # 11 rose
        [0, 255, 128],    # 12 mint
        [128, 0, 128],    # 13 violet
        [128, 128, 0],    # 14 olive
        [0, 128, 128],    # 15 teal
        [192, 64, 0],     # 16 brown
        [64, 0, 192],     # 17 indigo
        [0, 192, 64],     # 18 spring
        [192, 0, 64],     # 19 crimson
    ], dtype=np.uint8)

    if num_classes + 1 <= base_colors.shape[0]:
        return base_colors[: num_classes + 1]

    # If more classes, generate colors procedurally
    rng = np.random.default_rng(42)
    extra = rng.integers(0, 255, size=(num_classes + 1 - base_colors.shape[0], 3), dtype=np.uint8)
    palette = np.concatenate([base_colors, extra], axis=0)
    palette[0] = [0, 0, 0]
    return palette


def labels_to_rgb(label_map: np.ndarray, palette: np.ndarray) -> np.ndarray:
    h, w = label_map.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    max_index = palette.shape[0] - 1
    clipped = np.clip(label_map, 0, max_index)
    rgb = palette[clipped]
    return rgb


def resolve_gt_path(root: str, dataset: str) -> Tuple[str, str]:
    """Resolve .mat path and output filename based on dataset name."""
    dataset_lower = dataset.lower()
    if dataset_lower == "trento":
        mat_path = os.path.join(root, "DAHGMN", "HSI_LIDAR_Trento", "gt.mat")
        out_name = "Trento_gt.png"
    elif dataset_lower in ("muufl", "muu fl", "muu" ):
        mat_path = os.path.join(root, "DAHGMN", "HSI_LIDAR_MUUFL", "gt.mat")
        out_name = "MUUFL_gt.png"
    else:
        raise ValueError(f"暂不支持的数据集: {dataset}")
    return mat_path, out_name


def main():
    parser = argparse.ArgumentParser(description="可视化 Ground Truth 分类图")
    parser.add_argument("--dataset", default="Muufl", choices=["Trento", "Muufl"], help="选择数据集")
    parser.add_argument("--root", default="C:/Users/hhh/Desktop/第一个点/MbaGCN_HSI", help="工作区根目录，默认推断为脚本上级")
    parser.add_argument("--out", default=None, help="输出文件路径 (PNG)")
    args = parser.parse_args()

    # Resolve root path
    root = args.root
    if root is None:
        # Try to use three levels up from this file
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

    mat_path, default_name = resolve_gt_path(root, args.dataset)
    if not os.path.exists(mat_path):
        raise FileNotFoundError(f"未找到 gt.mat 文件: {mat_path}")

    # Load .mat and find label map
    d = loadmat(mat_path)
    label_map = find_gt_array(d)

    # Compute class count ignoring background 0
    unique_labels = np.unique(label_map)
    max_label = int(unique_labels.max()) if unique_labels.size > 0 else 0
    num_classes = max_label

    palette = build_palette(num_classes)
    rgb = labels_to_rgb(label_map, palette)

    out_dir = os.path.join(root, "output")
    os.makedirs(out_dir, exist_ok=True)
    out_path = args.out or os.path.join(out_dir, default_name)

    Image.fromarray(rgb).save(out_path)
    print(f"已生成分类图: {out_path}")


if __name__ == "__main__":
    main()
