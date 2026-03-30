import argparse
import os
import re
from typing import List, Tuple


def load_localizations(path: str) -> List[str]:
    rows: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            rows.append(s)
    if not rows:
        raise ValueError(f"定位结果为空: {path}")
    return rows


def load_keyframe_pairs(path: str) -> List[Tuple[int, int]]:
    """
    解析关键帧映射:
    KeyFrame ID: <kid>, Frame ID: <fid>
    返回 [(kid, fid), ...]
    """
    pattern = re.compile(r"KeyFrame ID:\s*(\d+)\s*,\s*Frame ID:\s*(\d+)")
    pairs: List[Tuple[int, int]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            m = pattern.search(line)
            if m:
                pairs.append((int(m.group(1)), int(m.group(2))))
    if not pairs:
        raise ValueError(f"未解析到任何 KeyFrame/Frame 映射: {path}")
    return pairs


def filter_by_keyframes(localizations: List[str], pairs: List[Tuple[int, int]]) -> List[str]:
    n = len(localizations)
    selected: List[str] = []
    skipped = 0
    for _, fid in pairs:
        # 关键规则：Frame ID 是从 0 开始计数，因此要取文件中的第 (fid + 1) 行
        if 0 <= fid < n:
            selected.append(localizations[fid])
        else:
            skipped += 1
    if skipped > 0:
        print(f"警告: 有 {skipped} 个 Frame ID 超出范围 [0, {n - 1}]，已跳过。")
    return selected


def save_rows(path: str, rows: List[str]) -> None:
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(row + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="按关键帧 Frame ID 从定位结果中筛选对应行并保存。")
    parser.add_argument(
        "--loc_file",
        default="/home/lty/paper/results/052409/dsm_pnp3d.txt",
        help="原始定位结果文件，每行格式: x y z",
    )
    parser.add_argument(
        "--keyframe_file",
        default="/home/lty/outputs/seu0524/009/KeyFrameId.txt",
        help="关键帧记录文件，格式: KeyFrame ID: x, Frame ID: y",
    )
    parser.add_argument(
        "--output_file",
        default="/home/lty/code_my/ch4-Bspline/data/052409/dsm_keyframe_localization.txt",
        help="筛选结果输出文件",
    )
    args = parser.parse_args()

    localizations = load_localizations(args.loc_file)
    pairs = load_keyframe_pairs(args.keyframe_file)
    selected = filter_by_keyframes(localizations, pairs)

    if not selected:
        raise ValueError("筛选后结果为空，请检查关键帧编号与定位文件行数。")

    save_rows(args.output_file, selected)
    print(f"原始定位行数: {len(localizations)}")
    print(f"关键帧数量: {len(pairs)}")
    print(f"成功筛选数量: {len(selected)}")
    print(f"已保存到: {args.output_file}")


if __name__ == "__main__":
    main()
