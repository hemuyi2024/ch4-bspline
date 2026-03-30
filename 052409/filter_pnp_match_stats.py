import argparse
import os
import re
from typing import List, Tuple


def load_stats(path: str) -> Tuple[str, List[str]]:
    with open(path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    if not lines:
        raise ValueError(f"统计文件为空: {path}")

    header = lines[0]
    rows = lines[1:] if header.startswith("img_uav ") else lines
    if not rows:
        raise ValueError(f"统计文件没有数据行: {path}")
    return header, rows


def load_frame_ids(path: str) -> List[int]:
    pattern = re.compile(r"Frame ID:\s*(\d+)")
    frame_ids: List[int] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            m = pattern.search(line)
            if m:
                frame_ids.append(int(m.group(1)))
    if not frame_ids:
        raise ValueError(f"未解析到任何 Frame ID: {path}")
    return frame_ids


def filter_by_keyframes(rows: List[str], frame_ids: List[int]) -> List[str]:
    n = len(rows)
    selected: List[str] = []
    skipped = 0
    for fid in frame_ids:
        if 0 <= fid < n:
            selected.append(rows[fid])
        else:
            skipped += 1
    if skipped > 0:
        print(f"警告: 有 {skipped} 个 Frame ID 超出范围 [0, {n - 1}]，已跳过。")
    return selected


def save_stats(path: str, header: str, rows: List[str]) -> None:
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(header + "\n")
        for row in rows:
            f.write(row + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="按关键帧 Frame ID 筛选 pnp_match_stats.txt。")
    parser.add_argument(
        "--stats_file",
        default="/home/lty/paper/results/011006/pnp_match_stats.txt",
        help="原始统计文件，首行为表头，后续每行一帧统计",
    )
    parser.add_argument(
        "--keyframe_file",
        default="/home/lty/outputs/scene_match_seu_0110_6/KeyFrameId.txt",
        help="关键帧记录文件，包含 Frame ID",
    )
    parser.add_argument(
        "--output_file",
        default="/home/lty/code_my/ch4-Bspline/data/011006/dsm_keyframe_pnp_match_stats.txt",
        help="筛选后统计文件输出路径",
    )
    args = parser.parse_args()

    header, rows = load_stats(args.stats_file)
    frame_ids = load_frame_ids(args.keyframe_file)
    selected = filter_by_keyframes(rows, frame_ids)

    if not selected:
        raise ValueError("筛选后结果为空，请检查关键帧编号与统计文件行数。")

    save_stats(args.output_file, header, selected)
    print(f"原始统计行数(不含表头): {len(rows)}")
    print(f"关键帧数量: {len(frame_ids)}")
    print(f"成功筛选数量: {len(selected)}")
    print(f"已保存到: {args.output_file}")


if __name__ == "__main__":
    main()
