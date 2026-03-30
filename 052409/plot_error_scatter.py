#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


def load_error_file(input_file: Path) -> pd.DataFrame:
    # 文件格式为以空白符分隔的表格，表头包含 Dist3D 和 FlightDist。
    df = pd.read_csv(input_file, sep=r"\s+", engine="python")

    required_cols = {"Dist3D", "FlightDist"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(
            f"输入文件缺少必要列: {', '.join(sorted(missing))}. "
            f"实际列为: {', '.join(df.columns)}"
        )
    return df


def plot_error_scatter(
    bspline_file: Path, dsm_pnp_file: Path, output_file: Path
) -> None:
    bspline_df = load_error_file(bspline_file)
    dsm_df = load_error_file(dsm_pnp_file)
    bspline_error = bspline_df["Dist3D"]
    dsm_error = dsm_df["Dist3D"]

    fig, (ax_scatter, ax_hist) = plt.subplots(
        1,
        2,
        figsize=(11.0, 4.0),
        facecolor="white",
        gridspec_kw={"width_ratios": [4.8, 1.7], "wspace": 0.04},
        sharey=True,
        constrained_layout=True,
    )
    ax_scatter.set_facecolor("white")
    ax_hist.set_facecolor("white")

    # 两组散点使用高对比但不刺眼的配色，便于论文/报告展示。
    ax_scatter.scatter(
        bspline_df["FlightDist"],
        bspline_error,
        s=48,
        alpha=0.82,
        color=(0.9, 0.5, 0.1),  # B-spline（同参考中 Ours / Proposed）
        edgecolors="white",
        linewidths=0.4,
        label="Ours",
    )
    ax_scatter.scatter(
        dsm_df["FlightDist"],
        dsm_error,
        s=48,
        alpha=0.78,
        color=(0.2, 0.3, 0.8),  # DSM-PnP
        edgecolors="white",
        linewidths=0.9,
        label="DSM-PnP",
    )

    # 右侧误差分布柱状图（横向），并与左侧散点图共享误差纵轴。
    max_err = max(float(bspline_error.max()), float(dsm_error.max()))
    bins = np.linspace(0.0, max_err * 1.02, 17)
    bspline_counts, bin_edges = np.histogram(bspline_error, bins=bins)
    dsm_counts, _ = np.histogram(dsm_error, bins=bins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    bin_heights = np.diff(bin_edges) * 0.9

    bspline_color = (0.9, 0.5, 0.1)
    dsm_color = (0.2, 0.3, 0.8)

    # 重合段用“数量更少的一方”颜色；非重合段用“数量更多的一方”颜色。
    for i, y_center in enumerate(bin_centers):
        b = int(bspline_counts[i])
        d = int(dsm_counts[i])
        overlap = min(b, d)
        diff = abs(b - d)

        if b <= d:
            smaller_color = bspline_color
            larger_color = dsm_color
        else:
            smaller_color = dsm_color
            larger_color = bspline_color

        if overlap > 0:
            ax_hist.barh(
                y_center,
                overlap,
                height=bin_heights[i],
                color=smaller_color,
                edgecolor="white",
                linewidth=0.6,
            )
        if diff > 0:
            ax_hist.barh(
                y_center,
                diff,
                left=overlap,
                height=bin_heights[i],
                color=larger_color,
                edgecolor="white",
                linewidth=0.6,
            )

    # 纯白背景，不显示网格；仅保留清晰边框与刻度。
    ax_scatter.grid(False)
    ax_hist.grid(False)
    for spine in ax_scatter.spines.values():
        spine.set_color("#333333")
        spine.set_linewidth(0.9)
    for spine in ax_hist.spines.values():
        spine.set_color("#333333")
        spine.set_linewidth(0.9)
    ax_scatter.tick_params(axis="both", colors="#222222", labelsize=14)
    ax_hist.tick_params(axis="x", colors="#222222", labelsize=14)
    ax_hist.tick_params(axis="y", left=False, labelleft=False)

    ax_scatter.set_xlabel("Flight Distance (m)", fontsize=14)
    ax_scatter.set_ylabel("Positioning Error (m)", fontsize=14)
    ax_hist.set_xlabel("Count", fontsize=14)
    # plt.title("Total Error Comparison vs Flight Distance", fontsize=14, pad=10)
    ax_scatter.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        fontsize=14,
    )
    hist_legend_handles = [
        Patch(facecolor=bspline_color, edgecolor="white", label="Ours"),
        Patch(facecolor=dsm_color, edgecolor="white", label="DSM-PnP"),
    ]
    ax_hist.legend(
        handles=hist_legend_handles,
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        fontsize=14,
    )

    y_min = min(float(bspline_error.min()), float(dsm_error.min()))
    y_max = max_err * 1.02
    ax_scatter.set_ylim(y_min - 0.02 * (y_max - y_min), y_max)

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_file, dpi=300)
    plt.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="绘制两种方法总误差(Dist3D)与飞行距离(FlightDist)的对比散点图"
    )
    parser.add_argument(
        "--bspline",
        type=Path,
        default=Path(
            "/home/lty/code_my/ch4-Bspline/outputs/052409/v3/dsm_keyframe_localization_fix_bspline_v3_fix_error_s0.01.txt"
        ),
        help="B-spline方法误差文件路径",
    )
    parser.add_argument(
        "--dsm",
        type=Path,
        default=Path("/home/lty/code_my/ch4-Bspline/data/052409/dsm_pnp_error.txt"),
        help="DSM-PnP方法误差文件路径",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("outputs/052409/error_scatter_compare.svg"),
        help="输出图片路径",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    plot_error_scatter(args.bspline, args.dsm, args.output)
    print(f"已保存散点图: {args.output}")


if __name__ == "__main__":
    main()
