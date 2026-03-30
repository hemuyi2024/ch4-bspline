"""
3D 轨迹可视化：格式与配色参考 ch4/generate3d_scripts/052410/plot_3d_traj.py（matplotlib 3D）。
三条轨迹：真值、ElevPnP 原始、B 样条平滑（绘图时将 ElevPnP 与 B-spline 整体平移，使各自起点与真值起点重合）。
"""
import argparse
import os

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


def load_trajectory(file_path: str):
    data = np.loadtxt(file_path, dtype=np.float64)
    if data.ndim != 2 or data.shape[1] != 3:
        raise ValueError(f"文件格式错误（应为 N x 3）: {file_path}")
    return data[:, 0], data[:, 1], data[:, 2]


def align_trajectories(ref_xyz, xyz):
    """将轨迹平移，使其起点与参考轨迹起点对齐（与 plot_3d_traj.py 一致）"""
    dx = ref_xyz[0][0] - xyz[0][0]
    dy = ref_xyz[1][0] - xyz[1][0]
    dz = ref_xyz[2][0] - xyz[2][0]
    return xyz[0] + dx, xyz[1] + dy, xyz[2] + dz


def plot_trajectories(
    file_list,
    legend_labels,
    output_path=None,
    show=True,
    dpi=300,
    fig_width=10.0,
    fig_height=6.0,
    zlim_min=0.0,
    zlim_max=130.0,
    box_aspect_z_span=250.0,
    elev=45.0,
    azim=-55.0,
):
    assert len(file_list) == len(legend_labels), "轨迹数量和图例标签数量不一致！"
    assert len(file_list) == 3, "本脚本固定为 3 条轨迹：GT、ElevPnP、B-spline"

    trajectories = []
    for fp in file_list:
        x, y, z = load_trajectory(fp)
        trajectories.append((x, y, z))

    # 真值保持绝对坐标；其余轨迹平移，使起点与真值起点一致（便于对比形状与漂移）
    gt_xyz = trajectories[0]
    for i in range(1, len(trajectories)):
        trajectories[i] = align_trajectories(gt_xyz, trajectories[i])

    all_x, all_y, all_z = [], [], []
    for x, y, z in trajectories:
        all_x.extend(x)
        all_y.extend(y)
        all_z.extend(z)

    # 与 plot_3d_traj.py 相同的 RGB 配色；三条对应 GT、Elev-PnP、(原 Proposed) 绿色
    custom_colors = [
        (0.5, 0.5, 0.5),  # Ground truth
        (0.2, 0.3, 0.8),  # Elev-PnP
        (0.9, 0.5, 0.1),  # B-spline（同参考中 Ours / Proposed）
    ]

    fig = plt.figure(figsize=(fig_width, fig_height))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_proj_type("ortho")

    for idx, (x, y, z) in enumerate(trajectories):
        linestyle = "--" if idx == 0 else "-"
        ax.plot(
            x,
            y,
            z,
            color=custom_colors[idx],
            linestyle=linestyle,
            label=legend_labels[idx],
            linewidth=3.0,
        )

    min_x, max_x = min(all_x) - 10, max(all_x) + 10
    min_y, max_y = min(all_y) - 20, max(all_y) + 10
    min_z, max_z = zlim_min, zlim_max

    ax.set_xlim(min_x, max_x)
    ax.set_ylim(min_y, max_y)
    ax.set_zlim(min_z, max_z)

    # 与参考一致的盒子比例（Z 方向用固定跨度使立体感一致）
    if hasattr(ax, "set_box_aspect"):
        ax.set_box_aspect(
            [
                (max_x - min_x),
                (max_y - min_y),
                box_aspect_z_span,
            ]
        )
    else:
        # 老版本 matplotlib 的 Axes3D 可能没有 set_box_aspect
        # 这种情况下先正常画图（避免直接崩溃）
        pass

    ax.set_xlabel("UTM X (m)", fontsize=16, labelpad=20)
    ax.set_ylabel("UTM Y (m)", fontsize=16, labelpad=20)
    # Z 轴标签与刻度容易挤在一起：把 labelpad 调大留出空间
    ax.set_zlabel("Z (m)", fontsize=16, labelpad=12)

    # 减少刻度拥挤：降低刻度字号，并给一点 pad
    ax.tick_params(axis="both", labelsize=16, direction="in", pad=6)
    ax.tick_params(axis="z", labelsize=16, direction="in", pad=6)

    # Y 刻度过密会和 X 刻度在投影位置重叠：改为更稀疏的 3 个主刻度
    yticks = np.linspace(min(all_y), max(all_y), 3)
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{int(y)}" for y in yticks])

    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
        axis._axinfo["tick"]["inward_factor"] = 0.0
        axis._axinfo["tick"]["outward_factor"] = 0.25
        axis._axinfo["tick"]["size"] = 8
        # 注意：不同 matplotlib/mplot3d 版本对 tick linewidth 的数据结构要求不同。
        # 我们这里不显式设置 linewidth，避免触发绘制时的类型不兼容错误。

    # 同理：X 刻度数量适当减少，Z 刻度也稍微减少，避免在视角下挤在一起
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
    ax.zaxis.set_major_locator(ticker.MaxNLocator(nbins=3))

    ax.xaxis.pane.set_facecolor((1, 1, 1, 1))
    ax.yaxis.pane.set_facecolor((1, 1, 1, 1))
    ax.zaxis.pane.set_facecolor((1, 1, 1, 1))
    ax.xaxis.pane.set_edgecolor("w")
    ax.yaxis.pane.set_edgecolor("w")
    ax.zaxis.pane.set_edgecolor("w")

    ax.legend(
        fontsize=16,
        loc="lower center",
        bbox_to_anchor=(0.6, 0.2),
        edgecolor="black",
    )

    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    ax.view_init(elev=elev, azim=azim)
    # 轻微压缩画布留白，同时避免 3D 标签被裁切
    fig.subplots_adjust(left=0.03, right=0.95, bottom=0.03, top=0.97)

    if output_path is not None:
        out_dir = os.path.dirname(output_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        # plt.savefig(output_path, dpi=dpi, bbox_inches="tight", pad_inches=0.2)
        plt.savefig(
            output_path,
            dpi=dpi,
            bbox_inches="tight",
            pad_inches=0.06,
            bbox_extra_artists=[ax.zaxis.label],
        )
  
        print(f"✅ 三维轨迹图已保存至：{output_path}")

    if show:
        plt.show()
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="GT / ElevPnP / B-spline 三维轨迹（风格同 plot_3d_traj.py）"
    )
    parser.add_argument(
        "--gt_file",
        default="/home/lty/paper/results/052410/traj0603(3d)/gt(3d)_minus8.txt",
        help="真值轨迹",
    )
    parser.add_argument(
        "--raw_file",
        default="/home/lty/paper/results/052410/traj0603(3d)/elevpnp(3d).txt",
        help="ElevPnP 原始轨迹",
    )
    parser.add_argument(
        "--smooth_file",
        default="/home/lty/code_my/ch4-Bspline/outputs/052410_v1/elevpnp(3d)_bspline_s0.06_k2.txt",
        help="B 样条平滑轨迹",
    )
    parser.add_argument(
        "--output",
        default="/home/lty/code_my/ch4-Bspline/outputs/052410_v1/trajectory_compare_3d.svg",
        help="输出图像路径（推荐 .svg / .png）",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="不弹出 matplotlib 窗口（仅保存）",
    )
    parser.add_argument("--dpi", type=int, default=300, help="保存分辨率")
    parser.add_argument(
        "--figsize",
        nargs=2,
        type=float,
        default=[10.0, 10.0],
        metavar=("WIDTH", "HEIGHT"),
        help="画布尺寸（英寸），例如 12 6 可导出长方形",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="仅显示窗口，不保存文件",
    )
    parser.add_argument(
        "--zlim",
        nargs=2,
        type=float,
        default=[60.0, 130.0],
        metavar=("MIN", "MAX"),
        help="Z 轴范围（与 plot_3d_traj.py 默认 0 160 一致，可按数据修改）",
    )
    parser.add_argument(
        "--box_aspect_z",
        type=float,
        default=250.0,
        help="set_box_aspect 第三维跨度（参考脚本为 250）",
    )
    parser.add_argument("--elev", type=float, default=45.0, help="视角 elev")
    parser.add_argument("--azim", type=float, default=-55.0, help="视角 azim")
    parser.add_argument(
        "--labels",
        nargs=3,
        default=["GroundTruth", "DSM-PnP", "Ours"],
        help="三条轨迹图例",
    )
    args = parser.parse_args()

    plot_trajectories(
        [args.gt_file, args.raw_file, args.smooth_file],
        list(args.labels),
        output_path=None if args.no_save else args.output,
        show=not args.no_show,
        dpi=args.dpi,
        fig_width=args.figsize[0],
        fig_height=args.figsize[1],
        zlim_min=args.zlim[0],
        zlim_max=args.zlim[1],
        box_aspect_z_span=args.box_aspect_z,
        elev=args.elev,
        azim=args.azim,
    )


if __name__ == "__main__":
    main()
