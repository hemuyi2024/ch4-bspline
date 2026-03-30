import argparse
import os

import numpy as np

# ============================================================
# 加载三维坐标
# ============================================================
def load_xyz(file_path):
    data = np.loadtxt(file_path)
    if data.ndim == 1:
        if data.shape[0] != 3:
            raise ValueError(f"文件格式错误（应为3列）: {file_path}")
        data = data.reshape(1, 3)
    if data.shape[1] != 3:
        raise ValueError(f"文件格式错误（应为N x 3）: {file_path}")
    return data  # shape (N,3)


# ============================================================
# TUM 标准误差计算：2D / 3D 欧式距离
# ============================================================
def compute_metrics(est, gt, use_3d=False):
    """
    est: (N,3)
    gt : (N,3)
    use_3d: False → 使用 (x,y)
             True  → 使用 (x,y,z)
    """
    if est.shape != gt.shape:
        raise ValueError(f"轨迹长度或维度不一致: est{est.shape}, gt{gt.shape}")

    if use_3d:
        diff = est - gt
        errors = np.linalg.norm(diff, axis=1)           # 欧式距离 √(dx² + dy² + dz²)
    else:
        diff_xy = est[:, :2] - gt[:, :2]
        errors = np.linalg.norm(diff_xy, axis=1)        # √(dx² + dy²)

    metrics = {
        "Max error":  np.max(errors),
        "Min error":  np.min(errors),
        "Mean error": np.mean(errors),
        "Median error": np.median(errors),
        "RMSE":       np.sqrt(np.mean(errors ** 2)),
        "Std":        np.std(errors),
    }
    return metrics


def format_metrics_text(name, metrics_2d=None, metrics_3d=None):
    lines = []
    if metrics_2d is not None:
        lines.append("\n-------------------------------------")
        lines.append(f"{name} — 2D 误差 (x,y)")
        lines.append("-------------------------------------")
        for k, v in metrics_2d.items():
            lines.append(f"{k}: {v:.4f} m")

    if metrics_3d is not None:
        lines.append("\n-------------------------------------")
        lines.append(f"{name} — 3D 误差 (x,y,z)")
        lines.append("-------------------------------------")
        for k, v in metrics_3d.items():
            lines.append(f"{k}: {v:.4f} m")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="评估预测轨迹与真值轨迹的2D/3D误差指标。")
    parser.add_argument(
        "--gt_file",
        default="/home/lty/paper/results/052410/traj0603(3d)/gt(3d)_minus8.txt",
        help="真值轨迹文件 (N x 3)",
    )
    parser.add_argument(
        "--est_files",
        nargs="+",
        default=[
            "/home/lty/code_my/ch4-Bspline/outputs/052410_v0/keyframe_localization_bspline_s0.01_k3.txt",
            "/home/lty/code_my/ch4-Bspline/data/052410/keyframe_localization.txt",
        ],
        help="待评估预测轨迹文件列表 (N x 3)，空格分隔",
    )
    parser.add_argument(
        "--metric_mode",
        choices=["2d", "3d", "both"],
        default="3d",
        help="输出2D、3D或两者误差指标",
    )
    parser.add_argument(
        "--save_file",
        default="",
        help="可选：将评估结果保存到txt文件（默认仅打印）",
    )
    args = parser.parse_args()

    gt = load_xyz(args.gt_file)

    blocks = []
    for est_file in args.est_files:
        est = load_xyz(est_file)
        name = os.path.basename(est_file)
        m2 = compute_metrics(est, gt, use_3d=False) if args.metric_mode in ("2d", "both") else None
        m3 = compute_metrics(est, gt, use_3d=True) if args.metric_mode in ("3d", "both") else None
        blocks.append(format_metrics_text(name, m2, m3))

    output_text = "\n".join(blocks).lstrip("\n")
    print(output_text)

    if args.save_file:
        out_dir = os.path.dirname(args.save_file)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.save_file, "w", encoding="utf-8") as f:
            f.write(output_text + "\n")
        print(f"\n评估结果已保存到: {args.save_file}")


if __name__ == "__main__":
    main()
