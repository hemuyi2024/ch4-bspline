import argparse
import os
from math import sqrt

import numpy as np
from scipy.interpolate import splprep, splev


def load_xyz_file(file_path: str):
    """读取 txt 文件中的三维坐标，格式：x y z"""
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 3:
                continue
            x, y, z = map(float, parts)
            data.append((x, y, z))
    return data


def save_xyz_file(file_path: str, points: np.ndarray):
    """保存三维坐标到 txt，格式：x y z"""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        for x, y, z in points:
            f.write(f"{x:.8f} {y:.8f} {z:.8f}\n")


def cumulative_arc_length(points: np.ndarray) -> np.ndarray:
    """返回归一化弧长参数 u in [0, 1]"""
    if len(points) <= 1:
        return np.array([0.0], dtype=np.float64)
    d = np.linalg.norm(points[1:] - points[:-1], axis=1)
    u = np.concatenate([[0.0], np.cumsum(d).astype(np.float64)])
    if u[-1] <= 1e-12:
        return np.linspace(0.0, 1.0, len(points), dtype=np.float64)
    return u / u[-1]


def ensure_strictly_increasing(u: np.ndarray) -> np.ndarray:
    """修正重复参数，确保单调递增"""
    u = np.asarray(u, dtype=np.float64).copy()
    eps = 1e-12
    for i in range(1, len(u)):
        if u[i] <= u[i - 1]:
            u[i] = u[i - 1] + eps
    if len(u) >= 2:
        if u[-1] - u[0] <= 1e-15:
            return np.linspace(0.0, 1.0, len(u), dtype=np.float64)
        u = (u - u[0]) / (u[-1] - u[0])
    return u


def compute_errors(gt, pred):
    """
    计算单条预测轨迹和真值轨迹的误差
    返回误差列表 results，每项为：
    (index, ex, ey, ez, dist_3d, flight_dist)
    """
    if len(gt) != len(pred):
        raise ValueError("预测轨迹与真值轨迹长度不一致！")

    results = []
    flight_dist_accum = 0.0
    last_gt_x, last_gt_y, last_gt_z = gt[0]

    for i, ((x_gt, y_gt, z_gt), (x_p, y_p, z_p)) in enumerate(zip(gt, pred)):
        ex = x_p - x_gt
        ey = y_p - y_gt
        ez = z_p - z_gt
        dist_3d = sqrt(ex * ex + ey * ey + ez * ez)

        if i == 0:
            flight_dist_accum = 0.0
        else:
            dx = x_gt - last_gt_x
            dy = y_gt - last_gt_y
            dz = z_gt - last_gt_z
            d = sqrt(dx * dx + dy * dy + dz * dz)
            flight_dist_accum += d

        last_gt_x, last_gt_y, last_gt_z = x_gt, y_gt, z_gt
        results.append((i, ex, ey, ez, dist_3d, flight_dist_accum))

    return results


def save_error_file(output_path: str, results):
    """保存结果到 txt 文件"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("Index Ex Ey Ez Dist3D FlightDist\n")
        for (idx, ex, ey, ez, dist_3d, fd) in results:
            f.write(f"{idx} {ex:.4f} {ey:.4f} {ez:.4f} {dist_3d:.4f} {fd:.4f}\n")


def fit_bspline_smooth(
    points: np.ndarray,
    u: np.ndarray,
    s: float,
    n_out: int,
    k: int,
    normalize: bool = True,
):
    """
    使用三维 B 样条对轨迹进行平滑拟合。
    points: shape (N,3)
    u: shape (N,), 单调递增/归一化到[0,1]
    """
    pts = points.astype(np.float64, copy=False)

    if normalize:
        center = pts.mean(axis=0)
        pts_centered = pts - center
        scale = float(np.max(np.linalg.norm(pts_centered, axis=1)))
        if scale <= 1e-12:
            scale = 1.0
        pts_fit = pts_centered / scale
    else:
        center = np.zeros(3, dtype=np.float64)
        scale = 1.0
        pts_fit = pts

    x, y, z = pts_fit[:, 0], pts_fit[:, 1], pts_fit[:, 2]
    k = min(k, len(points) - 1)
    k = max(1, k)

    tck, _ = splprep([x, y, z], u=u, s=float(s), k=k)

    if int(n_out) == len(u):
        u_out = np.asarray(u, dtype=np.float64)
    else:
        u_out = np.linspace(float(u[0]), float(u[-1]), int(n_out), dtype=np.float64)
    out = np.array(splev(u_out, tck), dtype=np.float64).T
    out = out * scale + center
    return out


def parse_s_candidates(s_candidates: str):
    vals = []
    for part in s_candidates.split(","):
        part = part.strip()
        if not part:
            continue
        vals.append(float(part))
    if not vals:
        raise ValueError("s_candidates 解析失败：未提供有效候选值")
    return vals


def main():
    parser = argparse.ArgumentParser(description="Pure B-spline smooth trajectory (3D).")
    parser.add_argument("--pred_file", required=True, type=str, help="预测轨迹文件 (x y z)")
    parser.add_argument("--gt_file", default=None, type=str, help="真值轨迹文件 (x y z)，可选")
    parser.add_argument("--output_dir", default=None, type=str, help="输出目录，默认使用脚本目录下 outputs/052410_v0/")

    parser.add_argument("--s", default=0.01, type=float, help="smoothing factor（归一化后坐标尺度下）")
    parser.add_argument(
        "--auto_tune",
        action="store_true",
        help="自动搜索 s 候选并选择与 gt 平均 3D 距离最小（需要 --gt_file）",
    )
    parser.add_argument(
        "--s_candidates",
        default="0,1e-8,1e-7,1e-6,1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1,3e-1,1.0",
        type=str,
        help="auto_tune 时 s 候选（逗号分隔；支持科学计数）",
    )

    parser.add_argument("--param_mode", default="arc", choices=["arc", "index"], help="样条参数化方式")
    parser.add_argument("--n_out", default=-1, type=int, help="输出点数；-1 表示与输入一致")
    parser.add_argument("--k", default=3, type=int, help="样条阶数 k（默认 3，会自动受 N 限制）")
    parser.add_argument("--no_normalize", action="store_true", help="关闭坐标归一化（不推荐）")
    parser.add_argument("--save_error", action="store_true", help="保存误差文件（需要 gt）")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = args.output_dir or os.path.join(base_dir, "outputs", "052410_v0")
    os.makedirs(output_dir, exist_ok=True)

    pred_points = np.array(load_xyz_file(args.pred_file), dtype=np.float64)
    if pred_points.ndim != 2 or pred_points.shape[1] != 3:
        raise ValueError(f"pred_file 格式不对: {args.pred_file}")
    n_in = pred_points.shape[0]
    if n_in < 2:
        raise ValueError("轨迹点数太少，至少需要 2 个点")

    if args.n_out is None or args.n_out < 0:
        n_out = n_in
    else:
        n_out = args.n_out

    gt_points = None
    if args.gt_file:
        gt_points = np.array(load_xyz_file(args.gt_file), dtype=np.float64)
        if gt_points.shape != pred_points.shape:
            raise ValueError(f"gt 与 pred 点数/维度不一致: gt{gt_points.shape} pred{pred_points.shape}")

    if args.param_mode == "index":
        u = np.linspace(0.0, 1.0, n_in, dtype=np.float64)
    else:
        u = cumulative_arc_length(pred_points)
        u = ensure_strictly_increasing(u)

    normalize = not args.no_normalize

    if args.auto_tune:
        if gt_points is None:
            raise ValueError("--auto_tune 需要同时提供 --gt_file")
        candidates = parse_s_candidates(args.s_candidates)
        best = None  # (err_mean, s, smoothed)
        for s_val in candidates:
            smoothed = fit_bspline_smooth(
                pred_points,
                u=u,
                s=float(s_val),
                n_out=n_out,
                k=args.k,
                normalize=normalize,
            )
            err_mean = float(np.mean(np.linalg.norm(smoothed - gt_points, axis=1)))
            if best is None or err_mean < best[0]:
                best = (err_mean, float(s_val), smoothed)
        assert best is not None
        best_err, best_s, best_smoothed = best
    else:
        best_s = float(args.s)
        best_smoothed = fit_bspline_smooth(
            pred_points,
            u=u,
            s=best_s,
            n_out=n_out,
            k=args.k,
            normalize=normalize,
        )
        best_err = None

    pred_base = os.path.splitext(os.path.basename(args.pred_file))[0]
    smoothed_name = f"{pred_base}_bspline_s{best_s:.6g}_k{args.k}.txt"
    output_path = os.path.join(output_dir, smoothed_name)
    save_xyz_file(output_path, best_smoothed)

    print(f"输入点数: {n_in}, 输出点数: {n_out}")
    print(f"B-spline: param_mode={args.param_mode}, k={args.k}, s={best_s}, normalize={normalize}")
    print(f"已保存平滑轨迹: {output_path}")

    if best_err is not None:
        print(f"auto_tune 最优平均 3D 距离: {best_err:.6f}")

    if gt_points is not None and args.save_error:
        results = compute_errors(gt_points.tolist(), best_smoothed.tolist())
        err_name = f"{pred_base}_bspline_error_s{best_s:.6g}.txt"
        err_path = os.path.join(output_dir, err_name)
        save_error_file(err_path, results)
        print(f"已保存误差文件: {err_path}")


if __name__ == "__main__":
    main()

