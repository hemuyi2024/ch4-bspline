import argparse
import os
from math import sqrt
from typing import Dict, List, Tuple

import numpy as np
from scipy.interpolate import splprep, splrep, splev


def load_xyz_file(file_path: str):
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
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        for x, y, z in points:
            f.write(f"{x:.8f} {y:.8f} {z:.8f}\n")


def cumulative_arc_length(points: np.ndarray) -> np.ndarray:
    if len(points) <= 1:
        return np.array([0.0], dtype=np.float64)
    d = np.linalg.norm(points[1:] - points[:-1], axis=1)
    u = np.concatenate([[0.0], np.cumsum(d).astype(np.float64)])
    if u[-1] <= 1e-12:
        return np.linspace(0.0, 1.0, len(points), dtype=np.float64)
    return u / u[-1]


def ensure_strictly_increasing(u: np.ndarray) -> np.ndarray:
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
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("Index Ex Ey Ez Dist3D FlightDist\n")
        for (idx, ex, ey, ez, dist_3d, fd) in results:
            f.write(f"{idx} {ex:.4f} {ey:.4f} {ez:.4f} {dist_3d:.4f} {fd:.4f}\n")


def load_pnp_stats_file(path: str) -> List[Dict[str, float]]:
    stats: List[Dict[str, float]] = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            s = line.strip()
            if not s:
                continue
            parts = s.split()
            if i == 0 and parts and parts[0] == "img_uav":
                continue
            if len(parts) < 7:
                continue
            stats.append(
                {
                    "pnp_inliers": float(parts[4]),
                    "reproj_error_px": float(parts[5]),
                    "pnp_success": float(parts[6]),
                }
            )
    if not stats:
        raise ValueError(f"未读取到有效统计数据: {path}")
    return stats


def robust_norm(v: np.ndarray) -> np.ndarray:
    q05 = np.percentile(v, 5.0)
    q95 = np.percentile(v, 95.0)
    span = max(q95 - q05, 1e-12)
    out = (v - q05) / span
    return np.clip(out, 0.0, 1.0)


def build_confidence_weights(
    stats: List[Dict[str, float]],
    pred_points: np.ndarray,
    alpha_inliers: float = 0.7,
    alpha_error: float = 0.3,
    min_weight: float = 0.1,
    max_weight: float = 5.0,
    confidence_power: float = 2.0,
    z_jump_weight_scale: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    基于 PnP 质量 + Z 轴跳变，构建加权拟合权重。
    返回: (weights, z_jump_score)
    """
    pnp_inliers = np.array([x["pnp_inliers"] for x in stats], dtype=np.float64)
    reproj_error = np.array([x["reproj_error_px"] for x in stats], dtype=np.float64)
    pnp_success = np.array([x["pnp_success"] for x in stats], dtype=np.float64)

    inlier_score = robust_norm(pnp_inliers)
    error_score = 1.0 - robust_norm(reproj_error)
    conf = alpha_inliers * inlier_score + alpha_error * error_score
    conf = np.clip(conf, 0.0, 1.0)
    conf = conf ** max(float(confidence_power), 1e-6)
    conf = np.where(pnp_success > 0.5, conf, 0.0)

    w = min_weight + conf * (max_weight - min_weight)
    w = np.clip(w, min_weight, max_weight)

    # Z轴变化通常较小：若单帧z跳变量明显异常，降低该帧权重。
    dz = np.zeros(len(pred_points), dtype=np.float64)
    if len(pred_points) >= 2:
        dz[1:] = np.abs(pred_points[1:, 2] - pred_points[:-1, 2])
    z_jump_score = robust_norm(dz)
    z_penalty = 1.0 - np.clip(z_jump_weight_scale, 0.0, 1.0) * z_jump_score
    z_penalty = np.clip(z_penalty, 0.2, 1.0)
    w = np.clip(w * z_penalty, min_weight, max_weight)
    return w, z_jump_score


def robust_bspline_outlier_correction(
    points: np.ndarray,
    warmup: int = 10,
    hist_window: int = 30,
    abs_thresh_xy: float = 8.0,
    abs_thresh_z: float = 1.2,
    rel_factor_xy: float = 3.0,
    rel_factor_z: float = 3.0,
    k_pred: int = 3,
    z_pull_ratio: float = 0.2,
    z_mean_window: int = 10,
    z_mean_max_dev: float = 0.8,
    z_mean_blend: float = 0.6,
    xy_toward_pred: float = 0.0,
):
    """
    基于历史B样条预测做逐帧预测-校正:
    - XY 与 Z 分别判定阈值
    - XY 异常时沿 pred→观测 方向回拉；xy_toward_pred∈[0,1] 在「距 pred 为 thr_xy」与「完全拉到 pred」之间插值
    - Z 异常时优先强约束回拉（减少高度突跳）
    - 额外引入历史Z均值约束，抑制慢漂移基础上的突刺
    """
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n < 2:
        return (
            pts.copy(),
            np.zeros(n, dtype=bool),
            np.zeros(n, dtype=bool),
            np.zeros(n, dtype=np.float64),
            np.zeros(n, dtype=np.float64),
            np.zeros(n, dtype=np.float64),
            np.zeros(n, dtype=np.float64),
            np.zeros(n, dtype=bool),
        )

    corrected = []
    is_outlier = np.zeros(n, dtype=bool)
    is_xy_outlier = np.zeros(n, dtype=bool)
    is_z_outlier = np.zeros(n, dtype=bool)
    dev3d = np.zeros(n, dtype=np.float64)
    devz = np.zeros(n, dtype=np.float64)
    thr3d = np.zeros(n, dtype=np.float64)
    thrz = np.zeros(n, dtype=np.float64)

    for i in range(n):
        p = pts[i]
        if i < max(2, warmup):
            corrected.append(p)
            thr3d[i] = abs_thresh_xy
            thrz[i] = abs_thresh_z
            continue

        hist = np.asarray(corrected, dtype=np.float64)
        if hist_window > 0 and len(hist) > hist_window:
            hist = hist[-hist_window:]
        m = len(hist)
        t = np.arange(m, dtype=np.float64)
        k_use = min(max(1, int(k_pred)), m - 1)
        s_hist = max(1e-8, 0.15 * m)

        tck_x = splrep(t, hist[:, 0], s=s_hist, k=k_use)
        tck_y = splrep(t, hist[:, 1], s=s_hist, k=k_use)
        tck_z = splrep(t, hist[:, 2], s=s_hist, k=k_use)
        pred = np.array(
            [
                float(splev(t[-1], tck_x)),
                float(splev(t[-1], tck_y)),
                float(splev(t[-1], tck_z)),
            ],
            dtype=np.float64,
        )

        if m >= 3:
            vel = hist[1:] - hist[:-1]
            local_xy = np.linalg.norm(vel[:, :2], axis=1)
            local_z = np.abs(vel[:, 2])
            scale_xy = float(np.median(local_xy[-min(len(local_xy), 10) :]))
            scale_z = float(np.median(local_z[-min(len(local_z), 10) :]))
        else:
            scale_xy = 0.0
            scale_z = 0.0

        thr_xy = max(float(abs_thresh_xy), float(rel_factor_xy) * max(scale_xy, 1e-6))
        thr_z = max(float(abs_thresh_z), float(rel_factor_z) * max(scale_z, 1e-6))
        thr3d[i] = thr_xy
        thrz[i] = thr_z

        diff = p - pred
        dxy = float(np.linalg.norm(diff[:2]))
        dz = float(abs(diff[2]))
        d3 = float(np.linalg.norm(diff))
        dev3d[i] = d3
        devz[i] = dz

        flag_xy = dxy > thr_xy
        flag_z = dz > thr_z
        is_xy_outlier[i] = flag_xy
        is_z_outlier[i] = flag_z
        if not (flag_xy or flag_z):
            corrected.append(p)
            continue

        is_outlier[i] = True
        corrected_p = p.copy()

        if flag_xy:
            norm_xy = max(dxy, 1e-12)
            b = float(np.clip(xy_toward_pred, 0.0, 1.0))
            # b=0: 距 pred 为 thr_xy（原逻辑）；b=1: XY 完全取 pred
            r_xy = thr_xy * (1.0 - b)
            corrected_p[0:2] = pred[0:2] + (diff[0:2] / norm_xy) * r_xy

        if flag_z:
            # Z轴更保守：强制压到阈值内，并继续朝预测值回拉。
            sign = 1.0 if diff[2] >= 0 else -1.0
            z_clip = pred[2] + sign * thr_z
            z_corr = (1.0 - z_pull_ratio) * z_clip + z_pull_ratio * pred[2]

            # 历史Z均值约束：若偏离历史均值过大，再向均值回拉。
            z_w = max(1, int(z_mean_window))
            z_hist = hist[-z_w:, 2]
            z_mean = float(np.mean(z_hist))
            z_dev = z_corr - z_mean
            if abs(z_dev) > float(z_mean_max_dev):
                z_target = z_mean + np.sign(z_dev) * float(z_mean_max_dev)
                b = float(np.clip(z_mean_blend, 0.0, 1.0))
                z_corr = (1.0 - b) * z_corr + b * z_target
            corrected_p[2] = z_corr

        corrected.append(corrected_p)

    return (
        np.asarray(corrected, dtype=np.float64),
        is_outlier,
        is_z_outlier,
        dev3d,
        devz,
        thr3d,
        thrz,
        is_xy_outlier,
    )


def denoise_low_confidence_points(
    points: np.ndarray,
    weights: np.ndarray,
    low_conf_percentile: float = 35.0,
    denoise_strength_xy: float = 0.6,
    denoise_strength_z: float = 0.85,
) -> np.ndarray:
    """
    低置信度点向邻域趋势靠拢；Z轴使用更强约束。
    """
    pts = np.asarray(points, dtype=np.float64).copy()
    w = np.asarray(weights, dtype=np.float64)
    if len(pts) < 3:
        return pts

    sx = float(np.clip(denoise_strength_xy, 0.0, 1.0))
    sz = float(np.clip(denoise_strength_z, 0.0, 1.0))
    thr = float(np.percentile(w, low_conf_percentile))
    low_mask = w <= thr

    for i in range(1, len(pts) - 1):
        if not low_mask[i]:
            continue
        trend = 0.5 * (pts[i - 1] + pts[i + 1])
        pts[i, 0] = (1.0 - sx) * pts[i, 0] + sx * trend[0]
        pts[i, 1] = (1.0 - sx) * pts[i, 1] + sx * trend[1]
        pts[i, 2] = (1.0 - sz) * pts[i, 2] + sz * trend[2]
    return pts


def soften_xy_at_z_suppressed_points(
    points: np.ndarray,
    z_suppressed_mask: np.ndarray,
    xy_soften_strength: float = 0.45,
    neighbor_window: int = 2,
) -> np.ndarray:
    """
    对“Z被强约束”的点，单独做XY保形修正，降低局部折线感。
    仅调整XY，不改Z。
    """
    pts = np.asarray(points, dtype=np.float64).copy()
    mask = np.asarray(z_suppressed_mask, dtype=bool)
    if len(pts) < 3 or len(mask) != len(pts):
        return pts

    s = float(np.clip(xy_soften_strength, 0.0, 1.0))
    w = max(1, int(neighbor_window))
    n = len(pts)
    for i in range(1, n - 1):
        if not mask[i]:
            continue
        l = max(0, i - w)
        r = min(n, i + w + 1)
        if r - l < 3:
            continue
        # 邻域趋势：用端点连线近似局部主方向，减少拐折。
        p0 = pts[l]
        p1 = pts[r - 1]
        t = (i - l) / max((r - 1 - l), 1)
        trend_xy = (1.0 - t) * p0[:2] + t * p1[:2]
        pts[i, 0] = (1.0 - s) * pts[i, 0] + s * trend_xy[0]
        pts[i, 1] = (1.0 - s) * pts[i, 1] + s * trend_xy[1]
    return pts


def suppress_z_jumps_post(
    smoothed: np.ndarray,
    max_dz: float = 0.8,
    relax: float = 0.2,
    z_mean_window: int = 10,
    z_mean_max_dev: float = 0.8,
    z_mean_blend: float = 0.4,
) -> Tuple[np.ndarray, int]:
    """
    后处理抑制Z轴跳变:
    1) 相邻帧|dz|超过阈值时裁剪并轻微回拉
    2) 再施加历史Z均值约束，避免长尾跳变
    """
    pts = np.asarray(smoothed, dtype=np.float64).copy()
    if len(pts) < 2:
        return pts, 0

    count = 0
    r = float(np.clip(relax, 0.0, 1.0))
    for i in range(1, len(pts)):
        dz = pts[i, 2] - pts[i - 1, 2]
        if abs(dz) <= max_dz:
            continue
        count += 1
        sign = 1.0 if dz >= 0 else -1.0
        z_clip = pts[i - 1, 2] + sign * max_dz
        z_new = (1.0 - r) * z_clip + r * pts[i - 1, 2]

        z_w = max(1, int(z_mean_window))
        z0 = max(0, i - z_w)
        z_hist = pts[z0:i, 2]
        if len(z_hist) > 0:
            z_mean = float(np.mean(z_hist))
            z_dev = z_new - z_mean
            if abs(z_dev) > float(z_mean_max_dev):
                z_target = z_mean + np.sign(z_dev) * float(z_mean_max_dev)
                b = float(np.clip(z_mean_blend, 0.0, 1.0))
                z_new = (1.0 - b) * z_new + b * z_target
        pts[i, 2] = z_new
    return pts, count


def fit_bspline_smooth_weighted(
    points: np.ndarray,
    u: np.ndarray,
    w: np.ndarray,
    s: float,
    n_out: int,
    k: int,
    normalize: bool = True,
):
    pts = points.astype(np.float64, copy=False)
    weights = np.asarray(w, dtype=np.float64)
    if len(weights) != len(pts):
        raise ValueError("weights 与 points 长度不一致")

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
    k = max(1, min(int(k), len(pts) - 1))
    tck, _ = splprep([x, y, z], u=u, w=weights, s=float(s), k=k)

    if int(n_out) == len(u):
        u_out = np.asarray(u, dtype=np.float64)
    else:
        u_out = np.linspace(float(u[0]), float(u[-1]), int(n_out), dtype=np.float64)
    out = np.array(splev(u_out, tck), dtype=np.float64).T
    return out * scale + center


def parse_s_candidates(s_candidates: str):
    vals = []
    for part in s_candidates.split(","):
        part = part.strip()
        if part:
            vals.append(float(part))
    if not vals:
        raise ValueError("s_candidates 解析失败：未提供有效候选值")
    return vals


def trajectory_smoothness_cost(points: np.ndarray) -> float:
    """
    使用二阶差分衡量轨迹抖动，越小越平滑。
    """
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 3:
        return 0.0
    d2 = pts[2:] - 2.0 * pts[1:-1] + pts[:-2]
    c = np.linalg.norm(d2, axis=1)
    return float(np.mean(c))


def save_weights_file(path: str, weights: np.ndarray, z_jump_score: np.ndarray, stats: List[Dict[str, float]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("Index PnPInliers ReprojErrorPx PnPSuccess ZJumpScore Weight\n")
        for i, (w, z, s) in enumerate(zip(weights, z_jump_score, stats)):
            f.write(
                f"{i} {s['pnp_inliers']:.0f} {s['reproj_error_px']:.6f} "
                f"{int(s['pnp_success'])} {z:.6f} {w:.6f}\n"
            )


def save_weights_file_uniform(path: str, weights: np.ndarray) -> None:
    """无 PnP 时仅记录样条拟合用等权重。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("Index Weight\n")
        for i, w in enumerate(weights):
            f.write(f"{i} {float(w):.6f}\n")


def _anomaly_where(is_xy: bool, is_z: bool) -> str:
    if not is_xy and not is_z:
        return "-"
    if is_xy and is_z:
        return "XY+Z"
    return "XY" if is_xy else "Z"


def save_outlier_report(
    path: str,
    original_xyz: np.ndarray,
    corrected_xyz: np.ndarray,
    is_outlier,
    is_xy_outlier,
    is_z_outlier,
    dev3d,
    devz,
    thr3d,
    thrz,
):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(
            "Index X Y Z Xc Yc Zc AnomalyWhere IsOutlier IsXYOutlier IsZOutlier "
            "Dev3D ThrXY DevZ ThrZ\n"
        )
        for i in range(len(is_outlier)):
            x, y, z = float(original_xyz[i, 0]), float(original_xyz[i, 1]), float(original_xyz[i, 2])
            xc, yc, zc = (
                float(corrected_xyz[i, 0]),
                float(corrected_xyz[i, 1]),
                float(corrected_xyz[i, 2]),
            )
            ix = bool(is_xy_outlier[i])
            iz = bool(is_z_outlier[i])
            where = _anomaly_where(ix, iz) if bool(is_outlier[i]) else "-"
            f.write(
                f"{i} {x:.8f} {y:.8f} {z:.8f} {xc:.8f} {yc:.8f} {zc:.8f} {where} "
                f"{int(bool(is_outlier[i]))} {int(ix)} {int(iz)} "
                f"{float(dev3d[i]):.4f} {float(thr3d[i]):.4f} "
                f"{float(devz[i]):.4f} {float(thrz[i]):.4f}\n"
            )


def main():
    parser = argparse.ArgumentParser(
        description="B-spline V3 (fix): 可选 PnP 置信度加权；不传 --stats_file 时仅异常检测 + 等权重样条"
    )
    parser.add_argument("--pred_file", required=True, type=str, help="预测轨迹文件 (x y z)")
    parser.add_argument(
        "--stats_file",
        default=None,
        type=str,
        help="PnP 统计文件；省略则不使用 PnP，样条为等权重，且不做过置信度去噪",
    )
    parser.add_argument("--gt_file", default=None, type=str, help="真值轨迹文件 (x y z)")
    parser.add_argument("--output_dir", default=None, type=str, help="输出目录，默认 outputs/052410_v3/")

    parser.add_argument("--s", default=0.01, type=float, help="样条平滑系数")
    parser.add_argument("--auto_tune", action="store_true", help="自动搜索最优 s（需要gt）")
    parser.add_argument(
        "--s_candidates",
        default="0,1e-8,1e-7,1e-6,1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1,3e-1,1.0",
        type=str,
    )
    parser.add_argument("--param_mode", default="arc", choices=["arc", "index"])
    parser.add_argument("--n_out", default=-1, type=int)
    parser.add_argument("--k", default=3, type=int)
    parser.add_argument(
        "--selection_mode",
        default="pareto_smooth",
        choices=["pareto_smooth", "weighted", "error_only"],
        help="auto_tune选参策略：误差约束下最平滑/加权和/仅误差",
    )
    parser.add_argument("--error_tolerance", default=0.05, type=float, help="pareto_smooth下允许误差退化比例")
    parser.add_argument("--smoothness_weight", default=0.6, type=float, help="weighted模式下平滑项权重")
    parser.add_argument("--no_normalize", action="store_true")
    parser.add_argument("--save_error", action="store_true")
    parser.add_argument("--save_weights", action="store_true")

    parser.add_argument("--alpha_inliers", default=0.7, type=float)
    parser.add_argument("--alpha_error", default=0.3, type=float)
    parser.add_argument("--min_weight", default=0.1, type=float)
    parser.add_argument("--max_weight", default=5.0, type=float)
    parser.add_argument("--confidence_power", default=2.0, type=float)
    parser.add_argument("--z_jump_weight_scale", default=0.35, type=float, help="Z跳变对权重的惩罚强度[0,1]")

    parser.add_argument("--outlier_filter", action="store_true", help="启用预测-校正异常值机制")
    parser.add_argument("--warmup", default=10, type=int)
    parser.add_argument("--hist_window", default=30, type=int)
    parser.add_argument("--abs_thresh_xy", default=8.0, type=float)
    parser.add_argument("--abs_thresh_z", default=1.2, type=float)
    parser.add_argument("--rel_factor_xy", default=3.0, type=float)
    parser.add_argument("--rel_factor_z", default=3.0, type=float)
    parser.add_argument("--k_pred", default=3, type=int)
    parser.add_argument(
        "--xy_toward_pred",
        default=0.0,
        type=float,
        help="XY异常时额外往 pred 拉的程度 [0,1]：0=仅收到 thr_xy（默认），1=XY 完全对齐 pred",
    )
    parser.add_argument("--z_pull_ratio", default=0.2, type=float, help="Z异常回拉系数，越小回拉越强")
    parser.add_argument("--z_mean_window", default=10, type=int, help="历史Z均值约束窗口长度")
    parser.add_argument("--z_mean_max_dev", default=0.8, type=float, help="相对历史Z均值的最大允许偏差")
    parser.add_argument("--z_mean_blend", default=0.6, type=float, help="历史Z均值约束融合强度[0,1]")
    parser.add_argument("--xy_soften_strength_on_z", default=0.45, type=float, help="Z受限点的XY保形修正强度[0,1]")
    parser.add_argument("--xy_soften_window", default=2, type=int, help="Z受限点XY修正邻域窗口")

    parser.add_argument("--low_conf_percentile", default=35.0, type=float)
    parser.add_argument("--denoise_strength_xy", default=0.6, type=float)
    parser.add_argument("--denoise_strength_z", default=0.85, type=float)

    parser.add_argument("--z_post_limit", default=0.8, type=float, help="平滑后相邻帧最大允许dz")
    parser.add_argument("--z_post_relax", default=0.2, type=float, help="z后处理回拉比例")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = args.output_dir or os.path.join(base_dir, "outputs", "052410_v3")
    os.makedirs(output_dir, exist_ok=True)

    pred_points = np.array(load_xyz_file(args.pred_file), dtype=np.float64)
    if pred_points.ndim != 2 or pred_points.shape[1] != 3:
        raise ValueError(f"pred_file 格式不对: {args.pred_file}")
    if len(pred_points) < 2:
        raise ValueError("轨迹点数太少，至少需要2个点")

    use_pnp = bool(args.stats_file)
    if use_pnp:
        stats = load_pnp_stats_file(args.stats_file)
        if len(stats) != len(pred_points):
            raise ValueError(f"stats 与 pred 长度不一致: stats={len(stats)}, pred={len(pred_points)}")
    else:
        stats = []

    gt_points = None
    if args.gt_file:
        gt_points = np.array(load_xyz_file(args.gt_file), dtype=np.float64)
        if gt_points.shape != pred_points.shape:
            raise ValueError(f"gt 与 pred 点数/维度不一致: gt{gt_points.shape} pred{pred_points.shape}")

    if use_pnp:
        alpha_sum = float(args.alpha_inliers + args.alpha_error)
        if alpha_sum <= 1e-12:
            raise ValueError("alpha_inliers + alpha_error 必须大于 0")
        alpha_inliers = float(args.alpha_inliers / alpha_sum)
        alpha_error = float(args.alpha_error / alpha_sum)
    else:
        alpha_inliers = 0.0
        alpha_error = 0.0

    working_points = pred_points.copy()
    outlier_pack = None
    if args.outlier_filter:
        outlier_pack = robust_bspline_outlier_correction(
            points=pred_points,
            warmup=int(args.warmup),
            hist_window=int(args.hist_window),
            abs_thresh_xy=float(args.abs_thresh_xy),
            abs_thresh_z=float(args.abs_thresh_z),
            rel_factor_xy=float(args.rel_factor_xy),
            rel_factor_z=float(args.rel_factor_z),
            k_pred=int(args.k_pred),
            z_pull_ratio=float(args.z_pull_ratio),
            z_mean_window=int(args.z_mean_window),
            z_mean_max_dev=float(args.z_mean_max_dev),
            z_mean_blend=float(args.z_mean_blend),
            xy_toward_pred=float(args.xy_toward_pred),
        )
        working_points = outlier_pack[0]
        z_suppressed_mask = outlier_pack[2]
        working_points = soften_xy_at_z_suppressed_points(
            points=working_points,
            z_suppressed_mask=z_suppressed_mask,
            xy_soften_strength=float(args.xy_soften_strength_on_z),
            neighbor_window=int(args.xy_soften_window),
        )

    if use_pnp:
        weights, z_jump_score = build_confidence_weights(
            stats=stats,
            pred_points=working_points,
            alpha_inliers=alpha_inliers,
            alpha_error=alpha_error,
            min_weight=float(args.min_weight),
            max_weight=float(args.max_weight),
            confidence_power=float(args.confidence_power),
            z_jump_weight_scale=float(args.z_jump_weight_scale),
        )
        working_points = denoise_low_confidence_points(
            points=working_points,
            weights=weights,
            low_conf_percentile=float(args.low_conf_percentile),
            denoise_strength_xy=float(args.denoise_strength_xy),
            denoise_strength_z=float(args.denoise_strength_z),
        )
    else:
        n_w = len(working_points)
        weights = np.ones(n_w, dtype=np.float64)
        z_jump_score = np.zeros(n_w, dtype=np.float64)

    n_in = len(working_points)
    n_out = n_in if args.n_out is None or args.n_out < 0 else int(args.n_out)
    if args.param_mode == "index":
        u = np.linspace(0.0, 1.0, n_in, dtype=np.float64)
    else:
        u = ensure_strictly_increasing(cumulative_arc_length(working_points))

    normalize = not args.no_normalize
    if args.auto_tune:
        if gt_points is None:
            raise ValueError("--auto_tune 需要 --gt_file")
        candidates = parse_s_candidates(args.s_candidates)
        all_trials = []  # (err, smooth_cost, metric, s, smoothed)
        for s_val in candidates:
            smoothed = fit_bspline_smooth_weighted(
                points=working_points,
                u=u,
                w=weights,
                s=float(s_val),
                n_out=n_out,
                k=int(args.k),
                normalize=normalize,
            )
            smoothed, _ = suppress_z_jumps_post(
                smoothed=smoothed,
                max_dz=float(args.z_post_limit),
                relax=float(args.z_post_relax),
                z_mean_window=int(args.z_mean_window),
                z_mean_max_dev=float(args.z_mean_max_dev),
                z_mean_blend=float(args.z_mean_blend),
            )
            err = float(np.mean(np.linalg.norm(smoothed - gt_points, axis=1)))
            smooth_cost = trajectory_smoothness_cost(smoothed)
            metric = err + float(args.smoothness_weight) * smooth_cost
            all_trials.append((err, smooth_cost, metric, float(s_val), smoothed))

        if args.selection_mode == "error_only":
            selected = min(all_trials, key=lambda x: x[0])
        elif args.selection_mode == "weighted":
            selected = min(all_trials, key=lambda x: x[2])
        else:
            min_err = min(x[0] for x in all_trials)
            err_limit = min_err * (1.0 + max(0.0, float(args.error_tolerance)))
            feasible = [x for x in all_trials if x[0] <= err_limit]
            if not feasible:
                feasible = all_trials
            selected = min(feasible, key=lambda x: (x[1], x[0]))

        best_err, best_s, best_smoothed = selected[0], selected[3], selected[4]
    else:
        best_s = float(args.s)
        best_smoothed = fit_bspline_smooth_weighted(
            points=working_points,
            u=u,
            w=weights,
            s=best_s,
            n_out=n_out,
            k=int(args.k),
            normalize=normalize,
        )
        best_smoothed, z_post_fix_count = suppress_z_jumps_post(
            smoothed=best_smoothed,
            max_dz=float(args.z_post_limit),
            relax=float(args.z_post_relax),
            z_mean_window=int(args.z_mean_window),
            z_mean_max_dev=float(args.z_mean_max_dev),
            z_mean_blend=float(args.z_mean_blend),
        )
        best_err = None

    pred_base = os.path.splitext(os.path.basename(args.pred_file))[0]
    out_tag = "weighted" if use_pnp else "nopnp"
    output_path = os.path.join(
        output_dir, f"{pred_base}_bspline_v3_fix_{out_tag}_s{best_s:.6g}_k{int(args.k)}.txt"
    )
    save_xyz_file(output_path, best_smoothed)

    print(f"输入点数: {len(pred_points)}, 输出点数: {n_out}")
    if use_pnp:
        print(
            f"V3参数: k={int(args.k)}, s={best_s}, param_mode={args.param_mode}, normalize={normalize}, "
            f"alpha_inliers={alpha_inliers:.3f}, alpha_error={alpha_error:.3f}"
        )
    else:
        print(
            f"V3参数: k={int(args.k)}, s={best_s}, param_mode={args.param_mode}, normalize={normalize}, "
            f"拟合权重=等权(无PnP)"
        )
    if args.auto_tune:
        print(
            f"选参策略: {args.selection_mode}, error_tolerance={float(args.error_tolerance):.3f}, "
            f"smoothness_weight={float(args.smoothness_weight):.3f}"
        )
    print(
        f"权重统计: min={weights.min():.4f}, max={weights.max():.4f}, "
        f"mean={weights.mean():.4f}, std={weights.std():.4f}"
    )
    print(
        f"Z约束: abs_thresh_z={float(args.abs_thresh_z):.3f}, rel_factor_z={float(args.rel_factor_z):.3f}, "
        f"z_post_limit={float(args.z_post_limit):.3f}, z_mean_window={int(args.z_mean_window)}, "
        f"z_mean_max_dev={float(args.z_mean_max_dev):.3f}, z_mean_blend={float(args.z_mean_blend):.3f}"
    )
    if args.outlier_filter:
        xtp = float(np.clip(float(args.xy_toward_pred), 0.0, 1.0))
        print(
            f"XY异常回拉: xy_toward_pred={xtp:.3f} (0=收到阈距 thr_xy, 1=XY 对齐 pred), "
            f"abs_thresh_xy={float(args.abs_thresh_xy):.3f}, rel_factor_xy={float(args.rel_factor_xy):.3f}"
        )
    print(
        f"Z受限点XY保形: strength={float(args.xy_soften_strength_on_z):.3f}, "
        f"window={int(args.xy_soften_window)}"
    )
    print(f"已保存平滑轨迹: {output_path}")

    if args.save_weights:
        if use_pnp:
            weights_path = os.path.join(output_dir, f"{pred_base}_v3_weights.txt")
            save_weights_file(weights_path, weights, z_jump_score, stats)
        else:
            weights_path = os.path.join(output_dir, f"{pred_base}_v3_fix_uniform_weights.txt")
            save_weights_file_uniform(weights_path, weights)
        print(f"已保存权重文件: {weights_path}")

    if outlier_pack is not None:
        corrected, is_outlier, is_z_outlier, dev3d, devz, thr3d, thrz, is_xy_outlier = outlier_pack
        report_path = os.path.join(output_dir, f"{pred_base}_v3_fix_outlier_report.txt")
        corrected_path = os.path.join(output_dir, f"{pred_base}_v3_fix_corrected.txt")
        save_outlier_report(
            report_path,
            pred_points,
            corrected,
            is_outlier,
            is_xy_outlier,
            is_z_outlier,
            dev3d,
            devz,
            thr3d,
            thrz,
        )
        save_xyz_file(corrected_path, corrected)
        n_outliers = int(np.sum(is_outlier))
        print(
            f"异常检测: outlier={n_outliers}/{len(is_outlier)}, "
            f"z_outlier={int(np.sum(is_z_outlier))}/{len(is_z_outlier)}"
        )
        if n_outliers > 0:
            print("异常点明细（原始 / 修正后坐标，异常维度相对历史B样条预测）:")
            for i in np.flatnonzero(is_outlier):
                x, y, z = pred_points[i]
                cx, cy, cz = corrected[i]
                where = _anomaly_where(bool(is_xy_outlier[i]), bool(is_z_outlier[i]))
                print(
                    f"  索引 {i}: 原始 ({x:.6f}, {y:.6f}, {z:.6f}) -> 修正 ({cx:.6f}, {cy:.6f}, {cz:.6f}), "
                    f"异常位置={where}, dxy阈值≈{thr3d[i]:.4f}, dz={devz[i]:.4f}/阈值≈{thrz[i]:.4f}, "
                    f"3D偏差={dev3d[i]:.4f}"
                )
        print(f"已保存异常报告: {report_path}")
        print(f"已保存预测-校正轨迹: {corrected_path}")

    if args.auto_tune and best_err is not None:
        print(f"auto_tune 最优平均3D距离: {best_err:.6f}")
    if gt_points is not None:
        mean_3d_error = float(np.mean(np.linalg.norm(best_smoothed - gt_points, axis=1)))
        print(f"平均3D误差: {mean_3d_error:.6f}")

    if gt_points is not None and args.save_error:
        results = compute_errors(gt_points.tolist(), best_smoothed.tolist())
        err_path = os.path.join(output_dir, f"{pred_base}_bspline_v3_fix_error_s{best_s:.6g}.txt")
        save_error_file(err_path, results)
        print(f"已保存误差文件: {err_path}")


if __name__ == "__main__":
    main()
