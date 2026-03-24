import argparse
import os
from math import sqrt
from typing import Dict, List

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
        if i > 0:
            dx = x_gt - last_gt_x
            dy = y_gt - last_gt_y
            dz = z_gt - last_gt_z
            flight_dist_accum += sqrt(dx * dx + dy * dy + dz * dz)
        last_gt_x, last_gt_y, last_gt_z = x_gt, y_gt, z_gt
        results.append((i, ex, ey, ez, dist_3d, flight_dist_accum))
    return results


def save_error_file(output_path: str, results):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("Index Ex Ey Ez Dist3D FlightDist\n")
        for (idx, ex, ey, ez, dist_3d, fd) in results:
            f.write(f"{idx} {ex:.4f} {ey:.4f} {ez:.4f} {dist_3d:.4f} {fd:.4f}\n")


def trajectory_smoothness_cost(points: np.ndarray) -> float:
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 3:
        return 0.0
    d2 = pts[2:] - 2.0 * pts[1:-1] + pts[:-2]
    return float(np.mean(np.linalg.norm(d2, axis=1)))


def robust_bspline_outlier_correction(
    points: np.ndarray,
    warmup: int = 10,
    hist_window: int = 40,
    abs_thresh: float = 8.0,
    rel_factor: float = 3.0,
    k_pred: int = 3,
):
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n < 2:
        return pts.copy(), np.zeros(n, dtype=bool), np.zeros(n), np.zeros(n)

    corrected = []
    is_outlier = np.zeros(n, dtype=bool)
    deviations = np.zeros(n, dtype=np.float64)
    thresholds = np.zeros(n, dtype=np.float64)

    for i in range(n):
        p = pts[i]
        if i < max(2, warmup):
            corrected.append(p)
            thresholds[i] = abs_thresh
            continue

        hist = np.asarray(corrected, dtype=np.float64)
        if hist_window > 0 and len(hist) > hist_window:
            hist = hist[-hist_window:]

        m = len(hist)
        t = np.arange(m, dtype=np.float64)
        k_use = min(max(1, int(k_pred)), m - 1)
        if m >= 3:
            v = np.linalg.norm(hist[1:] - hist[:-1], axis=1)
            local_scale = float(np.median(v[-min(len(v), 10) :]))
        else:
            local_scale = 0.0
        thr = max(float(abs_thresh), float(rel_factor) * max(local_scale, 1e-6))
        thresholds[i] = thr

        s_hist = max(1e-8, 0.2 * m)
        tck_x = splrep(t, hist[:, 0], s=s_hist, k=k_use)
        tck_y = splrep(t, hist[:, 1], s=s_hist, k=k_use)
        tck_z = splrep(t, hist[:, 2], s=s_hist, k=k_use)
        pred = np.array(
            [float(splev(t[-1], tck_x)), float(splev(t[-1], tck_y)), float(splev(t[-1], tck_z))],
            dtype=np.float64,
        )

        dev = float(np.linalg.norm(p - pred))
        deviations[i] = dev
        if dev > thr:
            is_outlier[i] = True
            direction = p - pred
            norm_dir = float(np.linalg.norm(direction))
            corrected_p = pred if norm_dir <= 1e-12 else pred + direction * (thr / norm_dir)
            corrected.append(corrected_p)
        else:
            corrected.append(p)

    return np.asarray(corrected, dtype=np.float64), is_outlier, deviations, thresholds


def save_outlier_report(output_path: str, is_outlier, deviations, thresholds):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("Index IsOutlier Deviation(m) Threshold(m)\n")
        for i, (flag, dev, thr) in enumerate(zip(is_outlier, deviations, thresholds)):
            f.write(f"{i} {int(bool(flag))} {float(dev):.4f} {float(thr):.4f}\n")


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


def build_confidence_weights(
    stats: List[Dict[str, float]],
    alpha_inliers: float,
    alpha_error: float,
    min_weight: float,
    max_weight: float,
    confidence_power: float,
) -> np.ndarray:
    pnp_inliers = np.array([x["pnp_inliers"] for x in stats], dtype=np.float64)
    reproj_error = np.array([x["reproj_error_px"] for x in stats], dtype=np.float64)
    pnp_success = np.array([x["pnp_success"] for x in stats], dtype=np.float64)

    def robust_norm(v: np.ndarray) -> np.ndarray:
        q05 = np.percentile(v, 5.0)
        q95 = np.percentile(v, 95.0)
        span = max(q95 - q05, 1e-12)
        return np.clip((v - q05) / span, 0.0, 1.0)

    inlier_score = robust_norm(pnp_inliers)
    error_score = 1.0 - robust_norm(reproj_error)
    conf = alpha_inliers * inlier_score + alpha_error * error_score
    conf = np.clip(conf, 0.0, 1.0) ** max(float(confidence_power), 1e-6)
    conf = np.where(pnp_success > 0.5, conf, 0.0)

    w = min_weight + conf * (max_weight - min_weight)
    return np.clip(w, min_weight, max_weight)


def denoise_low_confidence_points(
    points: np.ndarray,
    weights: np.ndarray,
    low_conf_percentile: float,
    denoise_strength: float,
) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).copy()
    if len(pts) < 3:
        return pts
    strength = float(np.clip(denoise_strength, 0.0, 1.0))
    thr = float(np.percentile(weights, low_conf_percentile))
    low_mask = weights <= thr
    for i in range(1, len(pts) - 1):
        if low_mask[i]:
            trend = 0.5 * (pts[i - 1] + pts[i + 1])
            pts[i] = (1.0 - strength) * pts[i] + strength * trend
    return pts


def fit_bspline_smooth(
    points: np.ndarray,
    u: np.ndarray,
    s: float,
    n_out: int,
    k: int,
    normalize: bool = True,
    weights: np.ndarray = None,
):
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
    k = max(1, min(int(k), len(points) - 1))

    if weights is None:
        tck, _ = splprep([x, y, z], u=u, s=float(s), k=k)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if len(w) != len(points):
            raise ValueError("weights 与 points 长度不一致")
        tck, _ = splprep([x, y, z], u=u, w=w, s=float(s), k=k)

    if int(n_out) == len(u):
        u_out = np.asarray(u, dtype=np.float64)
    else:
        u_out = np.linspace(float(u[0]), float(u[-1]), int(n_out), dtype=np.float64)
    out = np.array(splev(u_out, tck), dtype=np.float64).T
    return out * scale + center


def parse_float_list(csv: str) -> List[float]:
    vals = [float(x.strip()) for x in csv.split(",") if x.strip()]
    if not vals:
        raise ValueError("候选列表为空")
    return vals


def parse_int_list(csv: str) -> List[int]:
    vals = [int(float(x.strip())) for x in csv.split(",") if x.strip()]
    if not vals:
        raise ValueError("候选列表为空")
    return vals


def unique_sorted(vals):
    return sorted(set(vals))


def build_refined_s_candidates(best_s: float, radius_factors=(0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0), n_log=9):
    if best_s <= 0:
        return unique_sorted([0.0] + list(np.logspace(-8, -1, n_log).astype(float)))
    low = max(best_s * min(radius_factors), 1e-12)
    high = best_s * max(radius_factors)
    cands = [best_s * f for f in radius_factors]
    cands += list(np.logspace(np.log10(low), np.log10(high), n_log).astype(float))
    cands.append(0.0)
    return unique_sorted(cands)


def main():
    parser = argparse.ArgumentParser(description="FULL: outlier-aware + confidence-weighted B-spline smoothing.")
    parser.add_argument("--pred_file", required=True, type=str)
    parser.add_argument("--gt_file", default=None, type=str)
    parser.add_argument("--stats_file", default="", type=str, help="启用加权时需要")
    parser.add_argument("--output_dir", default=None, type=str)

    parser.add_argument("--s", default=0.01, type=float)
    parser.add_argument("--k", default=3, type=int)
    parser.add_argument("--param_mode", default="arc", choices=["arc", "index"])
    parser.add_argument("--n_out", default=-1, type=int)
    parser.add_argument("--no_normalize", action="store_true")

    parser.add_argument("--auto_tune", action="store_true")
    parser.add_argument("--auto_tune_k", action="store_true")
    parser.add_argument("--two_stage_refine", action="store_true")
    parser.add_argument("--best_accuracy", action="store_true")
    parser.add_argument("--s_candidates", default="0,1e-8,1e-7,1e-6,1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1,3e-1,1.0")
    parser.add_argument("--k_candidates", default="2,3,4")
    parser.add_argument("--selection_mode", default="pareto_smooth", choices=["pareto_smooth", "weighted"])
    parser.add_argument("--error_tolerance", default=0.05, type=float)
    parser.add_argument("--smoothness_weight", default=0.6, type=float)
    parser.add_argument("--min_s", default=0.0, type=float)

    parser.add_argument("--outlier_filter", action="store_true")
    parser.add_argument("--warmup", default=10, type=int)
    parser.add_argument("--hist_window", default=20, type=int)
    parser.add_argument("--abs_thresh", default=10.0, type=float)
    parser.add_argument("--rel_factor", default=3.0, type=float)
    parser.add_argument("--k_pred", default=3, type=int)

    parser.add_argument("--use_confidence_weight", action="store_true")
    parser.add_argument("--alpha_inliers", default=0.7, type=float)
    parser.add_argument("--alpha_error", default=0.3, type=float)
    parser.add_argument("--min_weight", default=0.1, type=float)
    parser.add_argument("--max_weight", default=5.0, type=float)
    parser.add_argument("--confidence_power", default=2.0, type=float)
    parser.add_argument("--low_conf_percentile", default=35.0, type=float)
    parser.add_argument("--denoise_strength", default=0.6, type=float)

    parser.add_argument("--save_error", action="store_true")
    parser.add_argument("--save_weights", action="store_true")
    args = parser.parse_args()

    if args.best_accuracy:
        args.auto_tune = True
        args.auto_tune_k = True
        args.two_stage_refine = True
        if args.min_s <= 0.0:
            args.min_s = 0.02

    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = args.output_dir or os.path.join(base_dir, "outputs", "052410_full")
    os.makedirs(output_dir, exist_ok=True)

    pred_points = np.array(load_xyz_file(args.pred_file), dtype=np.float64)
    if pred_points.ndim != 2 or pred_points.shape[1] != 3:
        raise ValueError(f"pred_file 格式不对: {args.pred_file}")
    n_in = pred_points.shape[0]
    if n_in < 2:
        raise ValueError("轨迹点数太少")

    if args.n_out is None or args.n_out < 0:
        n_out = n_in
    else:
        n_out = int(args.n_out)

    gt_points = None
    if args.gt_file:
        gt_points = np.array(load_xyz_file(args.gt_file), dtype=np.float64)
        if gt_points.shape != pred_points.shape:
            raise ValueError(f"gt 与 pred 不一致: gt{gt_points.shape} pred{pred_points.shape}")

    working_points = pred_points.copy()
    outlier_info = None
    if args.outlier_filter:
        corrected, is_outlier, deviations, thresholds = robust_bspline_outlier_correction(
            pred_points,
            warmup=args.warmup,
            hist_window=args.hist_window,
            abs_thresh=args.abs_thresh,
            rel_factor=args.rel_factor,
            k_pred=args.k_pred,
        )
        working_points = corrected
        outlier_info = (is_outlier, deviations, thresholds)

    weights = None
    conf_weights = None
    if args.use_confidence_weight:
        if not args.stats_file:
            raise ValueError("启用 use_confidence_weight 时必须提供 --stats_file")
        stats = load_pnp_stats_file(args.stats_file)
        if len(stats) != n_in:
            raise ValueError(f"stats 与轨迹长度不一致: stats={len(stats)} pred={n_in}")
        alpha_sum = float(args.alpha_inliers + args.alpha_error)
        if alpha_sum <= 1e-12:
            raise ValueError("alpha_inliers + alpha_error 必须 > 0")
        conf_weights = build_confidence_weights(
            stats=stats,
            alpha_inliers=float(args.alpha_inliers / alpha_sum),
            alpha_error=float(args.alpha_error / alpha_sum),
            min_weight=float(args.min_weight),
            max_weight=float(args.max_weight),
            confidence_power=float(args.confidence_power),
        )
        working_points = denoise_low_confidence_points(
            points=working_points,
            weights=conf_weights,
            low_conf_percentile=float(args.low_conf_percentile),
            denoise_strength=float(args.denoise_strength),
        )
        weights = conf_weights.copy()

    if args.save_weights and weights is not None:
        pred_base = os.path.splitext(os.path.basename(args.pred_file))[0]
        path = os.path.join(output_dir, f"{pred_base}_adaptive_weights.txt")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write("Index Weight\n")
            for i, w in enumerate(weights):
                f.write(f"{i} {float(w):.6f}\n")
        print(f"已保存权重文件: {path}")

    if args.param_mode == "index":
        u = np.linspace(0.0, 1.0, n_in, dtype=np.float64)
    else:
        u = ensure_strictly_increasing(cumulative_arc_length(working_points))

    normalize = not args.no_normalize

    def eval_for(s_val: float, k_val: int):
        smoothed = fit_bspline_smooth(
            points=working_points,
            u=u,
            s=float(s_val),
            n_out=n_out,
            k=int(k_val),
            normalize=normalize,
            weights=weights,
        )
        if gt_points is None:
            return 0.0, trajectory_smoothness_cost(smoothed), 0.0, smoothed
        dists = np.linalg.norm(smoothed - gt_points, axis=1)
        err_mean = float(np.mean(dists))
        smooth_cost = trajectory_smoothness_cost(smoothed)
        metric = err_mean + float(args.smoothness_weight) * smooth_cost
        return err_mean, smooth_cost, metric, smoothed

    if gt_points is None or not args.auto_tune:
        best_s = float(args.s)
        best_k = int(args.k)
        _, _, _, best_smoothed = eval_for(best_s, best_k)
        best_err = None
    else:
        s_candidates = [x for x in parse_float_list(args.s_candidates) if x >= float(args.min_s)]
        if not s_candidates:
            raise ValueError("s_candidates 在 min_s 过滤后为空")
        k_candidates = [int(args.k)]
        if args.auto_tune_k:
            k_candidates = parse_int_list(args.k_candidates)

        trials = []
        for s_val in s_candidates:
            for k_val in k_candidates:
                err_mean, smooth_cost, metric, smoothed = eval_for(s_val, k_val)
                trials.append((err_mean, smooth_cost, metric, float(s_val), int(k_val), smoothed))

        if args.two_stage_refine:
            best_seed = min(trials, key=lambda x: x[0])[3]
            for s_val in build_refined_s_candidates(best_seed):
                if s_val < float(args.min_s):
                    continue
                for k_val in k_candidates:
                    err_mean, smooth_cost, metric, smoothed = eval_for(s_val, k_val)
                    trials.append((err_mean, smooth_cost, metric, float(s_val), int(k_val), smoothed))

        if args.selection_mode == "weighted":
            selected = min(trials, key=lambda x: x[2])
        else:
            min_err = min(x[0] for x in trials)
            err_limit = min_err * (1.0 + max(0.0, float(args.error_tolerance)))
            feasible = [x for x in trials if x[0] <= err_limit] or trials
            selected = min(feasible, key=lambda x: (x[1], x[0]))

        best_err, _, _, best_s, best_k, best_smoothed = selected

    pred_base = os.path.splitext(os.path.basename(args.pred_file))[0]
    tag = "full"
    if args.use_confidence_weight:
        tag += "_weighted"
    if args.outlier_filter:
        tag += "_outlier"
    smoothed_name = f"{pred_base}_bspline_{tag}_s{best_s:.6g}_k{best_k}.txt"
    output_path = os.path.join(output_dir, smoothed_name)
    save_xyz_file(output_path, best_smoothed)

    print(f"输入点数: {n_in}, 输出点数: {n_out}")
    print(
        f"FULL B-spline: k={best_k}, s={best_s}, normalize={normalize}, "
        f"conf_weight={args.use_confidence_weight}, outlier={args.outlier_filter}"
    )
    if weights is not None:
        print(f"权重统计: min={weights.min():.4f}, max={weights.max():.4f}, mean={weights.mean():.4f}, std={weights.std():.4f}")
    print(f"已保存平滑轨迹: {output_path}")

    if best_err is not None:
        print(f"平均3D误差: {best_err:.6f}")
    if gt_points is not None:
        smooth_cost = trajectory_smoothness_cost(best_smoothed)
        print(f"轨迹平滑度代价: {smooth_cost:.6f}")
        if args.save_error:
            results = compute_errors(gt_points.tolist(), best_smoothed.tolist())
            err_path = os.path.join(output_dir, f"{pred_base}_bspline_{tag}_error_s{best_s:.6g}.txt")
            save_error_file(err_path, results)
            print(f"已保存误差文件: {err_path}")

    if outlier_info is not None:
        is_outlier, deviations, thresholds = outlier_info
        report_path = os.path.join(output_dir, f"{pred_base}_outlier_report.txt")
        corrected_path = os.path.join(output_dir, f"{pred_base}_corrected.txt")
        save_outlier_report(report_path, is_outlier, deviations, thresholds)
        save_xyz_file(corrected_path, working_points)
        print(f"异常点数量: {int(np.sum(is_outlier))}/{len(is_outlier)}")
        print(f"已保存异常报告: {report_path}")
        print(f"已保存修正轨迹: {corrected_path}")


if __name__ == "__main__":
    main()
