#B样条辅助的异常值检测与剔除
# 核心思路：PnP偶尔会解算出完全错误的“野点”。这些点对后续融合是致命的。

# 创新点：利用B样条进行预测-校正的异常值检测机制。

# 具体操作：利用前序帧拟合的B样条曲线，预测当前帧的大致位置。将当前帧的PnP结果与预测值对比，如果偏差超过阈值，则判定为异常值，不参与当前拟合，而是用预测值暂时替代或触发重新定位机制。
import argparse
import os
from math import sqrt

import numpy as np
from scipy.interpolate import splprep, splrep, splev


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
    """返回归一化弧长参数 u \in [0,1]"""
    if len(points) <= 1:
        return np.array([0.0], dtype=np.float64)
    d = np.linalg.norm(points[1:] - points[:-1], axis=1)
    u = np.concatenate([[0.0], np.cumsum(d).astype(np.float64)])
    if u[-1] <= 1e-12:
        return np.linspace(0.0, 1.0, len(points), dtype=np.float64)
    return u / u[-1]


def ensure_strictly_increasing(u: np.ndarray) -> np.ndarray:
    """
    splprep 对 u 单调/非退化有要求；当相邻点完全相同导致 u 重复时做轻微修正。
    """
    u = np.asarray(u, dtype=np.float64).copy()
    eps = 1e-12
    for i in range(1, len(u)):
        if u[i] <= u[i - 1]:
            u[i] = u[i - 1] + eps
    # 重新归一化到 [0,1]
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


def robust_bspline_outlier_correction(
    points: np.ndarray,
    warmup: int = 10,
    hist_window: int = 40,
    abs_thresh: float = 8.0,
    rel_factor: float = 3.0,
    k_pred: int = 3,
):
    """
    基于“前序轨迹B样条预测”的异常点检测与修正（逐帧）。
    - 用已通过校验的历史点拟合 1D B样条（x(t), y(t), z(t)）
    - 预测当前帧位置，与当前PnP点对比
    - 偏差超阈值判为野点，使用预测值替代
    返回:
      corrected_points: 修正后的轨迹 (N,3)
      is_outlier: bool数组，长度N
      deviations: 与预测的偏差(米)，长度N
      thresholds: 每帧阈值(米)，长度N
    """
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
        # 预测模型这里用插值样条(s=0)，保证对历史轨迹拟合紧致。
        tck_x = splrep(t, hist[:, 0], s=0.0, k=k_use)
        tck_y = splrep(t, hist[:, 1], s=0.0, k=k_use)
        tck_z = splrep(t, hist[:, 2], s=0.0, k=k_use)

        # 自适应阈值：绝对阈值 + 基于近期运动尺度的相对阈值
        if m >= 3:
            v = np.linalg.norm(hist[1:] - hist[:-1], axis=1)
            local_scale = float(np.median(v[-min(len(v), 10) :]))
        else:
            local_scale = 0.0
        thr = max(float(abs_thresh), float(rel_factor) * max(local_scale, 1e-6))
        thresholds[i] = thr

        # 使用历史B样条末端作为先验预测（保守稳定，不做外推，避免发散）。
        s_hist = max(1e-8, 0.2 * m)
        tck_x = splrep(t, hist[:, 0], s=s_hist, k=k_use)
        tck_y = splrep(t, hist[:, 1], s=s_hist, k=k_use)
        tck_z = splrep(t, hist[:, 2], s=s_hist, k=k_use)
        x_last = float(splev(t[-1], tck_x))
        y_last = float(splev(t[-1], tck_y))
        z_last = float(splev(t[-1], tck_z))
        pred = np.array([x_last, y_last, z_last], dtype=np.float64)

        dev = float(np.linalg.norm(p - pred))
        deviations[i] = dev
        if dev > thr:
            is_outlier[i] = True
            # 回拉到阈值球内，避免“完全锁死”也避免突变
            direction = p - pred
            norm_dir = float(np.linalg.norm(direction))
            if norm_dir <= 1e-12:
                corrected_p = pred
            else:
                corrected_p = pred + direction * (thr / norm_dir)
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


def trajectory_smoothness_cost(points: np.ndarray) -> float:
    """
    用二阶差分衡量轨迹“抖动/弯折”程度，值越小越平滑。
    """
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 3:
        return 0.0
    d2 = pts[2:] - 2.0 * pts[1:-1] + pts[:-2]
    c = np.linalg.norm(d2, axis=1)
    return float(np.mean(c))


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
        # 使用最大范数作为尺度，避免坐标量级过大导致 s 很难调
        scale = float(np.max(np.linalg.norm(pts_centered, axis=1)))
        if scale <= 1e-12:
            scale = 1.0
        pts_fit = pts_centered / scale
    else:
        center = np.zeros(3, dtype=np.float64)
        scale = 1.0
        pts_fit = pts

    x, y, z = pts_fit[:, 0], pts_fit[:, 1], pts_fit[:, 2]
    # splprep 里 k 不能超过 N-1
    k = min(k, len(points) - 1)
    k = max(1, k)  # 兜底

    tck, _ = splprep([x, y, z], u=u, s=float(s), k=k)

    # 如果希望输出点数与输入一致，用原始 u 位置取样，确保点序号严格对齐。
    if int(n_out) == len(u):
        u_out = np.asarray(u, dtype=np.float64)
    else:
        u_out = np.linspace(float(u[0]), float(u[-1]), int(n_out), dtype=np.float64)
    out = np.array(splev(u_out, tck), dtype=np.float64).T  # (n_out,3)

    out = out * scale + center
    return out


def parse_s_candidates(s_candidates: str):
    # 支持输入：0,0.01,0.1 或 1e-4 这种科学计数
    vals = []
    for part in s_candidates.split(","):
        part = part.strip()
        if not part:
            continue
        vals.append(float(part))
    if not vals:
        raise ValueError("s_candidates 解析失败：未提供有效候选值")
    return vals


def unique_sorted(vals):
    vals2 = sorted(set(float(v) for v in vals))
    return vals2


def build_refined_s_candidates(best_s: float, radius_factors=(0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0), n_log=9):
    """
    在 best_s 附近做二阶段更密集搜索：
    - 若 best_s==0，用一个固定的非零范围替代（因为对数尺度无法以 0 为中心）
    """
    if best_s <= 0:
        return unique_sorted([0.0] + list(np.logspace(-8, -1, n_log).astype(float)))

    low = best_s * min(radius_factors)
    high = best_s * max(radius_factors)
    low = max(low, 1e-12)
    cands = [best_s * f for f in radius_factors]
    cands += list(np.logspace(np.log10(low), np.log10(high), n_log).astype(float))
    cands.append(0.0)
    return unique_sorted(cands)


def main():
    parser = argparse.ArgumentParser(description="B-spline smooth trajectory (3D) and optional evaluation.")
    parser.add_argument("--pred_file", required=True, type=str, help="预测轨迹文件 (x y z)")
    parser.add_argument("--gt_file", default=None, type=str, help="真值轨迹文件 (x y z)，可选")
    parser.add_argument("--output_dir", default=None, type=str, help="输出目录，默认使用脚本目录下 outputs/052410_v1/")

    parser.add_argument("--s", default=0.01, type=float, help="smoothing factor（归一化后坐标的尺度下）")
    parser.add_argument(
        "--auto_tune",
        action="store_true",
        help="自动搜索 s 候选并选择与 gt 最接近（需要提供 --gt_file）",
    )
    parser.add_argument(
        "--s_candidates",
        default="0,1e-8,1e-7,1e-6,1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1,3e-1,1.0",
        type=str,
        help="auto_tune 时候初始 s 列表（逗号分隔；支持科学计数）",
    )

    parser.add_argument("--param_mode", default="arc", choices=["arc", "index"], help="样条参数化方式")
    parser.add_argument("--n_out", default=-1, type=int, help="输出点数；-1 表示与输入一致")
    parser.add_argument("--k", default=3, type=int, help="样条阶数 k（默认 3，会自动受 N 限制）")
    parser.add_argument(
        "--auto_tune_k",
        action="store_true",
        help="auto_tune 时同时搜索 k（需要提供 --gt_file）",
    )
    parser.add_argument(
        "--k_candidates",
        default="2,3,4",
        type=str,
        help="auto_tune_k 时候的 k 候选（逗号分隔；会自动受 N 限制）",
    )
    parser.add_argument(
        "--two_stage_refine",
        action="store_true",
        help="auto_tune 时对最佳 s 做二阶段精细搜索（需要 gt）",
    )
    parser.add_argument(
        "--best_accuracy",
        action="store_true",
        help="一键高精度模式：等价于开启 auto_tune + auto_tune_k + two_stage_refine",
    )
    parser.add_argument(
        "--smoothness_weight",
        default=0.6,
        type=float,
        help="自动调参时平滑度权重（0=只看精度，越大越平滑）",
    )
    parser.add_argument(
        "--min_s",
        default=0.0,
        type=float,
        help="自动调参时的最小 s，下限可强制避免过度贴合原始点",
    )
    parser.add_argument(
        "--selection_mode",
        default="pareto_smooth",
        choices=["pareto_smooth", "weighted"],
        help="auto_tune 选参策略：pareto_smooth=误差约束下最平滑；weighted=加权和最小",
    )
    parser.add_argument(
        "--error_tolerance",
        default=0.05,
        type=float,
        help="pareto_smooth 模式下允许误差相对最优值的退化比例（如0.05=5%）",
    )
    parser.add_argument("--no_normalize", action="store_true", help="关闭坐标归一化（不推荐）")
    parser.add_argument("--save_error", action="store_true", help="保存误差文件（需要 gt）")
    parser.add_argument(
        "--outlier_filter",
        action="store_true",
        help="启用B样条先验预测的异常值检测与替换",
    )
    parser.add_argument("--warmup", default=10, type=int, help="异常检测前的预热帧数")
    parser.add_argument("--hist_window", default=20, type=int, help="预测时使用的历史窗口长度")
    parser.add_argument("--abs_thresh", default=10.0, type=float, help="异常检测绝对阈值(米)")
    parser.add_argument("--rel_factor", default=3.0, type=float, help="异常检测相对阈值系数")
    parser.add_argument("--k_pred", default=3, type=int, help="预测样条阶数")

    args = parser.parse_args()

    if args.best_accuracy:
        args.auto_tune = True
        args.auto_tune_k = True
        args.two_stage_refine = True
        # 高精度模式下仍避免“几乎不平滑”的过拟合解
        if args.min_s <= 0.0:
            args.min_s = 0.02

    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = args.output_dir or os.path.join(base_dir, "outputs", "052410_v1")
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

    if args.param_mode == "index":
        u = np.linspace(0.0, 1.0, n_in, dtype=np.float64)
    else:
        u = cumulative_arc_length(working_points)
        u = ensure_strictly_increasing(u)

    candidates = [args.s]
    if args.auto_tune:
        if gt_points is None:
            raise ValueError("--auto_tune 需要同时提供 --gt_file")
        candidates = parse_s_candidates(args.s_candidates)
        candidates = [c for c in candidates if c >= float(args.min_s)]
        if not candidates:
            raise ValueError("s_candidates 在 min_s 过滤后为空，请调小 min_s 或增加候选")

    normalize = not args.no_normalize

    best = None  # (metric, s, smoothed_points)
    k_candidates = [args.k]
    if args.auto_tune_k:
        k_candidates = [int(x.strip()) for x in args.k_candidates.split(",") if x.strip()]
        if not k_candidates:
            raise ValueError("k_candidates 解析失败：未提供有效 k 候选")

    # 评估函数：返回精度与平滑度，便于不同选参策略复用
    def eval_for(s_val: float, k_val: int):
        smoothed = fit_bspline_smooth(
            working_points,
            u=u,
            s=s_val,
            n_out=n_out,
            k=k_val,
            normalize=normalize,
        )
        dists = np.linalg.norm(smoothed - gt_points, axis=1)
        err_mean = float(np.mean(dists))
        smooth_cost = trajectory_smoothness_cost(smoothed)
        metric = err_mean + float(args.smoothness_weight) * smooth_cost
        return err_mean, smooth_cost, metric, smoothed

    # 若没有 gt，就只做一次（s=args.s 或 candidates[0]），按用户要求输出同数量点。
    if gt_points is None:
        smoothed = fit_bspline_smooth(
            working_points,
            u=u,
            s=float(args.s),
            n_out=n_out,
            k=args.k,
            normalize=normalize,
        )
        best = (0.0, float(args.s), args.k, smoothed)
    else:
        # 阶段1：粗搜索
        all_trials = []  # (err_mean, smooth_cost, metric, s, k, smoothed)

        for s in candidates:
            for k in k_candidates:
                err_mean, smooth_cost, metric, smoothed = eval_for(s, k)
                all_trials.append((err_mean, smooth_cost, metric, s, k, smoothed))

        # 阶段2：精细搜索（以当前最优误差对应的 s 为中心）
        best_err_entry = min(all_trials, key=lambda x: x[0])
        best_s_seed = best_err_entry[3]
        if args.two_stage_refine and best_s_seed is not None:
            refined_s = build_refined_s_candidates(best_s_seed)
            for s in refined_s:
                for k in k_candidates:
                    err_mean, smooth_cost, metric, smoothed = eval_for(s, k)
                    all_trials.append((err_mean, smooth_cost, metric, s, k, smoothed))

        if args.selection_mode == "weighted":
            selected = min(all_trials, key=lambda x: x[2])  # metric
        else:
            # 误差约束下最平滑：先找误差最优，再在容差内挑最平滑
            min_err = min(x[0] for x in all_trials)
            err_limit = min_err * (1.0 + max(0.0, float(args.error_tolerance)))
            feasible = [x for x in all_trials if x[0] <= err_limit]
            if not feasible:
                feasible = all_trials
            selected = min(feasible, key=lambda x: (x[1], x[0]))  # smooth优先，其次err

        best = (selected[2], selected[3], selected[4], selected[5])

    _, best_s, best_k, best_smoothed = best

    pred_base = os.path.splitext(os.path.basename(args.pred_file))[0]
    smoothed_name = f"{pred_base}_bspline_s{best_s:.6g}_k{best_k}.txt"
    output_path = os.path.join(output_dir, smoothed_name)
    save_xyz_file(output_path, best_smoothed)

    print(f"输入点数: {n_in}, 输出点数: {n_out}")
    print(f"B-spline: param_mode={args.param_mode}, k={best_k}, s={best_s}, normalize={normalize}")
    if gt_points is not None and args.auto_tune:
        print(f"选参策略: {args.selection_mode}, error_tolerance={args.error_tolerance}")
    print(f"已保存平滑轨迹: {output_path}")

    if gt_points is not None:
        dists = np.linalg.norm(best_smoothed - gt_points, axis=1)
        smooth_cost = trajectory_smoothness_cost(best_smoothed)
        print(f"平均 3D 距离(用于选 s): {float(np.mean(dists)):.6f}")
        print(f"轨迹平滑度代价(二阶差分): {smooth_cost:.6f}, 权重: {args.smoothness_weight}")

        if args.save_error:
            results = compute_errors(gt_points.tolist(), best_smoothed.tolist())
            err_name = f"{pred_base}_bspline_error_s{best_s:.6g}.txt"
            err_path = os.path.join(output_dir, err_name)
            save_error_file(err_path, results)
            print(f"已保存误差文件: {err_path}")

    if outlier_info is not None:
        is_outlier, deviations, thresholds = outlier_info
        n_outlier = int(np.sum(is_outlier))
        ratio = (n_outlier / max(len(is_outlier), 1)) * 100.0
        report_path = os.path.join(output_dir, f"{pred_base}_outlier_report.txt")
        save_outlier_report(report_path, is_outlier, deviations, thresholds)
        corrected_path = os.path.join(output_dir, f"{pred_base}_corrected.txt")
        save_xyz_file(corrected_path, working_points)
        print(f"异常点检测: {n_outlier}/{len(is_outlier)} ({ratio:.2f}%)")
        print(f"已保存异常报告: {report_path}")
        print(f"已保存修正轨迹: {corrected_path}")


if __name__ == "__main__":
    main()

