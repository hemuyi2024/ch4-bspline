#!/usr/bin/env bash

PRED_FILE="/home/lty/code_my/ch4-Bspline/data/052410/keyframe_localization.txt"
STATS_FILE="/home/lty/code_my/ch4-Bspline/data/052410/keyframe_pnp_match_stats.txt"
GT_FILE="/home/lty/paper/results/052410/traj0603(3d)/gt(3d)_minus8.txt"

# ===== 关键可调参数（重点先调Z相关）=====
S_CANDIDATES="0,1e-6,1e-5,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1,3e-1,1"
SELECTION_MODE="pareto_smooth"
ERROR_TOLERANCE=0.08
SMOOTHNESS_WEIGHT=0.8

# ===== 置信度权重参数（内点数 + 重投影误差）=====
ALPHA_INLIERS=0.8
ALPHA_ERROR=0.2
CONFIDENCE_POWER=1.8
MIN_WEIGHT=0.1
MAX_WEIGHT=5.0
LOW_CONF_PERCENTILE=35
DENOISE_STRENGTH_XY=0.6

ABS_THRESH_Z=1.0
REL_FACTOR_Z=3.0
Z_PULL_RATIO=0.15
Z_POST_LIMIT=0.5
Z_POST_RELAX=0.2
Z_MEAN_WINDOW=12
Z_MEAN_MAX_DEV=0.6
Z_MEAN_BLEND=0.7
XY_SOFTEN_STRENGTH_ON_Z=0.45
XY_SOFTEN_WINDOW=4
Z_JUMP_WEIGHT_SCALE=0.5
DENOISE_STRENGTH_Z=0.7

python3 /home/lty/code_my/ch4-Bspline/bspline_smooth_v3.py \
  --pred_file "${PRED_FILE}" \
  --stats_file "${STATS_FILE}" \
  --gt_file "${GT_FILE}" \
  --auto_tune \
  --s_candidates "${S_CANDIDATES}" \
  --selection_mode "${SELECTION_MODE}" \
  --error_tolerance "${ERROR_TOLERANCE}" \
  --smoothness_weight "${SMOOTHNESS_WEIGHT}" \
  --alpha_inliers "${ALPHA_INLIERS}" \
  --alpha_error "${ALPHA_ERROR}" \
  --confidence_power "${CONFIDENCE_POWER}" \
  --min_weight "${MIN_WEIGHT}" \
  --max_weight "${MAX_WEIGHT}" \
  --low_conf_percentile "${LOW_CONF_PERCENTILE}" \
  --denoise_strength_xy "${DENOISE_STRENGTH_XY}" \
  --outlier_filter \
  --save_error \
  --abs_thresh_z "${ABS_THRESH_Z}" \
  --rel_factor_z "${REL_FACTOR_Z}" \
  --z_pull_ratio "${Z_PULL_RATIO}" \
  --z_post_limit "${Z_POST_LIMIT}" \
  --z_post_relax "${Z_POST_RELAX}" \
  --z_mean_window "${Z_MEAN_WINDOW}" \
  --z_mean_max_dev "${Z_MEAN_MAX_DEV}" \
  --z_mean_blend "${Z_MEAN_BLEND}" \
  --xy_soften_strength_on_z "${XY_SOFTEN_STRENGTH_ON_Z}" \
  --xy_soften_window "${XY_SOFTEN_WINDOW}" \
  --z_jump_weight_scale "${Z_JUMP_WEIGHT_SCALE}" \
  --denoise_strength_z "${DENOISE_STRENGTH_Z}"