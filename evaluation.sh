python3 /home/lty/code_my/ch4-Bspline/evaluation.py \
  --gt_file "/home/lty/paper/results/052410/traj0603(3d)/gt(3d)_minus8.txt" \
  --est_files \
    "/home/lty/code_my/ch4-Bspline/data/052410/keyframe_localization.txt" \
    "/home/lty/code_my/ch4-Bspline/data/052410/dem_keyframe_localization.txt" \
    "/home/lty/code_my/ch4-Bspline/outputs/052410_v0/keyframe_localization_bspline_s0.01_k3.txt" \
    "/home/lty/code_my/ch4-Bspline/outputs/052410_v1/keyframe_localization_bspline_s0.03_k3.txt" \
    "/home/lty/code_my/ch4-Bspline/outputs/052410_v2/keyframe_localization_bspline_weighted_s0.03_k3.txt" \
    "/home/lty/code_my/ch4-Bspline/outputs/052410_v3/keyframe_localization_bspline_v3_weighted_s0.03_k3.txt" \
  --metric_mode both \
  --save_file "/home/lty/code_my/ch4-Bspline/outputs/052410_v3/evaluation_report.txt"
