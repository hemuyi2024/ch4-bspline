# python3 /home/lty/code_my/ch4-Bspline/visualize_trajectories.py \
#   --gt_file "/home/lty/paper/results/052410/traj0603(3d)/gt(3d)_minus8.txt" \
#   --raw_file "/home/lty/code_my/ch4-Bspline/data/052410/keyframe_localization.txt" \
#   --smooth_file "/home/lty/code_my/ch4-Bspline/outputs/052410_v3/keyframe_localization_bspline_v3_weighted_s0.03_k3.txt" \
#   --output "/home/lty/code_my/ch4-Bspline/outputs/052410_v3/trajectory_compare_3d.svg"

python3 /home/lty/code_my/ch4-Bspline/visualize_trajectories_ctrlpts.py \
  --gt_file "/home/lty/paper/results/052410/traj0603(3d)/gt(3d)_minus8.txt" \
  --raw_file "/home/lty/code_my/ch4-Bspline/data/052410/keyframe_localization.txt" \
  --smooth_file "/home/lty/code_my/ch4-Bspline/outputs/052410_v3/keyframe_localization_bspline_v3_weighted_s0.03_k3.txt" \
  --ctrlpts_file "/home/lty/code_my/ch4-Bspline/outputs/052410_v3/keyframe_localization_bspline_v3_ctrlpts_s0.03_k3.txt" \
  --output "/home/lty/code_my/ch4-Bspline/outputs/052410_v3/trajectory_compare_3d_with_ctrlpts.svg"