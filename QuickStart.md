### date_preprocess
python scripts/preprocess_motion_csv_elf3.py   --input_file inputs/webster.csv   --output_file inputs/webster_clean.csv   --report_file inputs/shuishou_clean.report.json   --fps 200   --outlier-action remove   --root-min-height-delta -0.08   --smooth-window 7

python scripts/preprocess_motion_csv_elf3.py   --input_file inputs/webster.csv   --output_file inputs/webster_clean.csv   --fps 50   --smooth-window 7  --xy-mode stationary 

# --xy-mode stationary 
# fixed xy

# isaac_process
python scripts/isaac_replay_filter_csv_elf3.py   --input_file inputs/shuishou_clean.csv   --output_file inputs/shuishou_clean_isaac.csv   --report_file inputs/shuishou_clean_isaac.report.json   --input_fps 200   --headless   --max_passes 3   --bad_frame_action remove   --min_foot_xy_distance 0.12   --min_knee_distance 0.09

# pre_csv2npz
python scripts/csv_to_npz_elf3.py   --input_file inputs/shuishou_clean_isaac.csv   --input_fps 200   --output_fps 50   --output_file inputs/shuishou_clean_isaac.npz   --no_wandb python scripts/csv_to_npz_elf3.py   --input_file inputs/shuishou_clean_isaac.csv   --input_fps 200   --output_fps 50   --output_file inputs/shuishou_clean_isaac.npz   --no_wandb 


# csv2npz
python scripts/csv_to_npz_elf3.py  --no_wandb   --input_file inputs/balei.csv

# train
python scripts/rsl_rl/train.py   --task Tracking-Flat-ELF3-TN-Wo-State-Estimation-v0   --logger tensorboard   --num_envs 4096   --motion_file inputs/sideflip.npz     --headless

# play
python scripts/rsl_rl/play.py \
  --motion_file inputs/shuishou.npz \
  --num_envs 10\
  --model logs/rsl_rl/elf3_tracking/2026-05-10_17-06-45/model_500.pt

# tensorboard
tensorboard --port=6006 --samples_per_plugin scalars=999999 --logdir logs/rsl_rl

# resume
python scripts/rsl_rl/train.py \
  --task Tracking-Flat-ELF3-TN-Wo-State-Estimation-v0 \
  --motion_file inputs/balei_clean_isaac.npz \
  --logger tensorboard \
  --num_envs 4096 \
  --headless \
  --resume True \
  --load_run 2026-05-11_12-40-38 \
  --checkpoint model_2800.pt \
  --run_name shuishou_recovery_continue \
  --max_iterations 200000

  python scripts/rsl_rl/train.py   --task Tracking-Flat-ELF3-TN-Wo-State-Estimation-v0   --motion_file inputs/balei_clean_isaac.npz   --logger tensorboard   --num_envs 4096   --headless   --resume True   --load_run 2026-05-27_01-18-11   --checkpoint model_26000.pt   --max_iterations 100001 
