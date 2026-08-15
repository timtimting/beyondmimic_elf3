# Whole Body Tracking

基于 Isaac Lab / RSL-RL 的全身运动跟踪训练仓库。原始工程来自 BeyondMimic motion tracking，本仓库当前重点维护两条流程：

- Unitree G1 / humanoid 的原始 motion tracking 训练流程。
- ELF3 机器人的 Isaac Lab 迁移

[![IsaacSim](https://img.shields.io/badge/IsaacSim-4.5.0-silver.svg)](https://docs.omniverse.nvidia.com/isaacsim/latest/overview.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-2.1.0-silver)](https://isaac-sim.github.io/IsaacLab)
[![Python](https://img.shields.io/badge/python-3.10-blue.svg)](https://docs.python.org/3/whatsnew/3.10.html)
[![Linux platform](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://releases.ubuntu.com/)
[![License](https://img.shields.io/badge/license-MIT-yellow.svg)](https://opensource.org/license/mit)

## 目录

- [项目结构](#项目结构)
- [环境安装](#环境安装)
- [快速开始：ELF3 本地训练](#快速开始elf3-本地训练)
- [回放与导出](#回放与导出)
- [ROS2 部署](#ros2-部署)
- [日志与检查点](#日志与检查点)
- [常见问题](#常见问题)
- [关键代码位置](#关键代码位置)

## 项目结构

```text
whole_body_tracking/
├── README.md
├── inputs/                         # 本地 CSV / NPZ 动作文件
├── logs/rsl_rl/                    # RSL-RL 训练日志、模型、视频
├── scripts/
│   ├── csv_to_npz.py               # 原始 G1/Unitree CSV -> NPZ
│   ├── csv_to_npz_elf3.py          # ELF3 CSV -> NPZ
│   ├── replay_npz.py               # 从 WandB registry 下载并回放 motion
│   └── rsl_rl/
│       ├── train.py                # RSL-RL 训练入口
│       ├── play.py                 # checkpoint 回放 / ONNX 导出入口
│       └── cli_args.py             # RSL-RL 公共 CLI 参数
├── source/whole_body_tracking/
│   ├── setup.py
│   ├── config/extension.toml
│   └── whole_body_tracking/
│       ├── assets/                 # robot assets
│       ├── robots/                 # G1 / SMPL / ELF3 robot cfg 和 actuator
│       ├── tasks/tracking/         # tracking MDP、env cfg、task registry
│       └── utils/                  # runner、exporter 等
└── mjlab/                          # 若存在，作为 ELF3 迁移参考，不是 Isaac Lab 训练入口
```

## 环境安装

本仓库依赖 Isaac Sim 4.5.0、Isaac Lab 2.1.0、Python 3.10 和 RSL-RL。推荐用 conda 环境安装，训练和转换都通过 Isaac Lab 的 `isaaclab.sh -p` 启动。

### 系统要求

推荐环境：

```text
OS: Ubuntu 22.04
GPU: NVIDIA GPU
Driver: 支持 CUDA 12 的 NVIDIA driver
Python: 3.10
Isaac Sim: 4.5.0
Isaac Lab: 2.1.0
PyTorch: 2.5.1 + CUDA 12.1
```

先确认 GPU 和系统工具可用：

```bash
nvidia-smi
python3 --version
ldd --version | head -n 1
```

如果使用 Isaac Sim pip 包，GLIBC 需要 2.34 或更高。Ubuntu 22.04 通常满足；Ubuntu 20.04 的 GLIBC 通常是 2.31，建议使用 Isaac Sim binary 安装方式，或换到 Ubuntu 22.04。

安装基础系统依赖：

```bash
sudo apt update
sudo apt install -y \
  git git-lfs curl wget \
  cmake build-essential \
  libgl1 libglib2.0-0 libx11-6 libxext6 libxrender1 \
  libxtst6 libxi6 libxrandr2 libxcursor1 libxinerama1 \
  libfontconfig1 libgtk-3-0 libnss3 libasound2

git lfs install
```

### 全新机器安装

#### 1. 安装 Miniconda 或 Anaconda

如果已经有 conda，可以跳过这一步。

```bash
mkdir -p ~/Downloads
cd ~/Downloads

wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh

source ~/.bashrc
conda --version
```

#### 2. 创建 Python 3.10 环境

```bash
conda create -n mimic python=3.10 -y
conda activate mimic

python -m pip install --upgrade pip
```

#### 3. 安装 PyTorch

CUDA 12 推荐：

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

如果是 50 系显卡，PyTorch 2.5.1 可能不够新，可改用 nightly：

```bash
pip install --upgrade --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128
```

#### 4. 安装 Isaac Sim 4.5.0

pip 安装方式：

```bash
pip install 'isaacsim[all,extscache]==4.5.0' --extra-index-url https://pypi.nvidia.com
```

首次启动会下载扩展缓存并要求接受 NVIDIA EULA。可以先启动一次确认：

```bash
isaacsim --help
```

服务器无显示器时可以用 headless 方式启动相关脚本。GUI 调试时需要本地显示或远程桌面。

#### 5. 安装 Isaac Lab 2.1.0

```bash
mkdir -p /home/cheng/rl
cd /home/cheng/rl

git clone https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab
git checkout v2.1.0

./isaaclab.sh --install rsl_rl
```

验证 Isaac Lab：

```bash
cd IsaacLab/

./isaaclab.sh -p scripts/tutorials/00_sim/create_empty.py --headless
```

能正常启动并退出，说明 Isaac Sim / Isaac Lab 基本可用。

#### 6. 克隆并安装本仓库

```bash

cd whole_body_tracking/

python pip install -e .

```


## 快速开始：ELF3 本地训练

一下脚本均在mimic环境下

### 1. 覆盖转换 CSV 到 NPZ

```bash
cd whole_body_tracking

python scripts/csv_to_npz_elf3.py \
  --input_file inputs/shuishou.csv \
  --input_fps 30 \
  --output_file inputs/shuishou_elf3.npz \
  --output_fps 50 \
  --quat_order auto \
  --root_z_offset -0.34 \
  --no_wandb 
```

说明：

- `--output_file inputs/shuishou_elf3.npz` 会覆盖同名文件。
- `--quat_order auto` 会自动判断 CSV root quaternion 是 `wxyz` 还是 `xyzw`，避免机器人上下颠倒。
- `--no_wandb` 表示只保存本地文件，不上传 WandB registry。
- `--root_z_offset -0.34` 是 ELF3 converter 当前默认高度补偿。

### 2. 正式训练

```bash
cd whole_body_tracking/

python scripts/rsl_rl/train.py \
  --task Tracking-Flat-ELF3-TN-Wo-State-Estimation-v0 \
  --num_envs 4096 \
  --max_iterations 60000 \
  --headless \
  --motion_file inputs/shuishou_elf3.npz 
```



### 恢复训练

```bash
python scripts/rsl_rl/train.py \
  --task Tracking-Flat-ELF3-TN-Wo-State-Estimation-v0 \
  --num_envs 4096 \
  --max_iterations 60000 \
  --resume True \
  --motion_file inputs/shuishou_elf3.npz \
  --load_run 2026-04-30_18-41-55_shuishou_tn_wo_state \
  --checkpoint model_500.pt \
  --headless
```

如果 `--checkpoint` 不传，Isaac Lab helper 通常会选择该 run 下最新 checkpoint。



## 回放与导出

回放入口是：

```bash
scripts/rsl_rl/play.py
```

本地 tracking checkpoint 回放时必须传 `--motion_file`，否则环境里的 `commands.motion.motion_file` 为空，无法创建 tracking env。`--motion_file` 会覆盖 WandB run 里记录的 motion artifact，方便用同一个 checkpoint 测不同本地动作。`Recovery-*` 起身任务没有 motion command，不需要传 `--motion_file`。

### 回放本地 checkpoint

```bash
cd whole_body_tracking

python scripts/rsl_rl/play.py \
  --task Tracking-Flat-ELF3-TN-Wo-State-Estimation-v0 \
  --motion_file inputs/shuishou_elf3.npz \
  --num_envs 10 \
  --model <model_path>
```


`play.py` 还会导出 ONNX：

```text
logs/rsl_rl/<experiment>/<run>/exported/policy.onnx
```


## ROS2 部署

ELF3 部署代码参考github官网



## 日志与检查点

训练日志默认在：

```text
logs/rsl_rl/<experiment_name>/<timestamp>_<run_name>/
```

ELF3 默认 experiment：

```text
logs/rsl_rl/elf3_tracking/
```

目录中通常包含：

```text
params/env.yaml
params/agent.yaml
params/env.pkl
params/agent.pkl
model_*.pt
videos/train/
videos/play/
exported/policy.onnx
```

停止训练：

```bash
Ctrl+C
```

如果终端丢了，可以按命令查找并终止：

```bash
pgrep -af 'scripts/rsl_rl/train.py|Tracking-Flat-ELF3-TN'
kill <pid>
```

仍不退出时再使用：

```bash
kill -9 <pid>
```



## 常见问题

### 1. 机器人倒过来

优先检查 CSV root quaternion 顺序。ELF3 converter 推荐使用：

```bash
--quat_order auto
```

如果确认 CSV 是 `wxyz`，也可以手动指定：

```bash
--quat_order wxyz
```

如果确认 CSV 是 `xyzw`：

```bash
--quat_order xyzw
```

### 2. 训练时不想渲染或录视频

删掉 `--video`。`--headless` 只是不打开 GUI；只要传了 `--video`，训练脚本仍会启用 camera 并录制视频。

### 3. 视频太频繁影响训练速度

把间隔调大：

```bash
--video --video_length 300 --video_interval 10000
```

或者完全删掉 `--video`。

### 4. 显存不够

降低并行环境数：

```bash
--num_envs 2048
```

还不够就改成：

```bash
--num_envs 1024
```

### 5. 找不到 `whole_body_tracking`

确认安装过 extension：

```bash
/home/cheng/rl/IsaacLab/isaaclab.sh -p -m pip install -e source/whole_body_tracking
```

或运行脚本时加：

```bash
PYTHONPATH=$PWD/source/whole_body_tracking:$PYTHONPATH
```

### 6. 找不到 motion 文件

训练本地 motion 时必须传：

```bash
--motion_file inputs/shuishou_elf3.npz
```

如果不传 `--motion_file`，则必须传 `--registry_name`。

### 7. WandB registry 下载失败

先确认登录：

```bash
wandb login
```

并确认 registry path 格式正确：

```text
<entity>-org/wandb-registry-motions/<collection_name>
```

调试阶段可以直接使用本地 `--motion_file`，避免 registry 变量影响训练。

## 关键代码位置

### 训练入口

- `scripts/rsl_rl/train.py`
- `scripts/rsl_rl/play.py`

### Motion preprocessing

- `scripts/csv_to_npz.py`
- `scripts/csv_to_npz_elf3.py`



## 原始项目信息

BeyondMimic 是一个 humanoid control framework，提供高动态 motion tracking、sim-to-real 部署和 test-time control。原始资料：

- Website: https://beyondmimic.github.io/
- Arxiv: https://arxiv.org/abs/2508.08241
- Video: https://youtu.be/RS_MtKVIAzY

如果需要 sim-to-sim 或 sim-to-real deployment，可参考原项目的 `motion_tracking_controller`。
