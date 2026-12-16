# Goal-Conditioned Point Cloud PPO

本目录新增一个基于点云的 goal-conditioned PPO 训练入口：

```text
examples/baselines/ppo/ppo_goal_pointcloud.py
```

该脚本用于 `PickCube-v1`，使用 `panda_wristcam` 的机器人和腕部两个相机，将点云统一到 robot base frame，并输入三路点云：

- `P_obj`：任务物体点云；
- `P_gripper`：夹爪点云；
- `P_env`：环境点云。

策略同时接收当前点云和目标关键帧点云。默认关闭官方 dense reward，仅使用点云关系奖励：

\[
r = \lambda_{rel} r_{rel}
\]

添加 `--official-reward` 后改用官方 `normalized_dense` 奖励，并自动将关系奖励权重设为 `0`：

\[
r = r_{official}
\]

\[
L_{rel} = w_{GO}L_{GO} + w_{OE}L_{OE} + w_{GE}L_{GE}
\]

其中：

- `GO`：gripper-object relation；
- `OE`：object-environment relation；
- `GE`：gripper-environment relation。

当前版本不使用 VLM 或 SAM，分割直接使用仿真提供的 `segmentation ID`。

---

## 1. 新增文件

```text
examples/baselines/ppo/ppo_goal_pointcloud.py
mani_skill/utils/wrappers/goal_pointcloud.py
mani_skill/utils/pointcloud_sampling.py
mani_skill/utils/rewards/pointcloud_relation.py
mani_skill/utils/rewards/phase_gating.py
mani_skill/utils/rewards/goal_conditioned.py
tools/extract_goal_pointclouds.py
tools/test_relation_reward.py
tools/test_phase_gating.py
tools/test_pointcloud_sampling.py
```

---

## 2. 环境要求

假设另一台主机已经完成以下基本环境部署：

- Python 3.10+；
- ManiSkill 3；
- PyTorch；
- Triton（Linux CUDA 版 PyTorch 通常自带）；
- `h5py`；
- SAPIEN；
- PickCube 所需资产。

本 README 中的命令都在 ManiSkill 仓库根目录执行：

```bash
cd /path/to/ManiSkill
```

如果使用 Conda，请先激活环境：

```bash
conda activate maniskill
```

---

## 3. 下载官方 Demo

官方原始 demo 不包含点云，只包含 `env_states`、动作和 reset 信息，因此需要先回放生成点云。

```bash
python -m mani_skill.utils.download_demo PickCube-v1
```

默认下载位置：

```text
~/.maniskill/demos/PickCube-v1/motionplanning/
```

主要文件：

```text
trajectory.h5
trajectory.json
```

---

## 4. 生成双相机 128×128 Demo

当前训练使用两个相机：

- `base_camera`；
- `hand_camera`。

需要把 demo 副本配置为 `panda_wristcam`，并将相机分辨率设置为 `128×128`。

在仓库根目录执行：

```bash
python - <<'PY'
import json
import shutil
from pathlib import Path

src = Path.home() / ".maniskill/demos/PickCube-v1/motionplanning"
dst = Path("data/pickcube_demo_128_wristcam")
dst.mkdir(parents=True, exist_ok=True)

shutil.copy2(src / "trajectory.h5", dst / "trajectory.h5")

with open(src / "trajectory.json", "r", encoding="utf-8") as f:
    metadata = json.load(f)

kwargs = metadata["env_info"]["env_kwargs"]
kwargs["robot_uids"] = "panda_wristcam"
kwargs["sensor_configs"] = {"width": 128, "height": 128}

with open(dst / "trajectory.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2, ensure_ascii=False)

print(dst)
PY
```

因为 `panda_wristcam` 的 articulation 状态键名与 `panda` 不同，需要把 demo 副本中的状态键重命名：

```bash
python - <<'PY'
import h5py

path = "data/pickcube_demo_128_wristcam/trajectory.h5"
with h5py.File(path, "a") as f:
    for name in f.keys():
        articulations = f[f"{name}/env_states/articulations"]
        if "panda" in articulations and "panda_wristcam" not in articulations:
            articulations.move("panda", "panda_wristcam")
print("remapped articulation keys")
PY
```

这一步只修改 `data/` 下的 demo 副本，不修改官方原始数据。

---

## 5. 回放生成点云

### 5.1 普通 Linux

```bash
python -m mani_skill.trajectory.replay_trajectory \
  --traj-path data/pickcube_demo_128_wristcam/trajectory.h5 \
  --use-env-states \
  --obs-mode pointcloud \
  --save-traj \
  --count 1
```

### 5.2 WSL2 + Dozen

如果主机使用本仓库的 WSL2 Dozen 补丁：

```bash
python tools/wsl2_dozen/run_maniskill_dozen.py \
  mani_skill/trajectory/replay_trajectory.py \
  --traj-path data/pickcube_demo_128_wristcam/trajectory.h5 \
  --use-env-states \
  --obs-mode pointcloud \
  --save-traj \
  --count 1
```

回放成功后生成：

```text
data/pickcube_demo_128_wristcam/trajectory.pointcloud.pd_joint_pos.physx_cpu.h5
data/pickcube_demo_128_wristcam/trajectory.pointcloud.pd_joint_pos.physx_cpu.json
```

---

## 6. 生成 Goal Bank

从回放轨迹中提取关键帧三路点云：

```bash
python tools/extract_goal_pointclouds.py \
  --traj-path data/pickcube_demo_128_wristcam/trajectory.pointcloud.pd_joint_pos.physx_cpu.h5 \
  --output-dir data/pickcube_goal_bank_128_wristcam_triton \
  --robot-state-key env_states/articulations/panda_wristcam \
  --frames 0,10,20,30,40,50,60,74 \
  --device cuda \
  --max-pre-sample 8192
```

生成目录：

```text
data/pickcube_goal_bank_128_wristcam_triton/
├── manifest.json
├── traj_0_frame_000.pt
├── traj_0_frame_010.pt
├── traj_0_frame_020.pt
├── traj_0_frame_030.pt
├── traj_0_frame_040.pt
├── traj_0_frame_050.pt
├── traj_0_frame_060.pt
└── traj_0_frame_074.pt
```

每个 `.pt` 文件包含：

```text
P_obj       [512, 3]
P_gripper   [256, 3]
P_env       [1024, 3]

M_obj       [512]
M_gripper   [256]
M_env       [1024]
```

点云已转换到 robot base frame。点数不足时使用 zero padding，并通过 mask 标记有效点。

如果另一台主机已经有可用的 Goal Bank，可以跳过第 3–6 节，直接训练。

---

## 7. 阶段配置

默认启用固定 Goal 模式：始终使用尾帧 `74`，不进行阶段切换。添加 `--no-fixed-goal` 后才启用下面的五阶段课程，关键帧为 `30 / 40 / 50 / 60 / 74`：

```python
PHASE_CONFIGS = [
    {
        "name": "approach",
        "goal_frame": 30,
        "relation_weight": 1.0,
        "threshold": 0.95,
    },
    {
        "name": "grasp",
        "goal_frame": 40,
        "relation_weight": 1.0,
        "threshold": 0.95,
    },
    {
        "name": "lift",
        "goal_frame": 50,
        "relation_weight": 1.0,
        "threshold": 0.95,
    },
    {
        "name": "transfer",
        "goal_frame": 60,
        "relation_weight": 1.0,
        "threshold": 0.95,
    },
    {
        "name": "place",
        "goal_frame": 74,
        "relation_weight": 1.0,
        "threshold": 0.95,
    },
]
```

阶段切换逻辑：

```text
当前阶段 relation reward >= threshold
连续 3 步
→ 切换到下一阶段
→ 计数清零
→ 不允许回退
```

如果需要修改关键帧或阈值，请编辑：

```text
examples/baselines/ppo/ppo_goal_pointcloud.py
```

中的 `PHASE_CONFIGS`。

---

## 7.1 点云采样与 Goal 缓存

- CUDA 上使用 Triton FPS，CPU 上使用 PyTorch 回退实现；
- Goal Bank 提取和训练使用同一套采样代码；
- 固定 Goal 的神经网络特征和关系分量会缓存，避免每个 step 重复计算；
- 官方奖励 + 固定 Goal 时直接跳过关系奖励计算；
- 停滞惩罚权重为 `0` 时不创建 target critic，也不做额外价值前向；
- 切换阶段或 reset 时，阶段门控仍按原逻辑重置。

---

## 8. 训练命令

### 8.1 CPU / WSL2

当前 WSL2 Dozen 环境建议使用 CPU：

```bash
python examples/baselines/ppo/ppo_goal_pointcloud.py \
  --exp-name pickcube_goal_pcd_cpu \
  --sim-backend physx_cpu \
  --total-timesteps 10000 \
  --num-steps 50 \
  --num-envs 1 \
  --num-minibatches 1 \
  --update-epochs 4 \
  --sensor-size 128 \
  --learning-rate 3e-4 \
  --relation-reward-scale 1.0 \
  --reward-scale 1.0 \
  --log-interval 1
```

WSL2 + Dozen：

```bash
python tools/wsl2_dozen/run_maniskill_dozen.py \
  examples/baselines/ppo/ppo_goal_pointcloud.py \
  --exp-name pickcube_goal_pcd_cpu \
  --sim-backend physx_cpu \
  --total-timesteps 10000 \
  --num-steps 50 \
  --num-envs 1 \
  --num-minibatches 1 \
  --update-epochs 4 \
  --sensor-size 128 \
  --learning-rate 3e-4 \
  --relation-reward-scale 1.0 \
  --reward-scale 1.0 \
  --log-interval 1
```

### 8.2 GPU

在支持 CUDA 的主机上：

```bash
python examples/baselines/ppo/ppo_goal_pointcloud.py \
  --exp-name pickcube_goal_pcd_gpu \
  --sim-backend physx_cuda \
  --cuda \
  --total-timesteps 100000 \
  --num-steps 50 \
  --num-envs 16 \
  --num-minibatches 4 \
  --update-epochs 4 \
  --sensor-size 128 \
  --learning-rate 3e-4 \
  --relation-reward-scale 1.0 \
  --reward-scale 1.0 \
  --log-interval 1
```

`num-envs` 需要根据显存调整。点云渲染和点云编码都会占用较多显存，建议从 `8` 或 `16` 开始。

### 8.3 周期性评估视频与 checkpoint

设置 `--eval-interval` 后，每 N 个 iteration 会自动跑一次确定性评估并保存 MP4；设置 `--checkpoint-interval` 后，每 N 个 iteration 保存一次模型：

```bash
--eval-interval 25
--eval-max-steps 50
--eval-video-fps 30
--checkpoint-interval 25
```

视频保存到：

```text
runs/<exp-name>/eval_videos/iteration_XXXXXX_step_XXXXXX.mp4
```

周期模型保存到：

```text
runs/<exp-name>/checkpoints/ckpt_iter_XXXXXX.pt
```

### 8.4 Smoke Test

先跑 32 步，确认数据、奖励和反向传播正常：

```bash
python examples/baselines/ppo/ppo_goal_pointcloud.py \
  --exp-name smoke_goal_pcd \
  --sim-backend physx_cpu \
  --total-timesteps 32 \
  --num-steps 16 \
  --num-envs 1 \
  --num-minibatches 1 \
  --update-epochs 1 \
  --sensor-size 128
```

WSL2 + Dozen 的 smoke test：

```bash
python tools/wsl2_dozen/run_maniskill_dozen.py \
  examples/baselines/ppo/ppo_goal_pointcloud.py \
  --exp-name smoke_goal_pcd \
  --sim-backend physx_cpu \
  --total-timesteps 32 \
  --num-steps 16 \
  --num-envs 1 \
  --num-minibatches 1 \
  --update-epochs 1 \
  --sensor-size 128
```

---

## 9. 训练输出

模型保存位置：

```text
runs/<exp-name>/final_ckpt.pt
runs/<exp-name>/checkpoints/ckpt_iter_XXXXXX.pt
```

周期性评估视频：

```text
runs/<exp-name>/eval_videos/iteration_XXXXXX_step_XXXXXX.mp4
```

日志中主要关注：

```text
reward
total_reward
task
relation
value_penalty
value_improvement
stagnation_ready
phase_0_approach
phase_1_grasp
phase_2_lift
phase_3_transfer
phase_4_place
success_once
policy_loss
value_loss
kl
clipfrac
fps
```

示例：

```text
iteration=1 step=16 reward=0.2102 total_reward=0.2102 task=0.0000 relation=0.2102 value_penalty=0.0000 phase_0_approach=1.000 phase_1_grasp=0.000 phase_2_lift=0.000 phase_3_transfer=0.000 phase_4_place=0.000
iteration=2 step=32 reward=0.2123 total_reward=0.2123 task=0.0000 relation=0.2123 value_penalty=0.0000 phase_0_approach=1.000 phase_1_grasp=0.000 phase_2_lift=0.000 phase_3_transfer=0.000 phase_4_place=0.000
```

---

## 10. 价值停滞惩罚

脚本使用 EMA target critic 估计 \(V_{\bar\theta}(s,g)\)，并对最近 \(K\) 步内每一步的价值停滞量累加惩罚：

\[
p_t^{(K)}
=
-\lambda
\sum_{i=t-K+1}^{t}
\max
\left(
0,
\epsilon-
[V_{\bar\theta}(s_i,g)-V_{\bar\theta}(s_{i-1},g)]
\right)
\]

特点：

- 只惩罚，不额外奖励价值上升；
- 不需要高 relation reward 门控；
- phase 切换时重置价值历史；
- episode reset 时重置价值历史；
- 前 `value_stagnation_warmup_steps` 步不启用；
- target critic 使用 EMA 更新。

相关参数：

```text
--value-stagnation-weight 0.2
--value-stagnation-window 5
--value-stagnation-epsilon 0.05
--value-stagnation-warmup-steps 10000
--target-update-tau 0.005
```

将 `--value-stagnation-weight` 设为 `0` 可关闭该惩罚。

---

## 11. 关键参数

| 参数 | 含义 |
|---|---|
| `--goal-bank-dir` | Goal Bank 路径 |
| `--fixed-goal` | 固定使用尾帧 Goal；`--no-fixed-goal` 启用五阶段课程 |
| `--sensor-size` | 两个相机的分辨率 |
| `--sim-backend` | `physx_cpu` 或 `physx_cuda` |
| `--cuda` | 是否使用 CUDA 训练网络 |
| `--num-envs` | 并行环境数 |
| `--num-steps` | 每次 rollout 的步数 |
| `--num-minibatches` | PPO minibatch 数 |
| `--update-epochs` | PPO 更新轮数 |
| `--relation-reward-scale` | 关系奖励权重 |
| `--official-reward` | 使用官方 `normalized_dense` 奖励，并关闭关系奖励 |
| `--reward-scale` | 奖励总缩放 |
| `--value-stagnation-weight` | 价值停滞惩罚权重，`0` 表示关闭 |
| `--value-stagnation-window` | 价值停滞检测窗口 \(K\) |
| `--value-stagnation-epsilon` | 最小价值改善阈值 |
| `--value-stagnation-warmup-steps` | 惩罚启用前的训练步数 |
| `--target-update-tau` | Target critic EMA 更新系数 |
| `--checkpoint-interval` | 每 N 个 iteration 保存一次 checkpoint，`0` 表示关闭 |
| `--eval-interval` | 每 N 个 iteration 录制一次评估视频，`0` 表示关闭 |
| `--eval-max-steps` | 单次评估视频最大步数 |
| `--eval-video-fps` | 评估视频帧率 |
| `--learning-rate` | 学习率 |
| `--total-timesteps` | 总训练步数 |

---

## 12. 测试

关系奖励测试：

```bash
python tools/test_relation_reward.py
```

阶段门控与奖励集成测试：

```bash
python tools/test_phase_gating.py
```

价值停滞惩罚测试：

```bash
python tools/test_value_stagnation.py
```

CUDA/CPU FPS 一致性测试：

```bash
python tools/test_pointcloud_sampling.py
```

WSL2 + Dozen：

```bash
python tools/wsl2_dozen/run_maniskill_dozen.py tools/test_phase_gating.py
```

---

## 13. 常见问题

### `KeyError: 'panda'`

原因是 demo 的 `env_states` 使用 `panda`，而环境使用 `panda_wristcam`。

按第 4 节重命名 articulation 状态键：

```text
panda → panda_wristcam
```

### Vulkan / Dozen 警告

WSL2 Dozen 环境下出现以下警告通常不影响运行：

```text
dzn is not a conformant Vulkan implementation
VK_KHR_external_memory_capabilities is not available
```

只要最终出现：

```text
Replayed 1 episodes, 1/1=100.00% demos saved
```

即表示回放成功。

### `panda_wristcam is not in the task's list of supported robots`

这是预期警告。`PickCube-v1` 的 `SUPPORTED_ROBOTS` 列表没有显式包含 `panda_wristcam`，但当前任务逻辑可以正常运行。

### Pylance 报缺少 `torch` 或 `gymnasium`

通常是 VS Code 使用了错误的 Python 解释器。请选择 ManiSkill 的 Conda 环境：

```text
~/miniconda3/envs/maniskill/bin/python
```

### 训练速度很慢

可以尝试：

- 将 `--sensor-size 128` 改为 `128`；
- 减少 `P_env` 点数；
- 减少 `--num-envs`；
- 使用 GPU；
- 降低 Point Cloud Encoder 的 feature dimension。

---

## 14. 当前限制

- 当前脚本主要面向 `PickCube-v1`；
- 尚未集成独立 evaluation 和视频录制；
- 尚未接入 VLM 或 SAM；
- `P_env` 当前包含桌子、地面和机器人手臂，暂未拆分 static environment 与 robot；
- 关系奖励使用固定 `w_GO/w_OE/w_GE`，暂未按阶段调整权重。
