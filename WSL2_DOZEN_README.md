# ManiSkill WSL2 + Dozen 兼容与 RFCL 训练指南

本仓库在 ManiSkill 基础上增加了以下内容：

- `tools/wsl2_dozen/`：WSL2 下 SAPIEN + Dozen Vulkan 兼容层。
- `mani_skill/utils/common.py`：兼容 NumPy 数组和 PyTorch Tensor 的空元素判断。
- `examples/baselines/rfcl/rfcl_jax_compat.patch`：RFCL JAX 0.10 / NumPy 2 兼容补丁。
- `examples/baselines/rfcl/eval_pickcube_range.py`：扩大 PickCube 方块位置范围的评估脚本。

> 本仓库根目录的 `README.md` 是 ManiSkill 上游 README；WSL2 + Dozen 的安装和训练说明以本文件为准。

## 1. 环境要求

- Windows + WSL2 Ubuntu
- NVIDIA GPU，且 Windows 侧 NVIDIA 驱动支持 WSL2
- Dozen Vulkan ICD：`/usr/share/vulkan/icd.d/dzn_icd.json`
- Conda 或 Miniconda
- Python 3.11
- Git

如果目标主机是普通 Linux + NVIDIA 原生 Vulkan，而不是 WSL2 + Dozen，则不需要编译和启用兼容层，直接按 ManiSkill 官方方式运行即可。

## 2. 克隆仓库

```bash
git clone --branch wsl2-dozen-rfcl \
  https://github.com/SteveJeffreyHarris/ManiSkill-WSL2-Dozen.git

cd ManiSkill-WSL2-Dozen
```

如果仓库已经克隆：

```bash
cd ManiSkill-WSL2-Dozen
git switch wsl2-dozen-rfcl
git pull --ff-only
```

## 3. 安装系统依赖

```bash
sudo apt update

sudo apt install -y \
  build-essential \
  libvulkan-dev \
  vulkan-tools \
  git \
  python3-dev
```

确认 Dozen ICD 存在：

```bash
ls -l /usr/share/vulkan/icd.d/dzn_icd.json
```

如果文件不存在，需要先安装 Dozen Vulkan 驱动，否则 SAPIEN 可能报：

```text
vk::createInstanceUnique: ErrorIncompatibleDriver
```

可选检查：

```bash
vulkaninfo --summary
```

## 4. 编译 Dozen 兼容层

仓库不提交编译产物 `libdozen_compat.so`，需要在目标主机上编译。

如果已经安装 `libvulkan-dev`：

```bash
cd tools/wsl2_dozen

g++ -shared -fPIC -O2 -std=c++17 \
  dozen_compat.cpp \
  -o libdozen_compat.so \
  -lvulkan

cd ../..
```

也可以直接使用 SAPIEN 自带的 Vulkan 头文件。这种方式不需要 `libvulkan-dev`，也不需要链接 `-lvulkan`：

```bash
cd tools/wsl2_dozen

SAPIEN_INCLUDE=$(python -c "import sapien, os; print(os.path.join(os.path.dirname(sapien.__file__), 'include'))")

g++ -shared -fPIC -O2 -std=c++17 \
  -I"$SAPIEN_INCLUDE" \
  dozen_compat.cpp \
  -o libdozen_compat.so

cd ../..
```

编译后确认：

```bash
ls -lh tools/wsl2_dozen/libdozen_compat.so
```

仓库内的 Layer JSON 是模板：

```json
"library_path": "libdozen_compat.so"
```

Vulkan Loader 不会把相对路径解析到 JSON 所在目录，因此启动器 `run_maniskill_dozen.py` 会在运行时生成一个临时 manifest，把 `library_path` 写成了 `libdozen_compat.so` 的绝对路径，并临时设置 `VK_LAYER_PATH`。

因此不需要手动修改任何用户路径，也不需要设置 `LD_LIBRARY_PATH`。

## 5. 创建 Python 环境并安装 ManiSkill

```bash
conda create -n maniskill python=3.11 -y
conda activate maniskill

cd /path/to/ManiSkill-WSL2-Dozen

pip install -e .
pip install "jax[cuda12]==0.10.2"
```

验证 JAX GPU：

```bash
python -c "import jax; print(jax.__version__); print(jax.devices())"
```

应看到类似：

```text
0.10.2
[CudaDevice(id=0)]
```

如果只有 `CpuDevice`，说明安装的不是 CUDA 版 JAX。

## 6. 安装 RFCL JAX 并应用补丁

ManiSkill 仓库里的 `examples/baselines/rfcl/` 是入口和配置，真正的 RFCL JAX 实现在独立仓库 `rfcl_jax` 中。

```bash
cd examples/baselines/rfcl

git clone https://github.com/StoneT2000/rfcl.git rfcl_jax

git -C rfcl_jax apply --check ../rfcl_jax_compat.patch
git -C rfcl_jax apply ../rfcl_jax_compat.patch

pip install -e rfcl_jax
```

`rfcl_jax_compat.patch` 只包含 4 个文件的修改差异，不包含完整文件：

```text
rfcl/agents/base.py
rfcl/agents/sac/loss.py
rfcl/agents/sac/sac.py
rfcl/data/dataset.py
```

补丁主要修复：

- 新版 JAX 将 `jax.tree_map` 移动到 `jax.tree_util.tree_map`。
- NumPy 2.0 移除 `np.float_`，改为 `np.float64`。

验证安装：

```bash
python -c "import rfcl; print(rfcl.__file__)"
```

## 7. 下载 PickCube Demonstrations

回到仓库根目录：

```bash
cd /path/to/ManiSkill-WSL2-Dozen

python -m mani_skill.utils.download_demo PickCube-v1
```

数据保存到：

```text
~/.maniskill/demos/PickCube-v1/
```

## 8. 处理 Demonstrations

WSL2 + Dozen 环境下必须通过兼容启动器运行：

```bash
python tools/wsl2_dozen/run_maniskill_dozen.py \
  mani_skill/trajectory/replay_trajectory.py \
  --traj-path ~/.maniskill/demos/PickCube-v1/motionplanning/trajectory.h5 \
  --use-first-env-state \
  -c pd_joint_delta_pos -o state \
  --save-traj --count 5
```

成功标志：

```text
Replayed 5 episodes, 5/5=100.00% demos saved
```

检查生成文件：

```bash
ls -lh ~/.maniskill/demos/PickCube-v1/motionplanning/
```

当前版本通常生成：

```text
trajectory.state.pd_joint_delta_pos.physx_cpu.h5
```

不同 ManiSkill 版本可能生成 `trajectory.state.pd_joint_delta_pos.cpu.h5`，请使用实际文件名。

## 9. 先运行 1000 步 Smoke Test

```bash
cd examples/baselines/rfcl

XLA_PYTHON_CLIENT_PREALLOCATE=false \
python ../../tools/wsl2_dozen/run_maniskill_dozen.py \
  train.py configs/base_sac_ms3.yml \
  logger.exp_name=rfcl-PickCube-v1-smoke-test \
  logger.wandb=False \
  seed=42 \
  train.num_demos=5 \
  train.steps=1000 \
  sac.num_seed_steps=100 \
  env.num_envs=1 \
  eval_env.num_envs=1 \
  env.env_id=PickCube-v1 \
  train.dataset_path="~/.maniskill/demos/PickCube-v1/motionplanning/trajectory.state.pd_joint_delta_pos.physx_cpu.h5"
```

Stage 1 和 Stage 2 都正常启动且退出码为 0 后，再运行完整训练。

## 10. 完整训练

```bash
cd examples/baselines/rfcl

XLA_PYTHON_CLIENT_PREALLOCATE=false \
python ../../tools/wsl2_dozen/run_maniskill_dozen.py \
  train.py configs/base_sac_ms3.yml \
  logger.exp_name=rfcl-PickCube-v1-state-5-42-walltime_efficient \
  logger.wandb=False \
  seed=42 \
  train.num_demos=5 \
  train.steps=1_000_000 \
  env.num_envs=1 \
  eval_env.num_envs=1 \
  env.env_id=PickCube-v1 \
  train.dataset_path="~/.maniskill/demos/PickCube-v1/motionplanning/trajectory.state.pd_joint_delta_pos.physx_cpu.h5"
```

这里使用：

```text
env.num_envs=1
eval_env.num_envs=1
```

原因是 Dozen 兼容补丁只在主进程生效，多进程子进程可能丢失 Vulkan Layer 配置。

## 11. 输出位置

```text
examples/baselines/rfcl/exps/rfcl-PickCube-v1-state-5-42-walltime_efficient/
```

主要文件：

```text
models/latest.jx
models/stage_1.jx
stage_1_videos/
stage_2_videos/
logs/
```

## 12. 可选：评估更大的方块位置范围

`eval_pickcube_range.py` 可以在不修改 ManiSkill 源码的情况下扩大方块 xy 随机范围，目标位置范围保持不变。

例如测试 ±0.20m：

```bash
cd examples/baselines/rfcl

CUBE_HALF_SIZE=0.20 \
XLA_PYTHON_CLIENT_PREALLOCATE=false \
python ../../tools/wsl2_dozen/run_maniskill_dozen.py \
  eval_pickcube_range.py \
  rfcl_jax/scripts/collect_demos.py \
  exps/rfcl-PickCube-v1-state-5-42-walltime_efficient/models/latest.jx \
  num_envs=1 \
  num_episodes=100 \
  save_video=False \
  out=exps/rfcl-PickCube-v1-state-5-42-walltime_efficient/range_0.20
```

结果保存在：

```text
range_0.20/trajectory.h5
range_0.20/trajectory.json
```

## 13. 常见问题

### `ErrorIncompatibleDriver`

通常是没有通过 Dozen 启动器运行，或者 Dozen ICD 不存在。确认：

```bash
ls -l /usr/share/vulkan/icd.d/dzn_icd.json
```

并确保 replay 和训练都通过：

```text
tools/wsl2_dozen/run_maniskill_dozen.py
```

启动。

### `Failed to find a supported physical device`

检查 JAX 是否为 CUDA 版：

```bash
python -c "import jax; print(jax.devices())"
```

### `jax.tree_map` 不存在

说明没有应用 RFCL patch。重新执行：

```bash
git -C rfcl_jax apply --check ../rfcl_jax_compat.patch
git -C rfcl_jax apply ../rfcl_jax_compat.patch
```

### `numpy.ndarray has no attribute nelement`

说明没有使用本仓库的 `mani_skill/utils/common.py`，或者安装的是 PyPI 版 ManiSkill。请使用：

```bash
pip install -e .
```

从仓库根目录安装当前源码。

### patch 应用失败

如果上游 RFCL 已更新，patch 可能不再适用。需要基于新版 RFCL 重新生成或更新 `rfcl_jax_compat.patch`。

## 14. 已知限制

- Dozen 本身是实验性 Vulkan 实现。
- 当前兼容层不支持光追。
- 正式长时间训练建议使用原生 Linux + NVIDIA Vulkan 环境。
- 当前 RFCL 配置使用 state observation，不是 RGB 视觉策略。
