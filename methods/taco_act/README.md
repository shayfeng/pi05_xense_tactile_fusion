# TacO / Paper1 中文复现发布包

本目录提供一个可运行的 TacO 风格视触觉 ACT（Action Chunking with
Transformers）训练与部署实现，面向 Paper1 任务复现。发布包包含：

- B0：仅使用视觉输入的 ACT 策略检查点；
- B1：使用视觉和 Xense 双路触觉输入的 ACT 策略检查点；
- 数据审计、缓存、训练、离线评估和 Piper 真机 rollout 脚本；
- 训练配置、硬件依赖说明、内置 Piper SDK 和 Xense SDK 使用提示。

原始数据集、生成的 HDF5 缓存、Xense 厂商 SDK 和 Python 虚拟环境未随包分发。
Piper SDK 和 `python-can` 源码已放在 `vendor/` 中，rollout 脚本会优先使用它们。
示例任务为“将红色橡胶滴管放入塑料杯”。这是工程/调试性质的独立复现，
不应直接作为正式泛化基准结果。

## 目录结构

```text
checkpoints/                  已训练的 B0、B1 检查点
configs/                      训练与审计配置（YAML）
scripts/                      训练、检查、部署和离线评估脚本
src/paper1_taco/              Python 源码与 paper1-taco 命令行工具
docs/                         Piper、相机、Xense SDK 硬件说明
vendor/piper_sdk/             随包提供的 Piper Python SDK 源码
vendor/python_can/            随包提供的 python-can 源码
xensesdk/README.txt           Xense SDK 安装和示例提示
```

## 环境安装

建议使用 Python 3.10 或 3.11，并安装与显卡驱动匹配的 CUDA 版 PyTorch：

```bash
cd TacO_release
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

项目依赖包括 PyTorch、torchvision、OpenCV、HDF5、NumPy、PyYAML、
Matplotlib 和 tqdm。GPU 环境请在可编辑安装前后安装对应 CUDA 版本的
`torch`/`torchvision`。

真机部署还需要：

- Piper SDK 所需的 Python 基础依赖（默认使用 `vendor/piper_sdk/`）；
- `can-utils` 以及已配置的 `can0` CAN 接口；
- Piper 机械臂和两路 RGB 相机；
- Xense SDK、USB 权限和两只触觉传感器（仅 B1 需要）。

详细硬件检查见 [`docs/HARDWARE_SETUP.md`](docs/HARDWARE_SETUP.md)，Xense
安装见 [`docs/XENSE_SDK_REQUIRED.md`](docs/XENSE_SDK_REQUIRED.md)。Xense SDK
不包含在本发布包中；若未安装在发布目录下的 `xensesdk/`，运行 B1 时通过
`--xense-sdk-dir` 指定其路径。

如果需要使用与机器人固件匹配的外部 Piper SDK，可在启动 rollout 前设置
`TACO_PIPER_SDK_DIR`（该目录应直接包含 `piper_sdk/`）；也可用
`TACO_PYTHON_CAN_DIR` 指定直接包含 `can/` 的 `python-can` 目录。

## 先检查检查点（无需硬件）

```bash
export PYTHON_BIN=python
export PYTHONPATH="$PWD/src:$PWD/scripts"

"$PYTHON_BIN" scripts/rollout_xense_vision_act.py \
  --checkpoint checkpoints/B0_xense_vision_act_best.pt --check-only

"$PYTHON_BIN" scripts/rollout_xense_daimon_act.py \
  --checkpoint checkpoints/B1_xense_daimon_act_best.pt --check-only
```

若出现 Transformer nested-tensor warning，可忽略。

## 数据审计、缓存与训练

数据集需要是符合配置约定的 LeRobot 数据。数据集和产物目录建议分开，
缓存会由脚本自动审计并构建：

```bash
export PYTHONPATH="$PWD/src"

python -m paper1_taco audit \
  --config configs/xense_vision_act.yaml \
  --dataset-root /path/to/my_xense_dataset_av1_v3_without_01_028_029

python -m paper1_taco prepare \
  --config configs/xense_vision_act.yaml \
  --dataset-root /path/to/my_xense_dataset_av1_v3_without_01_028_029 \
  --artifacts-root "$PWD/artifacts/xense_vision_act"
```

也可以直接使用封装好的训练脚本（默认进行完整训练）：

```bash
export PYTHON_BIN=python

bash scripts/train_xense_vision_act.sh \
  /path/to/my_xense_dataset_av1_v3_without_01_028_029 \
  "$PWD/artifacts/xense_vision_act"

bash scripts/train_xense_daimon_act.sh \
  /path/to/my_xense_dataset_av1_v3_without_01_028_029 \
  "$PWD/artifacts/xense_daimon_act"
```

B0 不读取触觉；B1 读取 `tactile_left` 和 `tactile_right` 两路 Xense
流。配置中的完整训练为 100,000 steps。快速验证代码可使用
`configs/smoke.yaml` 和 `paper1-taco make-synthetic` 生成小型合成数据集。

## 离线评估

下面的命令在已准备好的 HDF5 缓存上回放 B1，不连接 Piper 或 Xense：

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts"
python scripts/open_loop_xense_daimon_act.py \
  --checkpoint checkpoints/B1_xense_daimon_act_best.pt \
  --cache-dir /path/to/artifacts/xense_daimon_act/cache \
  --episode 0 --start-frame 0 --max-frames 300 \
  --plot --output-dir results/open_loop/B1_xense_daimon_act
```

该评估用于观察回放和动作误差分析，不代表物理闭环成功率。

## Piper 真机 rollout

首次测试请保守设置速度/步长并保持实体急停可用。脚本启动时记录当前关节
姿态作为复位姿态；键盘控制如下：

- `s`：开始一个 episode；
- `e`：停止 episode，但不移动到复位姿态；
- `r`：平滑返回启动姿态并保持使能；
- `q`：平滑返回启动姿态、退出并关闭机械臂。

### B0 视觉基线

```bash
mkdir -p results/rollout_logs
export PYTHON_BIN=python
export PYTHONPATH="$PWD/src:$PWD/scripts"

"$PYTHON_BIN" scripts/rollout_xense_vision_act.py \
  --checkpoint checkpoints/B0_xense_vision_act_best.pt \
  --can-interface can0 \
  --rate 20 --max-step-deg 1 --max-seconds 45 \
  --log-csv results/rollout_logs/B0_rollout.csv \
  --execute
```

### B1 Xense 视触觉策略

```bash
"$PYTHON_BIN" scripts/rollout_xense_daimon_act.py \
  --checkpoint checkpoints/B1_xense_daimon_act_best.pt \
  --can-interface can0 \
  --xense-sdk-dir /path/to/xensesdk \
  --rate 20 --max-step-deg 1 --max-seconds 45 \
  --log-csv results/rollout_logs/B1_rollout.csv \
  --execute
```

默认 Xense 序列号为左 `OG000692`、右 `OG000691`。相机自动识别不正确时，
通过 `--front-camera /dev/videoN --wrist-camera /dev/videoM` 显式指定。首次
硬件测试不要使用 `--auto-start`。

策略状态/动作维度为 7（6 个关节弧度 + 夹爪毫米），夹爪范围为 `8–100 mm`。
程序会施加关节限位、单步限位并记录每一帧推理信息；CSV 包含原始动作、平滑
指令、当前状态、夹爪值和延迟。视觉顺序为 `wrist, front`，B1 触觉顺序为
`tactile_left, tactile_right`。ACT action chunk 为 64，部署时执行首个预测
动作后重新规划。

## 命令行工具速览

安装后可使用 `paper1-taco`：

```bash
paper1-taco --help
paper1-taco make-synthetic --output /tmp/taco-synthetic --overwrite
paper1-taco formal-check --config configs/paper1_taco.yaml \
  --dataset-root /path/to/your/dataset
```

`audit` 用于检查数据模式、动作、时间戳、来源和视频质量；`prepare` 构建
确定性的 HDF5 缓存；`train` 训练 B0/B1；`evaluate` 进行离线动作块评估；
`compare` 比较 B0/B1 及触觉消融结果。

## 复现说明与限制

- 提供的两个检查点均完成 100,000 次训练更新；
- 数据集和缓存被刻意排除，需用户自行准备并确认许可；
- 真机运行依赖具体 Piper 固件、CAN、相机和 Xense USB/udev 配置；
- 请先执行 `--check-only`，再进行不带 `--execute` 的观察测试，最后才在
  有急停和安全边界的条件下执行真机动作。

发布清单见 [`RELEASE_MANIFEST.txt`](RELEASE_MANIFEST.txt)。

## 上传说明

两个检查点合计约 `2.1 GB`，均超过 GitHub 普通 Git 文件的 `100 MB` 限制。
仓库已通过 `.gitattributes` 将 `checkpoints/*.pt` 配置为 Git LFS；上传前需安装
并启用 Git LFS，同时确认目标托管平台的单文件大小和 LFS 存储配额。Piper SDK
和 python-can 为第三方源码，其许可证分别保留在对应 `vendor/` 子目录中。
# TacO-Xsense
