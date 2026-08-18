# π0.5 + 双 Xense 触觉 LoRA 训练

本机训练端位于 `/home/shay/openpi`，Tabero 仓库负责准备数据视图。当前配置
`pi05_tabero_xense_lora` 使用以下输入：

- 前视 RGB、腕部 RGB；
- 左右 Xense RGB；
- 7 维 Piper state；
- 10 步、7 维动作块（20 Hz 下覆盖 0.5 秒）；
- 任务文本 `pick up the cup`。

模型内部保留 π0.5 的第三个机器人图像槽并将其 mask 关闭，所以配置中共有 5 个
图像槽，实际有效的是上述 4 路图像。

数据动作契约是绝对关节位置命令。适配器将前 6 维转换为相对当前 state 的 delta，
第 7 维夹爪命令保持绝对毫米值；推理输出会做逆变换。

## 已准备的数据

原始数据保持不变：

```text
/media/shay/LENOVO_USB_HDD/dataset/my_xense_dataset_av1_v3_without_01_028_029
```

OpenPI 训练视图：

```text
/home/shay/Tabero/benchmarks/datasets/piper_xense_cup_pi05
```

训练视图把删除轨迹后留下的稀疏 episode ID 连续重编号，只复制约 2.3 MB 的
Parquet/元数据，120 个 AV1 视频均软链接回原始数据。重建命令：

```bash
cd /home/shay/Tabero
/home/shay/openpi/.venv/bin/python scripts/prepare_xense_openpi_dataset.py \
  --source /media/shay/LENOVO_USB_HDD/dataset/my_xense_dataset_av1_v3_without_01_028_029 \
  --output /home/shay/Tabero/benchmarks/datasets/piper_xense_cup_pi05
```

输出目录必须不存在，以避免误覆盖已有数据。

## 归一化统计

统计文件已生成在：

```text
/home/shay/openpi/assets/pi05_tabero_xense_lora/tabero_piper_xense_cup/norm_stats.json
```

数据变化后重新计算：

```bash
cd /home/shay/openpi
uv run scripts/compute_norm_stats.py --config-name pi05_tabero_xense_lora
```

## 启动 LoRA 训练

```bash
cd /home/shay/openpi
mkdir -p /media/shay/LENOVO_USB_HDD/policy/openpi/logs
set -o pipefail

CUDA_VISIBLE_DEVICES=0 \
XLA_PYTHON_CLIENT_MEM_FRACTION=0.90 \
uv run scripts/train.py pi05_tabero_xense_lora \
  --exp-name=xense_cup_lora_v1 \
  --overwrite \
  --no-wandb-enabled \
  2>&1 | tee /media/shay/LENOVO_USB_HDD/policy/openpi/logs/xense_cup_lora_v1.log
```

默认 batch size 为 8、训练 10,000 step、每 1,000 step 保存一次。checkpoint 位于
`/media/shay/LENOVO_USB_HDD/policy/openpi/checkpoints/pi05_tabero_xense_lora/xense_cup_lora_v1/`。
终端日志位于 `/media/shay/LENOVO_USB_HDD/policy/openpi/logs/xense_cup_lora_v1.log`。若启用
Weights & Biases，删掉 `--no-wandb-enabled`。

`--overwrite` 会清空同名实验目录。再次训练时请换新的 `--exp-name`；续训则使用
相同实验名并将 `--overwrite` 换成 `--resume`。
