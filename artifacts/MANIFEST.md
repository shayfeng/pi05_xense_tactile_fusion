# 大型产物清单

本仓库不把 checkpoint、完整数据集或原始视频提交到普通 Git。此清单记录当前已知产物，
便于后续迁移到 GitHub Release、Git LFS 或对象存储。路径是 2026-08-18 采集机器上的位置。

## TacO-style ACT checkpoints

源位置：`/media/shay/LENOVO_USB_HDD/policy/TacO_release/checkpoints/`

| 文件 | 大小 | SHA256 | 保存位置 |
|---|---:|---|---|
| `B0_xense_vision_act_best.pt` | 1,007,608,293 bytes | `d7a7d53def...`，完整值见 `methods/taco_act/checkpoints/SHA256SUMS` | [TacO-Xsense](https://github.com/shayfeng/TacO-Xsense) Git LFS |
| `B1_xense_daimon_act_best.pt` | 1,144,967,581 bytes | `2f95282963...`，完整值见 `methods/taco_act/checkpoints/SHA256SUMS` | [TacO-Xsense](https://github.com/shayfeng/TacO-Xsense) Git LFS |

## Tabero-style PI0.5

| 产物 | 本地位置 | 大小 / 内容 | Git 状态 |
|---|---|---|---|
| 原始 Xense 数据集 | `/media/shay/LENOVO_USB_HDD/dataset/my_xense_dataset_av1_v3_without_01_028_029` | 30 episodes 训练视图所引用的原始数据 | 未上传 |
| OpenPI 训练视图 | `/home/shay/Tabero/benchmarks/datasets/piper_xense_cup_pi05` | 30 episodes、12,709 frames、120 videos；视频软链接到原始数据 | 仅 metadata 入库 |
| step 5000 checkpoint | `/media/shay/LENOVO_USB_HDD/policy/openpi/checkpoints/pi05_tabero_xense_lora/xense_cup_lora_v1/5000` | 约 8.9 GB Orbax checkpoint | 未上传 |
| step 9999 checkpoint | `/media/shay/LENOVO_USB_HDD/policy/openpi/checkpoints/pi05_tabero_xense_lora/xense_cup_lora_v1/9999` | 约 8.9 GB Orbax checkpoint | 未上传 |
| 归一化统计 | `/home/shay/openpi/assets/pi05_tabero_xense_lora/tabero_piper_xense_cup/norm_stats.json` | 1,851 bytes | 已复制到 `methods/tabero_pi05/assets/` |

在上传 18 GB Orbax checkpoint 前，应先决定对象存储或 release 策略，并生成目录级 manifest
和 SHA256；不要直接把 checkpoint 目录加入普通 Git 历史。
