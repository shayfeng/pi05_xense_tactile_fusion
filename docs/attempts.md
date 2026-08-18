# 已尝试方法与结果台账

更新时间：2026-08-18。

本页只记录本项目确实运行过的实验。论文中的报告数字和计划中的路线统一放在
[路线文档](pi05_xense_tactile_fusion_routes.md)，不混入本页的本地结果。

## 状态总览

| ID | 方法 | Backbone | 触觉输入 | 已完成 | 结果级别 | 状态 |
|---|---|---|---|---|---|---|
| A01 | TacO-style vision ACT | ACT | 无 | 100k-step 训练、checkpoint 打包 | 工程产物 | 已完成训练，待正式评估 |
| A02 | TacO-style dual-Xense ACT | ACT | 左/右 Xense RGB | 100k-step 训练、checkpoint 打包、离线/真机脚本 | 工程产物 | 已完成训练，待正式评估 |
| A03 | Tabero-style PI0.5 raw tactile image | PI0.5 + LoRA | 前视、腕部、左/右 Xense RGB | 10k-step 训练、训练集开环回放、初步真机 rollout | preliminary | 链路已跑通，收益未验证 |

## A01 / A02：TacO-style ACT

### 设置

- 任务：将红色橡胶滴管放入塑料杯。
- A01/B0：腕部与前视 RGB，不使用触觉。
- A02/B1：腕部、前视 RGB，再加入左右 Xense RGB。
- 模型：ACT，action chunk 64，状态/动作为 6 个关节弧度加 1 个夹爪毫米值。
- 两个 checkpoint 均完成 100,000 次训练更新。

### 已保存内容

- 完整训练、审计、缓存、离线评估与 Piper rollout 代码：
  [`methods/taco_act/`](../methods/taco_act/)。
- checkpoint 名称、大小与 SHA256：[`artifacts/MANIFEST.md`](../artifacts/MANIFEST.md)。
- 原始权重由已有的 Git LFS 仓库
  [shayfeng/TacO-Xsense](https://github.com/shayfeng/TacO-Xsense) 保存，本仓库不重复存放。

### 当前能得出的结论

代码与已训练模型可作为视觉/视触觉 ACT 的工程先导实验。当前快照没有统一的 held-out
切分、带 outcome label 的正式真机结果或 B0/B1 成功率表，因此不能据此声称触觉优于视觉。
此外，该实验 backbone 是 ACT，不是本仓库最终要对比的 PI0.5。

## A03：Tabero-style PI0.5 + 双 Xense RGB

这里的“Tabero-style”指沿用 raw tactile image 作为额外图像流的思路；本实验没有实现
Tabero 完整的 Force/Field adapter 和 force supervision，因此应对应路线中的 B1/E1，
不能写成对 Tabero 完整方法的复现。

### 设置

- Backbone：`pi05_base`，PaliGemma 2B LoRA + action expert 300M LoRA。
- 输入：前视 RGB、腕部 RGB、左 Xense RGB、右 Xense RGB、7 维 Piper state、任务文本。
- 图像槽：配置中保留 5 个槽，实际 4 路有效，未使用的机器人图像槽通过 mask 关闭。
- 动作：10 步 × 7 维，数据为绝对关节命令；前 6 维训练时转 delta，夹爪保持绝对毫米值。
- 数据：30 episodes、12,709 frames、120 videos、20 Hz，唯一任务为 `pick up the cup`。
- 训练：batch size 8，10,000 steps；保存了 step 5000 和 9999 checkpoint。
- 本地 OpenPI 基线：commit `bd70b8f`；Tabero 基线：commit `ed693d2`。

复现代码和数据契约见 [`methods/tabero_pi05/`](../methods/tabero_pi05/)。

### 训练

训练 loss 从 step 0 的 `0.1480` 降到 step 9900 的 `0.0035`。这表明优化过程正常收敛，
但训练 loss 本身不代表闭环任务成功，也不能证明模型实际利用了触觉。

原始训练日志保存在
[`results/tabero_pi05/training.log`](../results/tabero_pi05/training.log)。

### 开环 sanity check

step 9999 checkpoint 在训练视图 episode 29（source episode 32）上回放 300 frames。
这个评估明确是 training-set sanity check，没有 held-out split。

| 指标 | 首动作 | 有效 action chunk |
|---|---:|---:|
| q1–q6 MAE 范围 | 0.008°–0.373° | 0.008°–0.627° |
| gripper MAE | 1.622 mm | 2.012 mm |
| q1–q6 RMSE 范围 | 0.010°–0.646° | 0.010°–1.329° |
| gripper RMSE | 2.630 mm | 3.356 mm |

完整 JSON、逐帧 CSV 和图表位于
[`results/tabero_pi05/open_loop_step9999/`](../results/tabero_pi05/open_loop_step9999/)。

### 初步真机运行

2026-08-17 已完成四组安全/参数调试 rollout。日志可证明双 Xense 采集、PI0.5 服务、
Piper 客户端和动作下发链路跑通，但日志没有人工 outcome label，不应换算为成功率。

| 文件 | episodes | rows | 记录跨度 | 推理延迟中位数 | 说明 |
|---|---:|---:|---:|---:|---|
| `first_safe_run.csv` | 1 | 538 | 62.7 s | 109.80 ms | 首次安全运行；首帧含约 11.15 s 冷启动 |
| `run_h5.csv` | 1 | 2,237 | 145.0 s | 114.31 ms | action horizon/执行参数调试 |
| `run_h5_home.csv` | 2 | 2,451 | 日志跨 1,239.5 s | 118.08 ms | 包含回 home/重启间隔 |
| `run_h10_grip5.csv` | 1 | 19,756 | 1,145.6 s | 116.81 ms | horizon 10、gripper step 5 调试 |

原始 CSV、终端日志和相机/Xense 对齐诊断图位于
[`results/tabero_pi05/real_rollout/`](../results/tabero_pi05/real_rollout/)。

### 当前结论和缺口

已验证：数据转换、四路图像输入、LoRA 训练、checkpoint 恢复、开环推理和真机通信链路。

尚未验证：

- 与同数据、同 seed、同训练预算的 vision-only PI0.5 对照；
- held-out episode 或 held-out object 指标；
- 预定义成功判据下的正式真机 success rate；
- tactile shuffle、mask 或 zero ablation，用来证明策略确实使用触觉；
- gentle/firm force modulation，或 Tabero Force/Field + force supervision。

因此当前最准确的结论是“B1/E1 工程链路已跑通”，不是“raw tactile fusion 有效”。

## 下一轮最低可比实验

固定数据、split、seed、训练步数、LoRA rank、action horizon 和 rollout 初始条件，依次完成：

1. E0：vision-only PI0.5。
2. E1：当前 raw dual-Xense RGB。
3. E1 ablation：推理时 tactile zero / shuffle / frozen frame。
4. 每组至少报告 held-out 开环指标和带 outcome label 的真机成功率。

达到这些条件后，再进入 E2 TAP 和 E3 physical token，避免在基线尚未闭合时同时修改架构。
