# PI0.5 + Xense Tactile Fusion

本仓库用于持续归档 PI0.5 与 Xense 触觉融合的研究路线、实际尝试、代码快照和实验结果。
所有实验尽量遵循“一次只改变一个 tactile component”的原则，避免 encoder、fusion、
controller 同时变化后无法判断收益来源。

## 当前内容

| 方法 | 对应路线 | 当前状态 | 主要结论 |
|---|---|---|---|
| TacO-style ACT，视觉 B0 / 双 Xense B1 | E0/E1 的 ACT 先导实验 | 已训练并整理代码；未形成正式闭环成功率 | 两个模型均训练 100k steps，适合作为工程先导和数据链路检查，不是 PI0.5 主基线 |
| Tabero-style PI0.5 + raw Xense image | B1 / E1 | 已完成 10k-step LoRA、训练集开环 sanity check 和初步真机运行 | 证明四路图像链路可训练、可部署；尚不能证明触觉带来收益 |

更完整、带证据边界的记录见 [docs/attempts.md](docs/attempts.md)。

## 目录结构

```text
docs/
  pi05_xense_tactile_fusion_routes.md  路线对照与推荐实验顺序
  attempts.md                          已尝试方法及结论台账
  experiment_record_template.md        后续实验记录模板
methods/
  taco_act/                            TacO_release 可运行代码快照
  tabero_pi05/                         Tabero/OpenPI 双 Xense 适配代码快照
results/
  tabero_pi05/                         开环评估、图表和初步真机日志
artifacts/
  MANIFEST.md                          大型数据集和 checkpoint 清单
```

## 使用约定

1. 每次实验先在 `docs/attempts.md` 登记唯一 ID、唯一变量和评价范围。
2. 可复现代码放在 `methods/<method>/`；配置与代码保持在同一个快照中。
3. 小型统计、CSV、图表放在 `results/<method>/`，并明确它是训练集 sanity check、
   validation 还是正式真机评估。
4. 数据集、checkpoint、视频等大型文件不直接进入普通 Git，统一登记到
   `artifacts/MANIFEST.md`，需要发布时使用 GitHub Release、Git LFS 或对象存储。
5. 没有预先定义成功判据和人工 outcome label 的 rollout，不报告 success rate。

## 下一步

按路线文档依次建立可比的 PI0.5 实验：`E0 vision-only`、`E1 raw tactile image`、
`E2 TAP`、`E3 physical token`、`E4 temporal token`。其中 E0/E1 应先补齐相同数据切分、
seed、训练步数和正式真机成功率，现有 Tabero-style 结果仅作为链路验证。

## 来源与许可

- TacO 快照来自本地 `TacO_release`，原始独立仓库为
  [shayfeng/TacO-Xsense](https://github.com/shayfeng/TacO-Xsense)。
- Tabero 适配基于 [NathanWu7/Tabero](https://github.com/NathanWu7/Tabero)
  commit `ed693d2`；相关许可保存在快照目录。
- PI0.5 适配基于 [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi)
  commit `bd70b8f`；相关许可保存在快照目录。
