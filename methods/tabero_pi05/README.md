# Tabero-style PI0.5 + Dual Xense

本目录保存 2026-08-17 已运行实验的最小可复现代码快照。它实现 raw tactile images as
additional image streams，不包含 Tabero 完整的 Force/Field adapter 或 force supervision。

## 目录

```text
openpi_overlay/       相对 openpi commit bd70b8f 的本地工作文件快照
tabero_overlay/       相对 Tabero commit ed693d2 的数据准备、真机评估与训练文档
dataset_metadata/     30-episode 训练视图的 metadata，不包含 parquet/video
assets/               PI0.5 归一化统计
```

`openpi_overlay/` 保留 OpenPI 相对路径，可以覆盖到对应基线 checkout。该快照是当时本地
工作树的完整相关文件，除了 `pi05_tabero_xense_lora` 外还包含同一工作树中的 Piper
实验配置；复现实验时应明确选择配置名 `pi05_tabero_xense_lora`。

## 复现顺序

1. checkout OpenPI `bd70b8f` 和 Tabero `ed693d2`。
2. 将两个 overlay 分别复制到对应仓库根目录。
3. 按 `tabero_overlay/docs/PI05_XENSE_LORA_TRAINING.zh-CN.md` 准备训练视图。
4. 将 `assets/norm_stats.json` 放到 OpenPI 配置所指的 asset 目录，或重新计算统计。
5. 使用 `pi05_tabero_xense_lora` 训练；数据路径、checkpoint 路径应改为当前机器路径。
6. 使用 `openpi_overlay/scripts/eval_pi05_xense_open_loop.py` 做开环检查，使用
   `tabero_overlay/scripts/eval_pi05_xense_piper_real.py` 做带急停的真机测试。

大型数据与权重不在 Git 中，见 [`../../artifacts/MANIFEST.md`](../../artifacts/MANIFEST.md)。
结果和证据边界见 [`../../docs/attempts.md`](../../docs/attempts.md)。

## 安全

真机脚本会直接连接 Piper 和双 Xense。首次测试必须使用实体急停、保守的单步限制，
先运行不执行动作的观察模式，并人工确认相机顺序、关节单位、夹爪单位和 home pose。
