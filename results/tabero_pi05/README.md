# Tabero-style PI0.5 结果

- `training.log`：10k-step LoRA 训练日志。
- `open_loop_step9999/`：训练集 episode 的开环 sanity check；不是 held-out 评估。
- `real_rollout/`：2026-08-17 初步真机运行、终端日志和输入对齐诊断图。

这些真机 CSV 没有人工 outcome label，因此不能从文件数量或轨迹长度推导 success rate。
汇总指标和当前结论见 [`../../docs/attempts.md`](../../docs/attempts.md)。
