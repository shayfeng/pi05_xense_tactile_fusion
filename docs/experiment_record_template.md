# 实验记录模板

复制本模板并命名为 `YYYY-MM-DD_<experiment-id>.md`。

## 基本信息

- 实验 ID：
- 日期：
- 负责人：
- 路线 ID：
- Git commit：
- 数据集版本 / manifest：
- checkpoint / SHA256：

## 假设与唯一变量

- 假设：
- 相对对照组唯一改变的 component：
- 明确保持不变的设置：dataset、split、seed、camera、language、state、action、horizon、optimizer、steps。

## 配置

- Backbone：
- Tactile input / encoder / fusion：
- Train/val/test split：
- Seed：
- Training budget：
- Rollout protocol：
- Success criteria：

## 结果

| 指标 | 对照组 | 实验组 | 差值 | 样本量 / 置信区间 |
|---|---:|---:|---:|---:|
|  |  |  |  |  |

## 消融与诊断

- tactile zero：
- tactile shuffle：
- tactile frozen frame：
- no-contact / contact 分段：
- 失败案例：

## 结论边界

- 本实验支持的结论：
- 本实验不支持的结论：
- 下一步：
