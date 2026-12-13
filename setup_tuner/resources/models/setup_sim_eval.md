# 调教性能模型评测

- 模型：`setup_sim_nn.json`
- 评测时间：2026-12-13T20:14:13
- 评测赛道：23 条（有独立遥测锚点的站；模型共覆盖 24 站，其余为几何推定锚点，无独立标签、不参与评分）
- 跳过：0 条（锚点数据不可用）
- 标签来源：simulate_lap_delta_ms（遥测锚定准静态物理仿真）
- **真实跑圈样本：0**

## 决策相关指标

| 指标 | 值 | 门槛 | 结论 |
|---|---|---|---|
| `fresh_local_mae_ms` | 66.4 | <=120.0 | PASS |
| `pairwise_acc` | 0.7936 | >=0.75 | PASS |
| `direction_agreement` | 1.0 | >=0.8 | PASS |
| `zero_bias_ms` | 0.0 | <=40.0 | PASS |

## 全部指标

| 指标 | 值 |
|---|---|
| `fresh_local_mae_ms` | 66.4 |
| `fresh_wide_mae_ms` | 143.23 |
| `pairwise_acc` | 0.7936 |
| `pairwise_acc_30_100ms` | 0.8386 |
| `n_pairs` | 1502 |
| `n_pairs_30_100ms` | 1140 |
| `direction_agreement` | 1.0 |
| `n_direction_checks` | 513 |
| `zero_bias_ms` | 0.0 |
| `raw_zero_bias_ms` | 54.71 |
| `train_val_mae_ms` | 90.63 |
| `train_val_mae_ms_local` | 49.82 |
| `model_tracks` | 24 |
| `model_samples` | 14400 |

## 说明

- `pairwise_acc` 是优化器每次「接受/拒绝候选」的实际上限：低于 0.5 等于掷硬币。
- `direction_agreement` 决定坐标上升能否朝正确方向走；只统计真实增益 ≥3 ms 的参数。
- 上表全部由**训练时未见过**的样本（不同随机种子）测得，不是训练集指标。
- 以下指标衡量对物理仿真器的保真度，不构成真实跑圈验证。
