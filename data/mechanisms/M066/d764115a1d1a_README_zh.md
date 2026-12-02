# 分区 A：8 个当前 cell 的训练物理曲线

## 范围与结论
- 仅开发训练日志：每个 cell 完整 200 epoch、每 epoch 96 步，共 1,600 个 epoch / 153,600 条已记录 transition。
- r2 S0 / S1 / P1_D0 / P1_D5 / P1_D6；r3 P1_D6 控制 / P1_D6_RCLR05 / P1_D6_AFLOOR03。
- D5 的权威训练日志来自 queued_D5_partitionA_seed689509_v3r2，而非主 dev_partitionA 目录；两者均属同一分区 A。
- r2/r3 D6 的 200 个 epoch 和 19,200 条 transition 在排除计时字段后科学字段 SHA256 完全一致。图 01/03 合并为 7 条独立轨迹；所有 CSV 保留 8 个身份，不能把 D6 控制当成额外独立 seed。
- 全部逐 epoch 主物理指标从 transition 重新聚合，与 epoch log 一致；逐步设备 ΔQ 已从 19 维实际 Q 与 previous Q 独立重算。输入文件写前写后 SHA256 一致。

## 文件
- 01_training_physical_overview_ma10.png：四个优先物理指标，7 条独立轨迹。
- 02_training_physical_raw_and_ma10.png：r2/r3 分栏，raw 淡线与滚动均线粗线共存，同一指标共用纵轴尺度。
- 03_training_safety_raw.png：严重违例与 PF 失败，raw 不平滑。
- training_physical_raw_by_epoch.csv：完整逐 epoch 原始物理值。
- training_physical_trailing_mean10_by_epoch.csv：10 epoch 后向均值；前 9 epoch 使用可用历史，实际窗口另列。
- training_epoch_scalars_complete_raw.csv：保留全部原 scalar 字段，嵌套字典/数组以 JSON 写入单元格。
- training_first20_last20_summary.csv：前 20 / 后 20 epoch 算术均值，用于描述训练走势。
- training_epoch_reconstruction_checks.csv：每个 epoch 从 transition 重建后的差值与通过状态。
- training_sources_manifest.csv / training_metric_definitions.csv / training_audit.json：来源、原文件哈希、单位/口径与审计。

## 解释限制
- 这些是包含探索动作的训练轨迹，不是确定性评估。训练后 20 epoch 均值不能替代 checkpoint 200 的 dev/holdout 评价，不能用作多 seed 显著性结论。
- identity 标记 CPU portable development、formal_evidence=false。当前任务没有训练、rollout 或重新评估，也没有读取或混入 holdout 结果、旧 v1/v2 或旧分区。
- 违例频率单位为 fraction，分母为 96 × 68 bus-time；图中未乘以 100。
- 平均越限幅度按全部正常潮流 bus-time 平均，包含未越限处的零，不能解释成“仅违例节点的平均越限”。
- active loss 为正常潮流步的平均 MW，不是能量 MWh。
- 设备 ΔQ 为每步每设备 |Q_t−Q_{t−1}| 的总和，单位 Mvar/epoch，包含 reset 到首步变化，不是全网净 Q 差，也不是 Mvarh。
- 全部 153,600 条已记录训练步的 PF 失败为 0；这包含重复的 D6 控制身份，且不代表电压违例为 0。
- command_clipping_count 与 inference_seconds 在日志缺失，保持空值；不填 0。command_saturation_count 不是实际执行裁剪次数。
- S0 优化 R0，RF 为 shadow score；其他 cell 优化 RF。raw scalar CSV 显式保留 reward_mode / rf_score_role，图中不混画不同定义的 actual_optimized_return。

## 后 20 epoch（181–200）物理均值
- r2_S0: 违例频率 0.033824；平均越限 0.00017330 p.u.；loss 0.233459 MW；设备 ΔQ 391.3177 Mvar/epoch。
- r2_S1: 违例频率 0.019953；平均越限 0.00008089 p.u.；loss 0.253063 MW；设备 ΔQ 387.5308 Mvar/epoch。
- r2_P1_D0: 违例频率 0.033563；平均越限 0.00016567 p.u.；loss 0.235512 MW；设备 ΔQ 389.8357 Mvar/epoch。
- r2_P1_D5: 违例频率 0.032292；平均越限 0.00015372 p.u.；loss 0.236613 MW；设备 ΔQ 389.7880 Mvar/epoch。
- r2_P1_D6: 违例频率 0.030928；平均越限 0.00014444 p.u.；loss 0.234036 MW；设备 ΔQ 389.3991 Mvar/epoch。
- r3_P1_D6: 违例频率 0.030928；平均越限 0.00014444 p.u.；loss 0.234036 MW；设备 ΔQ 389.3991 Mvar/epoch。
- r3_P1_D6_RCLR05: 违例频率 0.032054；平均越限 0.00016239 p.u.；loss 0.227938 MW；设备 ΔQ 390.5234 Mvar/epoch。
- r3_P1_D6_AFLOOR03: 违例频率 0.022419；平均越限 0.00008814 p.u.；loss 0.234156 MW；设备 ΔQ 385.9463 Mvar/epoch。

## 独立开发评估终点补表
- dev_final200_endpoint_metrics.csv：8 个 cell 已有 dev_compare_final200/summary.json 的全部终点指标，单独列 data_split=development_final200_evaluation，绝不使用训练 epoch 200 代替。
- 每个 cell 的 10 个 final_00…final_09 场景均完整 96 步；scene 身份/seed/profile 哈希跨 8 cell 相同，summary 均值与 episodes.json 独立重聚合一致。详细核验在 dev_final200_endpoint_audit.json。
- 此处 final200 仍是开发终点，不是独立 holdout；没有重新运行评估。

## 简短走势说明与视觉 QA
- 前 20 epoch 所有 cell 的物理曲线完全相同，与共同的随机探索 warm-up（start_steps=2000）一致，不能解释成 8 次独立重复。
- 后 20 epoch 的违例频率最低为 S1（0.019953），其次为 AFLOOR03（0.022419）；该窗口的最低 loss 为 RCLR05（0.227938 MW）。这些指标有权衡，训练轨迹不支持宣布唯一优胜者。
- 3 张 PNG 已逐张视觉检查通过；修正了分栏图顶端图例间距，标题、单位、图例和脚注均无裁切。
