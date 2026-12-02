# Epoch 80 Cost-Q 离线校准诊断

**两个检查点均精确复现原有 5×96 步随机轨迹。Cost-Q 存在值误差；梯度非零或总体均值接近，并不等于价值已经校准。此处不新增算法性能结论。**

## 1. 原轨迹重放

每个检查点按其原有验证场景、checkpoint Actor、全局 GCN 以及原 policy_noise_seed 重新产生动作，再执行已记录动作。两组全部 960 步中，重新产生动作、设备实际 Q、电压极值、区域 L1/L2 成本、voltage_cost、网损和 safety_cost_t 的最大绝对差均为 0；起点 MC 只有浮点求和顺序舍入差。原项目与 runtime 的 77 个文件逐个通过冻结哈希核验。

## 2. 数值结果

Bias 为预测减已实现 MC。MC 使用真实 safety_cost_t，gamma=.9，回合终止后取零。Q 是在线、未乘 λ 的联合 Cost-Q。

| 检查点 | 范围 | N | Q 均值 | MC 均值 | Bias | MAE | Pearson | 负 Q 个数 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| P0 λ30 / 初始α.05 | 起点 | 5 | 0.0002551565 | 0.0005443438 | -0.0002891873 | 0.0004830879 | 0.8596 | 3/5 |
| P0 λ30 / 初始α.05 | 全时刻 | 480 | 0.001276608 | 0.001285619 | -9.011158e-06 | 0.0006754057 | 0.7491 | 95/480 |
| P0 λ1 / 初始α.2 | 起点 | 5 | 0.00232038 | 0.001217967 | +0.001102414 | 0.001179441 | 0.2850 | 0/5 |
| P0 λ1 / 初始α.2 | 全时刻 | 480 | 0.004207705 | 0.003422065 | +0.0007856401 | 0.00128285 | 0.8250 | 9/480 |

全时刻误差 Q−MC 的分位数：

| 检查点 | P5 | 中位数 | P95 |
|---|---:|---:|---:|
| λ30 / 初始α.05 | -0.001211001 | -0.0001920675 | +0.001710242 |
| λ1 / 初始α.2 | -0.001591951 | +0.0007502797 | +0.003360779 |

## 3. 可以怎样解释

λ30/α.05 的起点预测有 3/5 为负，全时刻有 95/480 为负。安全成本非负，因此负的期望回报预测是可确认的值近似问题；但不能仅凭该标量误差判定 Actor 对动作的梯度方向错误。全时刻平均 Bias 仅约 −9.0e−6，仍伴随 .000675 的 MAE 和明显局部误差，不能把均值接近写成校准完成。

λ1/α.2 在所存随机轨迹上总体高估。两检查点策略与状态动作分布不同，并同时改变 λ、初始 α，所以较小的原始 MAE 不能单独证明某组 Cost 模型更优。当前 λ30/α.05 起点已实现 MC 均值低于预算，且双变量更新使用训练回放分布；本报告不据此推断应该继续提高 λ。预算对应回合起点，不能拿全时刻 Q/MC 平均值套用起点约束。

## 4. 模型语义与限制

采用原 joint_cost_for_actor、原 GlobalBusGCNEncoder、原 agent_node_features_from_obs_list，并显式传 env.observation_bus_counts。R1 CostMixer 的原实现 ctx_dim=0、ctx=None，额外 cost_time_context 关闭；不注入 reward context 或未来特征。每步 Q 在 env.step 之前计算，全部网络 eval，禁用梯度，严格加载 state_dict，无 optimizer 或训练。

每组只有五条随机轨迹，MC 是带噪声的单次实现而非无噪声条件期望；全时刻样本强相关。Pearson/Spearman 仅描述性使用，不作独立样本显著性推断。没有使用确定性动作回报替代随机策略校准。逐母线完整电压向量未保存在原 trace；本诊断逐项核验的是原 trace 可核验的电压极值及区域成本。

## 5. 文件

- 独立脚本：[analyze_cost_calibration.py](../analyze_cost_calibration.py)
- p0_compact_safety30_alpha005 完整逐时刻诊断：[cost_calibration_p0_safety30_alpha005_epoch080.json](cost_calibration_p0_safety30_alpha005_epoch080.json)
- p0_compact256 完整逐时刻诊断：[cost_calibration_p0_lambda1_epoch080.json](cost_calibration_p0_lambda1_epoch080.json)
- 两组汇总与原始结果哈希：[cost_calibration_epoch080_comparison.json](cost_calibration_epoch080_comparison.json)
