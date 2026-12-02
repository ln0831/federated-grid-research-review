# Case69 Round4：Twin-Q 与独立安全表示的配对实验

本轮沿用**九月原版 Case69 四区域 CI/EI SAC 主线**，先回答一个问题：**双奖励价值估计能否改善现有底座，并与已有效的独立 Cost 表示相容？**

本包只实施下列 2×2 对照。后续 G、F、S 改进见 [主线研究计划](MAINLINE_PLAN.md)；云端执行见 [中文操作任务书](CODEX_CLOUD_INSTRUCTIONS_ZH.md)。新一轮效果须由实际 200 轮训练与评价产生，历史结果和工程验收不代替 Round4 结果。

**当前状态：代码和 CPU 工程验收完成，20个正式模型尚未启动。** 本轮41项测试通过；11,136个真实训练步、23→24轮完整恢复、四格策略加载与8个评价检查回合通过。详细范围和原始证据见 [VERIFICATION.md](VERIFICATION.md)。

- 工作分支：`work/case69-twinq-mainline-20261126`。
- 父提交：`4df7611a3761f4fba00800f941fe286437b3fc7d`。
- 机器可读计划：[experiment_plan.json](experiment_plan.json)。实际种子、后端和文件身份由初始化后的 `plan_lock.json` 固定。

## 1. 为什么先做这一轮

[Round3 最终报告](../14_module_screening_20261115/evidence/cpu_20261116/final_report/REPORT_ZH.md)中，`S_independent` 相对匹配的 `ANCHOR000`，在三个新训练种子、五个留出日的确定性评价中：

| 指标 | 相对变化 | 解读 |
|---|---:|---|
| bus-time 越限频率 | −15.43% | 三个种子方向一致 |
| CVaR90 | −14.96% | 两个种子改善 |
| 有功网损 | −0.103% | 均值基本持平、略降 |
| 实际无功变化量 ΔQ | +1.57% | 仍有动作代价 |

这些结果支持继续研究独立安全表示；它们**不是相对原生 S0 的全指标胜出证明**。`S_independent` 同时改变表示来源、参数容量和梯度路径，尚不能把收益只归因于某一个机制。

## 2. 固定四格，不混入其他模块

| 配置 ID | 奖励价值估计 | 安全策略项 | 对应角色 |
|---|---|---|---|
| `SINGLE_ANCHOR` | 原单套 Reward Critic/Mixer | 关闭 | 本轮同协议底座 |
| `TWIN_ANCHOR` | 两套独立 Reward Critic/Mixer | 关闭 | 单独检验 Twin-Q |
| `SINGLE_S_INDEPENDENT` | 原单套 Reward Critic/Mixer | 独立 Cost 编码器＋原动态 λ | 复验 Round3 有效路线 |
| `TWIN_S_INDEPENDENT` | 两套独立 Reward Critic/Mixer | 同上 | 检验 Twin-Q 与安全表示的交互 |

四格共同保留 **Context＋Bus、原 CI/EI 结构、共享 α、R0、Q-only、外生 PV 有功、execution state 与 feasible interval**。区域图混合增强 `G` 和 Actor 联邦 `F` 均关闭；`G=off` 不代表关闭 Bus-GCN，也不代表取消原联合 MLP Mixer。安全关闭格的匹配 sidecar 不参与 Actor 安全约束。

本轮不加入分区温度、FiLM、Adam 跨区平均、净无功分配、Shared-X 图或电压门控。双估计作用于奖励价值链；安全成本定义、预算、Cost target 与乘子规则沿用原配方。

### 双 Q 在这里具体怎么计算

每一支独立计算 `Q_j = Mixer_j(CI_j) + Σ EI_j`，target 和 Actor 都在完整联合 Q 之后取 `min(Q_1, Q_2)`。两支 target 共用同一次采样的下一步联合动作；更新某一区 Actor 时，其他区仍使用原协议的 replay 动作。其他区 EI 虽然对该 Actor 的直接梯度为零，仍保留在 `min` 内，因为它们会影响选中哪一支。

两套局部 Critic、完整 Mixer、target、Adam 状态和学习率调度器独立；Bus 编码器共享，两个完整 Q 的 TD 均方误差取平均后更新。这控制共享表示的梯度规模，同时使各 head 的原始 MSE 梯度减半，不能将其视作与未平均损失数值完全相同。第一支及 Actor 使用原角色初始化；第二支用不同的角色种子，两支扩展的 Bus 输入列同样从零开始。

`reward_critic_diagnostics.jsonl` 记录实际初始化身份、完整 Q 分歧、较小分支占比、两支 TD loss、首次参数更新和学习率。Q 分歧是诊断量，不能单独当作过估计已消除的证据。完整续训状态保存第二支及其 target、优化器、调度器，并拒绝将单 Q 断点当成双 Q 断点恢复。

## 3. 训练和评价预算

| 阶段 | 任务 | 正式模型数 | 环境训练步 |
|---|---|---:|---:|
| 开发 | 四格 × 两个全新共同训练种子 | 8 | 153,600 |
| 确认 | 全部四格 × 三个全新共同训练种子 | 12 | 230,400 |
| **合计** | 每个模型 200 轮 × 96 步 | **20** | **384,000** |

- warmup 为 2,000 步，包含在每模型 19,200 步内。
- 200 轮为正式比较终点；中途曲线用于解释训练变化，不从各配置不同轮次挑最好值组成主结果。
- 五个新留出日的生成身份预先登记。它们来自同一合成曲线生成器，不能称为外部真实数据。
- 主评价为确定性 `k=0`；`k=0.5/1` 保留为噪声敏感性评价。种子、场景及重复噪声以 `plan_lock.json` 与 `inputs/scene_registration.json` 为准。
- 每个训练种子先汇总共同场景，再按相同种子配对。场景数和重复评价数不计作独立训练种子。
- 工程验证、评价、失败重试分别记账；384,000 是计划内正式训练步，不是包含所有操作的费用上限。

计划另设最多 4 次额外正式训练尝试，按整次 19,200 步保守预留后上限为 460,800 步；工程验证累计上限为 30,000 步。具体计费及未完成段以实际账目为准。

## 4. 这轮必须给出什么答案

除了四格指标表，还要报告以下配对差值。除 Return 外，所列风险、网损和动作指标通常越低越好。

1. `TWIN_ANCHOR − SINGLE_ANCHOR`：Twin-Q 在无安全项底座上的作用。
2. `TWIN_S_INDEPENDENT − SINGLE_S_INDEPENDENT`：Twin-Q 在安全路线上的作用。
3. 两种奖励估计下，各自的“有 S − 无 S”差值。
4. 交互项：上面第 2 项减去第 1 项，判断两项改动是否相容。

同时保留越限频率、平均越限深度、CVaR90、网损、实际 ΔQ、峰值动作和潮流失败记录。不能只用 Return 或某一个最优种子决定主线。

## 5. 云端运行入口

完整可复制步骤、后端选择、恢复与 GitHub 备份见 [CODEX_CLOUD_INSTRUCTIONS_ZH.md](CODEX_CLOUD_INSTRUCTIONS_ZH.md)。

| 入口 | 用途 |
|---|---|
| `round4_plan.py` | 预登记四格、训练种子、场景与任务身份 |
| `round4_preflight.py` | 真实参数、张量/梯度、物理路径和完整状态恢复验收 |
| `round4_queue.py` | 开发/确认队列、状态、续跑与尝试账目 |
| `round4_evaluate.py`、`round4_analysis.py` | 统一 CPU 参考评价、逐种子比较及 2×2 交互分析 |
| `round4_backup.py` | GitHub 远端预检、持续备份与核验 |
| [MAINLINE_PLAN.md](MAINLINE_PLAN.md) | 当前证据、科学假设、后续模块与文献依据 |

默认从 CPU 神经网络＋pandapower 的六路队列执行，实际并发依据可用 CPU/RAM 与吞吐调整。使用 CUDA 时要在任务身份中明确“仅神经网络 GPU”或“神经网络与潮流均 GPU”，并完成对应数值验收。正式评价统一使用 CPU Torch＋pandapower 参考路径。

每个模型完成后立即评价和上传；完整状态按既有 watcher 流程持续归档。源码、小型结果表和恢复索引进入 Git；模型、replay 与大轨迹进入本轮专用 GitHub Release。具体已通过和未通过的验收以本轮实际验证记录为准。
