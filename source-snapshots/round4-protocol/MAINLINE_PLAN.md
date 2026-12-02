# Case69 原始联邦电网主线：证据、实现顺序与论文问题

更新日期：2026-11-26。本文区分现有实测、Round4 实施内容和后续候选设计；后续候选尚未实现，不能从计划表推定已有代码或效果。

| 主线阶段 | 当前状态 | 下一项产出 |
|---|---|---|
| Round3 现状复核 | 已完成，保留历史34模型证据 | 独立安全表示作为候选起点 |
| Round4 Twin-Q × 独立安全表示 | 代码、CPU训练/评价/完整恢复验收完成 | 运行固定20个正式模型并报告配对效应与交互 |
| G：风险与设备信息读出 | 待实施 | 同信息 MLP 与图传播对照 |
| F：个性化与联邦共享 | 待实施 | 私有适配无FL→相同适配有FL对照 |
| S：表示与约束尺度校准 | 待实施 | 先拆表示/容量，再分析奖励与成本梯度比例 |

当前验收边界见 [VERIFICATION.md](VERIFICATION.md)；短程工程验证不代表 Twin-Q 已提高正式成绩。

## 1. 主线身份与当前起点

研究对象是固定拓扑、固定四区域 Case69 的多区域 Volt/VAR 控制。PV 有功为外生输入，Actor 调节 PV 与 SVC 的无功；平衡母线不作为学习控制对象。训练延续九月原版的局部 Critic、联合 Mixer 和 CI/EI 结构，执行沿用当前可行区间与动作约束。

本计划保留原论文的图建模、个性化联邦、安全约束三个研究方向。新 SAC/SimBa、GTM/HGRN 和 MAPPO 属于独立研究线，不能把那些实现或实验直接记入本轮。

| 名称 | 本计划中的含义 |
|---|---|
| 原生 `S0` | 历史基线，配方和源码身份按原归档；不是本轮新训练四格中的任一名称 |
| `ANCHOR000` | Round3 的 Context＋Bus 底座，G/F/S 关闭，仍有原联合 MLP Mixer |
| `S_independent` | 独立局部 MLP Cost 编码器，保留原 Cost target、预算和动态 λ 的候选路径 |
| `SINGLE_ANCHOR` | Round4 在新种子、统一后端下重新训练的单奖励价值底座 |
| `TWIN_*` | Round4 的双奖励价值估计版本；不表示启用了两个安全目标 |

### 已有证据改变了什么判断

证据来源：[Round3 最终中文报告](../14_module_screening_20261115/evidence/cpu_20261116/final_report/REPORT_ZH.md)。该轮完成 34 个正式模型，不能继续把它描述为尚未运行的开关排列计划。

三个新训练种子、五个留出日、确定性评价的种子均值：

| 指标 | `ANCHOR000` | `S_independent` | 相对变化 |
|---|---:|---:|---:|
| bus-time 越限频率（%） | 0.5759804 | 0.4871324 | −15.43% |
| CVaR90（沿用原报告单位/定义） | 0.005757835 | 0.004896586 | −14.96% |
| 有功网损（MW） | 0.175947538 | 0.175765925 | −0.103% |
| 实际 ΔQ（沿用原累计口径） | 52.793 | 53.624 | +1.57% |

越限频率三个种子均改善，CVaR90 两个种子改善。它支持将独立安全表示保留为候选起点，同时保留动作变化增加这一事实；比较对象是匹配 `ANCHOR000`，不能改写为全面优于原生 S0。

这个结果已经说明，“加入安全约束必然增加网损”不是当前数据支持的普遍规律。也不能仅凭 λ 初值推断它是主要原因。独立 Cost 路径的有效性，应通过下一步实验拆清表示、容量和训练作用。

## 2. Round4：只做 Twin-Q × 独立安全表示

### 科学问题

1. 原单套奖励价值估计是否是底座训练后期退化的重要来源？
2. 改为双估计后，独立安全表示的收益是否保持，动作代价是否变化？
3. 两者是互补、相互抵消，还是主要各自起作用？

Twin-Q 的直接依据是双估计缓解价值过估计的研究 [1–2]。该依据支持开展对照，不能提前推出“第 200 轮必然更好”。双估计也可能带来低估、计算增加或不同的优化偏差。

### 固定实验矩阵

| 单元 | 奖励价值链 | 安全项 | 保持共同的内容 |
|---|---|---|---|
| `SINGLE_ANCHOR` | 单套 | off | Context＋Bus、CI/EI、R0、共享 α、G/F off |
| `TWIN_ANCHOR` | 双套 | off | 同上 |
| `SINGLE_S_INDEPENDENT` | 单套 | 独立 Cost 编码器＋原 λ | 同上 |
| `TWIN_S_INDEPENDENT` | 双套 | 独立 Cost 编码器＋原 λ | 同上 |

两条奖励价值链需要覆盖各自的局部 Critic、Mixer 与 target；联合取小应针对两条完整链得到的联合 Q，而不是先逐区域取小再混合。保留原 CI/EI 的作用范围与权重，实际更新细节以本轮 runtime 和验收为准。

本轮只改变奖励价值估计套数及独立安全路径开关。Cost 的监督标签、预算、折扣、目标网络和乘子更新均沿用匹配配方。Context 加法分支保留；温度仍共享；不同时引入新的动作分配器。

### 预登记与预算

- 开发：四格 × 两个全新共同训练种子，共 8 个模型。
- 确认：全部四格 × 三个另外的全新共同训练种子，共 12 个模型，不按开发排名只保留赢家。
- 正式训练：每模型 200 轮 × 96 步，warmup 2,000 步包含在内；总计 384,000 步。
- 训练种子、开发场景、五个新留出日和噪声重复身份在运行前登记；具体数值由机器可读计划生成并锁定。
- 工程验证、失败重试和评价单独记账。模型提前失败必须保留记录，不能将另一个更有利的种子替换成原任务。

200 轮是统一比较终点。训练曲线用于检查早中晚阶段，不能把一个模型的 80 轮与另一个模型的 200 轮择优拼成“逐层改善”。确认结果用于评估预定四格，不反过来修改本轮配置。

### 评价与交互的计算

先对每个训练种子的共同评价日、指定噪声重复求平均，再计算种子配对差值。令四格某项指标为 \(Y_{00},Y_{10},Y_{01},Y_{11}\)，第一位表示 Twin、第二位表示独立安全项：

\[
\Delta_T^{S=0}=Y_{10}-Y_{00},\qquad
\Delta_T^{S=1}=Y_{11}-Y_{01},
\]

\[
\Delta_S^{T=0}=Y_{01}-Y_{00},\qquad
\Delta_S^{T=1}=Y_{11}-Y_{10},
\]

\[
I_{TS}=Y_{11}-Y_{10}-Y_{01}+Y_{00}.
\]

对越限、CVaR90、网损和 ΔQ，负差值表示指标下降；交互项只描述本实验中的额外变化，不自动构成因果机制的唯一证明。报告均值、逐种子方向与离散程度。两个开发种子、三个确认种子不能靠重复评价扩充成很多独立训练样本。

主结果采用 `k=0`。`k=0.5/1` 分开报告，不把随机策略结果混入确定性均值。保存越限频率、平均越限深度、CVaR90、网损、实际 ΔQ、峰值动作和潮流失败。CVaR 的样本对象与单位须沿用评价器，不把节点—时刻尾部指标混称为整日累计成本分布的 CVaR。

### 如何据结果继续推进

| 观察结果 | 下一步选择 |
|---|---|
| Twin 在两个安全条件下均有稳定收益 | 将 Twin 纳入下一轮公共底座，并保留单 Q 作为基础算法对照 |
| 只在无 S 条件下改善 | 检查奖励/成本梯度比例与安全动作代价，再决定是否和 S 组合 |
| 只在有 S 条件下改善 | 记录交互，优先研究两种价值学习如何共同影响策略 |
| Twin 无稳定收益，独立 S 仍有效 | 保留单 Q＋独立 S 推进，不为架构名称强行保留 Twin |
| 两条路线均未复现 | 先定位运行协议、价值校准及场景差异，避免立即叠加 G/F 新机制 |

“值得继续”的路线应在主要风险指标、网损和动作代价之间体现可解释的收益。最终新颖性和效果结论以未参与调参的评价证据为准，不要求每个模块在每一个种子上严格改善全部指标。

## 3. 下一阶段 G：控制相关的信息保留

**状态：候选设计，Round4 未实现。**

研究问题是：区域摘要能否保留控制需要的危险节点、设备可用能力和边界信息，图传播是否在相同信息下产生额外收益。

建议按顺序比较：

1. 已选公共底座＋现有读出。
2. 同一观测中提取最低/最高电压及其节点特征、设备母线表示、边界特征，用 MLP 融合。
3. 给图版本完全相同的输入，比较同信息、尽量匹配有效容量的图传播。
4. 前三项有证据后，再比较尺度压缩的原导纳核与共享上游电抗先验。

区内极值应保留“极值来自哪个节点及该节点相关特征”，不要仅对学习特征逐维取 max 后就称为电压极值保留。节点身份切换也可能引入不连续，可比较平滑风险加权读出；这属于候选实现选择。

共享路径电抗有线性化配电网理论依据 [3]，设备局部读出已有图策略研究 [4]，灵敏度与拓扑结合也已有直接 VVC 工作 [5]。我们的研究贡献应落在风险信息保留和联合价值学习的实测机制上，不能把换邻接矩阵本身说成首次提出。

Shared-X 是运行条件下的近似物理先验，不等于所有运行点的精确 Jacobian；权重归一化、自环比例与残差强度均需验证。若使用已知线路参数，就应准确描述物理先验使用范围。不能因无需在线 OPF 就称为完全不依赖网络参数。

QMIX 单调性只在完整计算路径满足相应约束时成立 [6]。末层权重非负不能自动保证含注意力的整个 Mixer 单调；utility 单调也不保证安全梯度与经济性梯度同向。先保留可表达的 Mixer，单调版本仅作后续候选对照。

执行时的信息边界必须写清：Actor 所需的本区/邻区输入必须实际可获得；训练期全局信息可进入集中 Critic，但不能无说明地泄漏给分散 Actor。

## 4. 下一阶段 F：先区分个性化容量与联邦共享的收益

**状态：候选设计，Round4 未实现。**

推荐对照顺序为：

1. 无联邦、无私有适配器。
2. 无联邦、加入本区私有适配器。
3. 保留相同私有适配器，再启用弱共享或近端联邦。
4. 对表现有希望的共享机制，再加聚合前后的策略变化限制。

第 2 与第 3 项使用同一网络容量，才能判断收益是否来自联邦共享。FedRep/FedMA/FiLM 为共享表示、参数匹配及特征调制提供现有方法依据 [7–9]；FiLM 不应作为首次发明的模块。

每次聚合前后记录本区样本上的动作均值/分布、实际可行动作、风险估计和短程评价变化。动作偏移限制可以缩小聚合冲击，但有限样本上的小偏移不保证回报和安全不会下降。

共享层同初始化可作为控制变量，但不同输入层仍可能把各区映射到不同坐标；它不保证语义始终对齐。保留本地 Adam 状态、重置状态或按权重混合矩估计是不同优化选择，需要对应证据。跨区平均二阶矩不能直接当作在共同数据上运行 Adam，也不能宣称消除了全部负迁移。四区共享不是自动获得四倍独立有效样本。

## 5. 下一阶段 S：从已有效的独立 Cost 出发

**状态：独立 Cost 路径已有 Round3 实测；下列扩展未在 Round4 实现。**

优先拆清共享表示、detach、独立表示与容量变化，再做乘子尺度校准。安全约束 SAC 已有直接 VVC 基础 [10]；调节乘子振荡和奖励/成本相对尺度可参考 PID Lagrangian [11]。

建议首先记录：真实成本相对预算的误差、λ 曲线、奖励梯度范数、安全梯度范数及其余弦相似度。重点量是相对影响，例如：

\[
R_{\mathrm{safe}}=
\frac{\lambda\|\nabla_\theta Q_c\|}
{\|\nabla_\theta Q_r\|+\epsilon}.
\]

λ 的绝对数值不能单独说明它过强；约束有效时最优 λ 也不要求归零。`学习率×更新次数` 不是任意 Adam 过程的严格累计更新界。

区域成本分解可作为再下一步：若区域成本为区域平均，则全网平均须按节点数加权。按风险发生区域设置多个监督头时，仍应允许每个头依赖联合状态/动作，保留上游区域帮助下游区域保压的作用。非负输出只防止负值估计，不保证安全区梯度自动为零。

预测风险门控最后考虑。当前电压安全并不保证当步动作执行后或下一时刻仍安全；设备爬坡限制可能要求提前调节。给 Actor 安全项乘状态门控改变了原目标，不应不加说明地继承标准 CMDP 或控制屏障函数的保证。真正的 CBF 安全控制涉及动力学、误差界、动作可行性及安全集合不变性 [12]。

如果最终论文重点要求尾部风险改善，可进一步比较学习成本回报分布的 Cost Critic [13]。先明确所控制的是节点—时刻风险还是整日累计风险，再决定分布目标；平均成本优化与 CVaR 优化不能互相替代。

## 6. 对上一版整体方案的科学校正

| 提法 | 本计划采用的判断 |
|---|---|
| 单 Q 必然造成后期退化 | 它是可检验的候选原因；Twin-Q 不预先保证收益 |
| Context 对动作的直接导数为零，所以无效 | 状态基线仍会影响 TD 拟合和其他参数学习；本轮保留 |
| 共址设备同向分配必然全面改善 | 需考虑容量、爬坡、上一时刻出力及策略熵对应关系；本轮不改动作空间 |
| 末层非负就保证局部和全局永远同向 | 需要检查整个计算图；即使 utility 单调也不等于真实物理目标无冲突 |
| Adam 状态平均、动作信赖域保证无负迁移 | 两者均需实测，不提供这种无条件保证 |
| 无越限区域应没有安全控制作用 | 区域间电压耦合仍在，应区分风险发生位置与控制责任 |
| 状态门控就是安全屏障 | 条件惩罚与满足不变性条件的 CBF 是不同方法 |
| 四级消融应预先保证全指标阶梯式变好 | 消融回答增量作用与交互；结果可能体现 Pareto 取舍 |

R0 是结构研究的共同协议。RF 保留为后续目标对齐补充，在本轮不与结构变量混合。Case33/141 推广放在 Case69 主线取得稳定证据之后，继续保留各电网真实分区和基线身份。

## 7. 文献索引与使用范围

文献支持研究设计，不替代本项目代码核验或效果数据。下列 [5] 本次主要核对摘要/贡献，尚未取得全文；其余机制判断按已获得的原文或作者稿阅读范围使用。

1. Fujimoto, van Hoof, Meger. **Addressing Function Approximation Error in Actor-Critic Methods.** ICML 2018. [论文](https://proceedings.mlr.press/v80/fujimoto18a.html)。双估计与过估计问题。
2. Haarnoja et al. **Soft Actor-Critic Algorithms and Applications.** 2018. [作者稿](https://arxiv.org/abs/1812.05905)。SAC 算法与温度学习。
3. Farivar, Chen, Low. **Equilibrium and Dynamics of Local Voltage Control in Distribution Systems.** CDC 2013. [作者全文](https://smart.caltech.edu/papers/equilibrium.pdf)。共同路径电抗与电压耦合。
4. Lee, Sarkar, Wang. **A graph policy network approach for Volt-Var Control in power distribution systems.** Applied Energy 323, 119530, 2022. [DOI](https://doi.org/10.1016/j.apenergy.2022.119530) · [作者全文](https://arxiv.org/pdf/2109.12073)。设备局部读出与图扩展。
5. Luo et al. **Domain knowledge-enhanced graph reinforcement learning method for Volt/Var control in distribution networks.** Applied Energy 398, 126409, 2025. [DOI](https://doi.org/10.1016/j.apenergy.2025.126409)。灵敏度、拓扑与图 Critic 的相关前作。
6. Rashid et al. **QMIX: Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement Learning.** ICML 2018. [全文](https://proceedings.mlr.press/v80/rashid18a/rashid18a.pdf)。单调价值分解的条件与表达限制。
7. Collins et al. **Exploiting Shared Representations for Personalized Federated Learning.** ICML 2021. [论文](https://proceedings.mlr.press/v139/collins21a.html)。共享表示与个性化输出。
8. Wang et al. **Federated Learning with Matched Averaging.** ICLR 2020. [作者稿](https://arxiv.org/abs/2002.06440)。隐单元匹配与参数平均。
9. Perez et al. **FiLM: Visual Reasoning with a General Conditioning Layer.** AAAI 2018. [作者稿](https://arxiv.org/abs/1709.07871)。特征仿射调制。
10. Wang, Yu, Gao, Shi. **Safe Off-Policy Deep Reinforcement Learning Algorithm for Volt-VAR Control in Power Distribution Systems.** IEEE TSG 11(4), 3008–3018, 2020. [DOI](https://doi.org/10.1109/TSG.2019.2962625)。CMDP 与约束 SAC。
11. Stooke, Achiam, Abbeel. **Responsive Safety in Reinforcement Learning by PID Lagrangian Methods.** ICML 2020. [全文](https://proceedings.mlr.press/v119/stooke20a/stooke20a.pdf)。乘子动态与奖励/成本梯度尺度。
12. Cheng et al. **End-to-End Safe Reinforcement Learning through Barrier Functions for Safety-Critical Continuous Control Tasks.** AAAI 2019. [全文](https://arxiv.org/pdf/1903.08792)。CBF 条件、模型不确定性和动作修正。
13. Yang et al. **Safety-constrained reinforcement learning with a distributional safety critic.** Machine Learning 112, 859–887, 2023（online 2022）. [全文](https://link.springer.com/article/10.1007/s10994-022-06187-8)。成本回报分布及 CVaR。

相关直接前作还包括 Yan、Xing、Xu 的 **Multi-Agent Safe Graph Reinforcement Learning for PV Inverters-Based Real-Time Decentralized Volt/Var Control in Zoned Distribution Networks**，IEEE TSG 15(1), 299–311, 2024，[DOI](https://doi.org/10.1109/TSG.2023.3277087)；以及 Xu et al. 的 **Real-Time Voltage Control in Smart Distribution Network Through Multi-Agent Cooperative Optimization**，IEEE TSTE 17(2), 804–819, 2026，[DOI](https://doi.org/10.1109/TSTE.2025.3598325)。后者已采用按电压安全区域调整控制目标的方案，因此“安全时经济、危险时保压”本身不作为我们的新颖性声明。
