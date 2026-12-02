# Q1 V3.5 case69 Dynamic Actor-Only Federation Thread Handoff

## 1. 接管规则

这是新线程的权威上下文摘要。接管时必须先读取并校验以下文件，不能仅依赖聊天历史：

1. E:\Codex\q1_v3_5_case69_dynamic_actor_planning_20260731\goal-objective.md
2. E:\Codex\q1_v3_5_case69_personalized_debug_20260716\closure\STAGE2_E100_CLOSURE_20260731.json
3. 本文件 THREAD_HANDOFF_20260731.md

优先级：goal-objective.md > closure receipt > handoff。发现内容或 SHA 不一致时停止并报告，不得自行修补证据。

## 2. 当前目标

建立独立的 case69 Dynamic Actor-Only Federation Diagnostic：只共享 Actor 中间隐藏层，使用真实电气运行窗口和在役拓扑形成动态个性化权重，并使用本地 Actor 更新方向 gate 阻止冲突协作。最终只允许 diagnostic GO、PARTIAL_GO 或 NO_GO，不宣称统计显著性、普遍优越性、隐私保证或正式 V3.5 结论。

权威 Goal：
E:\Codex\q1_v3_5_case69_dynamic_actor_planning_20260731\goal-objective.md

Goal SHA256：
935e3b3c1605551a2c18bf56524038829ad9061573508b55cb01dfea5408e360

## 3. 旧 Stage-2 最终状态

旧根目录：
E:\Codex\q1_v3_5_case69_personalized_debug_20260716

旧 run：
E:\Codex\q1_v3_5_case69_personalized_debug_20260716\runs\stage2_e100_calibration_20260719_171759

状态固定为：

- operational_status：CLOSED
- scientific_status：INCONCLUSIVE
- continuation_decision：NO_FURTHER_RUNS
- completed：34/42
- incomplete：8
- formal failed：0
- finalist：未选择
- terminal verifier：未执行
- seeds103-105：未运行，cell 数为0
- 当前无旧 Stage-2 Python runner

旧 E100_STATUS.json 仍显示 running，这是 Windows 重启后的历史状态，不得改写。
E100_STATUS SHA256：
404d4c6a6bf75de895c70fbbd98cd51836862abeb0bc1dec9fe2bf9a1356ab7f

两个历史中断任务：

- e100_case69_seed102_static_control_fedavg_a030_r10
- e100_case69_seed102_reconfiguration_personalized_v2_debug_t100_f055_both

不得恢复两个中断任务，也不得运行其余 pending。旧 34 个完成 cell 仅作为探索性动机，不能表述为旧方法正式成功或正式失败。

Closure receipt：
E:\Codex\q1_v3_5_case69_personalized_debug_20260716\closure\STAGE2_E100_CLOSURE_20260731.json

Closure SHA256：
5652f0a6680eb968b55ff76833f2a26906f0d80fb11236185b51e2d88792c658

## 4. 旧身份与来源

formal source SHA256：
6ca58f0493ee1db77de10dd0970cede4dd2a2efbdeb7ce2ea32c3a37c53d1b87

formal protocol SHA256：
9817802da052286c2d7aef043d687af4c3196bdebc22627048d02e73eb5c0e8d

Stage-2 mechanism SHA256：
652ce6f906d6ee9fab751a9d0f3ac304b514a66cf44e6a1292baa4fa0ec5772b

Stage-2 protocol SHA256：
7b04644ad8591c97afbfe87a6c40ff95f006a67b46997a3f23abaebaa59583f3

Stage-2 orchestration SHA256：
7641f821867da42fabf55380c118d6d229696690d621e95af9885074b51af594

Stage-2 execution lock SHA256：
4ad532920110bd61d814e0868021ec946f6374e028ece5a6cc6503d2a6b89ea8

Stage-2 verifier SHA256：
d5cd6b432acde6406d60f6dda29773203618c8c95f6f213d69a8874df796b8ab

旧源码只读来源：
E:\Codex\q1_v3_5_case69_personalized_debug_20260716\stage2\source

## 5. 新代码区和训练区

计划代码根：
E:\Codex\q1_v3_5_case69_dynamic_actor_code_20260731

计划训练根：
E:\Codex\q1_v3_5_case69_dynamic_actor_runs_20260731

截至 2026-07-31，两者尚未创建，动态代码、TDD、E2、E40、E100 和 confirmation 均未开始。

代码策略已确定：

- 从冻结 Stage-2 source 复制运行所需文件；
- 建立 baseline_stage2_snapshot，只读并生成清单/SHA；
- 在 revisions\dynamic_actor_v1 开发；
- Windows/Linux/E2/黑盒通过后生成 frozen deployment；
- 训练根只保存任务、尝试、日志、checkpoint、trace、CSV、marker、SHA 和报告；
- 禁止软链接、junction 和从旧目录运行时 import；
- 新 source、protocol、runner、verifier、method matrix、deployment 必须有独立 SHA。

## 6. 算法设计决定

LocalActor 当前结构为 l1 → l2 → l3 → mean/log_std heads。

只允许共享：

- l2.weight
- l2.bias
- l3.weight
- l3.bias

必须保持本地：

- l1.*
- mean_layer.*
- log_std_layer.*
- 全部 Critic 和 Critic target
- replay buffer
- 本地动作语义

global bus-GNN 保持已有全局共享语义，不增加 per-agent federation。

动态采样时刻：Actor 获得 s_t 后、生成 a_t 前。

每个 agent 的四维动态状态：

- area_P_load / base_area_P_load
- area_Q_load / base_area_P_load
- area_available_PV / base_area_P_load
- upstream_voltage_pu

P/Q 从当前 load 表读取；available PV 必须来自外生 profile，不能使用限发后的实际输出。禁止 reward、loss、动作后电压、violation 和 evaluation 信息。

upstream bus：按 partition seed，在基础径向拓扑中选择该区域距离 slack 最近的区域内母线；平距取最小 bus ID；static/reconfiguration 使用同一母线身份。

窗口：最近 fed_round_every=10 个训练 epoch，按有效 transition 加权状态和实际 in-service agent adjacency；禁止使用 net_orig 替代实际拓扑。

十维 dynamic feature = 六维冻结静态 profile + 四维窗口状态。
S_dynamic[i,j] = exp(-mean(abs(feature_i-feature_j))/2.0)。

固定参数：fed_alpha=0.30、topology_beta=0.35、similarity_temperature=2.0、self_weight_floor=0.70。

profile：W_raw=0.35*A_base+0.65*S_profile。
dynamic：W_raw=0.35*A_window+0.65*S_dynamic。

Gate：delta 为窗口开始/结束 l2/l3 差。只有两个 delta 均非零有限且 cosine>0 时开放对称非对角边。顺序固定为 W_raw → gate → row normalize → self floor → alpha interpolation → 一次性聚合。effective_self>=0.91，neighbor_mass<=0.09。

Optimizer：只对 l2/l3 实际变化 agent 清除对应参数 Adam state；保留 l1/head state。全邻居拒绝时参数和 optimizer 必须完全不变。

## 7. 方法和实验矩阵

冻结方法：

1. control_none_local
2. control_topo_actor_localcritic
3. control_fedavg_actor_localcritic
4. personalized_profile_t200_f070_actor
5. personalized_dynamic_t200_f070_actor
6. personalized_dynamic_t200_f070_actor_gate

禁止增加 soft gate、PCGrad、可学习聚合器、额外候选或 full factorial。

仅本地 CPU；禁止 SSH、云端、CUDA/GPU；max-parallel=2。

calibration seeds：106、107、108。
locked confirmation seeds：109、110、111。

E40：6 methods × 2 topologies × seed106 = 12 cells，只检查硬门禁。
E100：6 methods × 2 topologies × seeds106-108 = 36 cells，每 cell 20×96 确定性评估。
Confirmation：最多1个 finalist + 3 controls × 2 topologies × seeds109-111 = 24 E200 cells。

选择和 GO/PARTIAL_GO/NO_GO 阈值以权威 goal-objective.md 为准，不得根据中途结果修改。

## 8. 开发门禁与停止条件

实施顺序：

1. 校验 Goal、Closure 和 Handoff SHA；
2. 创建新代码根，不创建训练任务；
3. 复制并锁定 baseline snapshot；
4. 建立 dynamic_actor_v1 的 TDD RED/GREEN；
5. Windows、Linux/WSL Python3.10、E2、strict dry-run、独立黑盒；
6. 冻结 deployment 和全部身份；
7. 创建新训练根并运行 E40；
8. E40 全部硬门通过后才允许 E100；
9. E100 完成后最多冻结1个 finalist；
10. finalist 冻结后才能读取 seeds109-111；
11. confirmation 与独立复算后停止。

active failed、身份漂移、冻结 deployment 外导入、确认种子提前引用、重复成功 cell、checkpoint 损坏、NaN/Inf、拓扑不连通/不径向/未全供电或资源阻塞时立即停止。

禁止 seeds103-105、seeds112+、case141、Stage-3、full factorial 和继续搜索新候选。

## 9. 新线程首次响应要求

新线程读取本文件后，第一轮只做只读接管：

- 复算 Goal、Closure、Handoff SHA；
- 确认新代码根和训练根是否仍不存在；
- 确认旧 runner 未恢复；
- 汇报理解到的当前阶段、下一可执行阶段和禁止事项；
- 在用户明确要求实施前，不复制源码、不创建 run、不启动训练。

## 10. 用户与工作区偏好

用户：刘念，学号221125030334，邮箱 liunian17@qq.com。
导师：陈铭，浙江工业大学信息工程学院。
Codex 工作文件放在 E:\Codex；大型项目和下载内容放 E 盘。复杂任务优先复用现有 skill/项目；智能体总数不超过5，禁止子智能体再创建子智能体。
