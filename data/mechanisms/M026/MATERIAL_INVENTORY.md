# Q1 V3.5 综合技术全书材料清单

## 1. 审计说明

- 审计日期：2026-07-27。
- 审计方式：只读目录统计、源码定点检索、JSON/JSONL 解析、SQLite 只读查询、代表性 SHA-256 复核。
- 工作目录在审计开始时仅含 `GOAL.md`，没有可继承的 TeX、PDF 或章节草稿。
- 本清单只记录可用于当前 Q1 V3.5 全书的材料身份、用途和结论边界，不记录逐 epoch、PID、逐 cell 推进、heartbeat 或重复 verifier 尝试。

## 2. 权威层级

| 层级 | 材料 | 使用原则 |
|---|---|---|
| A0 | `GOAL.md` | 唯一任务范围、交付物和验收标准。 |
| A1 | V3.5 冻结源码、revision lock、source inventory、协议锁 | 实现事实、动作语义、拓扑重构、代码路径和版本身份的最高权威。 |
| A2 | V3.5 诊断包中的预注册、plan、terminal audit、blackbox acceptance、marker、receipt、SHA | 实验是否执行、是否完整、是否通过门禁以及结论强度的最高权威。 |
| A3 | 2026-07-22 Obsidian `GNN联邦电网项目` | 当前讲解口径、答辩结构和知识组织；涉及数字时必须回到 A1/A2 交叉验证。 |
| B1 | 增强版根目录、旧英文短论文、旧分析表和图 | 可复用方法表达、代码背景和图表设计；不得覆盖冻结修订或当前 V3.5 证据。 |
| B2 | 2026-07-12 至 15 的学习、重构和汇报材料 | 可用于零基础解释、拓扑失效案例和答辩问题；实验进度必须更新。 |
| C | 更早的十种子增强版结果、旧 PPT、旧 `random_reset` 数据、旧 PV P/Q 动作图 | 只作冲突审计或反例说明，不进入当前 V3.5 主结果。 |

## 3. 规模与工具链

| 路径 | 类型 | 文件数 | 体积 | 结论 |
|---|---|---:|---:|---|
| `C:\Users\ASUS\Desktop\fuxian\codes-v10模糊模块版` | 基础代码 | 175 | 106,494,451 B | 原始模糊解释工作区，保留作差异基准。 |
| `D:\fuxian\codes-v10安全图联邦功能增强版` | 增强项目与修订 | 24,231 | 92,748,434,624 B | 根目录不是冻结 V3.5 的同义词，必须引用具体修订目录。 |
| `E:\Codex\q1_v3_5_case69_personalized_debug_20260716` | V3.5 诊断证据 | 3,223 | 3,302,762,793 B | Stage1、Stage2 和证据链的主要原始材料。 |
| `E:\Obsidian\个人知识库记录\Rainbell\20 - 工作学习\论文进展` | 知识库 | 687 | 249,238,445 B | 解释、答辩、图和文献导航；不是独立原始证据库。 |
| `E:\Codex\state_5.sqlite` | 会话数据库 | 1 | 50,962,432 B | 只读提取问题来源和线程关系。 |
| `E:\Codex\session_index.jsonl` | 会话索引 | 1 | 149,676 B | 线程名称和时间索引。 |

本机已确认可用：XeLaTeX、LuaLaTeX、`latexmk`、Biber、BibTeX、Python、Node.js、`pdftotext`、`pdfinfo`。未发现系统级 Graphviz `dot` 和 ImageMagick `magick`，技术图优先使用 TikZ/PGFPlots 或 Python 导出矢量 PDF。

## 4. 当前 V3.5 实现事实

### 4.1 项目结构

- 训练入口：
  - `D:\fuxian\codes-v10安全图联邦功能增强版\train_masac.py`
  - `D:\fuxian\codes-v10安全图联邦功能增强版\train_fmasac.py`
  - `D:\fuxian\codes-v10安全图联邦功能增强版\train_gnn.py`
- 环境与设备：
  - `env_33.py`、`env_69.py`、`env_141.py`
  - `q1_vvc_protocol.py`
  - `safety_metrics.py`
  - `scenario_env.py`
- 图与聚合：
  - `networks_gnn.py`
  - `bus_gnn_encoder.py`
  - `global_bus_gnn_encoder.py`
  - `gnn_utils.py`
  - `fmasac_utils.py`
- 拓扑：
  - 根目录 `topology_utils.py`、`case141_reconfig.py`
  - 冻结修订中的 `case33_reconfig.py`、`case69_reconfig.py`、`case141_reconfig.py`、`topology_evidence.py`
- 评估、导出与解释：
  - `evaluate_topology_shift_deterministic.py`
  - `export_rollout.py`
  - `fuzzy_explainer.py`
- 证据工具：
  - `build_evidence_manifest.py`
  - `build_q1_followup_manifest.py`
  - `gpu_scripts\q1_physics_lock.py`
  - `gpu_scripts\q1_physics_run_verifier.py`
  - `gpu_scripts\q1_physics_package_verifier.py`

### 4.2 算例与设备

| 算例 | 母线/支路 | 默认智能体 | 当前代码生成的设备 | 解释边界 |
|---|---|---:|---|---|
| case33 | pandapower `case33bw` | 2 | 11 PV、7 SVC | 不是注释中精确的 10 PV、6 SVC。 |
| case69 | 69 母线、68 支路 | 4 | 12 PV、7 SVC | 当前个性化调试主要在此算例进行。 |
| case141 | 141 母线 | 4 | 14 PV、5 SVC | 4 区是默认运行划分，不是算例固有属性。 |

### 4.3 动作与物理协议

- 当前 V3.5 正式口径是 reactive-only Volt/VAR：
  - PV 有功 `P` 由外生时序 profile 给定。
  - Actor 控制 PV 无功 `Q` 和补偿器无功 `Q`。
  - PV 无功能力受 `sqrt(S^2-P^2)` 限制。
  - 补偿器正动作表示容性支撑；写入 pandapower shunt 时需处理符号约定。
- 旧材料中的“Actor 同时控制 PV P/Q 和 SVC Q”属于 legacy 协议，不得用于解释当前 V3.5。

### 4.4 算法实现边界

- Actor 使用重参数采样、`tanh` 压缩和 Jacobian 修正。
- 训练包含自动温度、目标网络和软更新。
- 当前 MASAC/FMASAC 代码未发现标准 SAC 意义下两套独立 Twin-Q Critic。
- 正文应先讲标准 SAC 的双 Critic 原理，再明确说明当前项目实现采用一套在线/目标 Critic 或局部 Critic 加 mixer 的具体结构，不能把理论模板直接当作代码事实。
- `sensitivity_proxy` 是线路参数代理权重，不是潮流扰动求得的真实电压灵敏度矩阵。
- 个性化聚合是拓扑/区域画像驱动的参数混合，不包含差分隐私、安全聚合或加密。
- rule shield 是消融性启发式投影；fuzzy 是 post-hoc 行为审计，二者都不是形式安全证明。

## 5. 冻结源码与修订材料

### 5.1 主要冻结目录

`D:\fuxian\codes-v10安全图联邦功能增强版\pilot_revisions\q1_physics_aligned_vvc_v3_5_candidate_screen_frozen_20260713_051604`

重点文件：

- `analysis_workspace\reports\Q1_V3_5_CANDIDATE_SCREEN_REVISION_LOCK_20260713.json`
- `analysis_workspace\reports\Q1_V3_5_CANDIDATE_SCREEN_SOURCE_INVENTORY_20260713.json`
- `case33_reconfig.py`
- `case69_reconfig.py`
- `case141_reconfig.py`
- `topology_utils.py`
- `topology_evidence.py`

审计事实：

- source inventory 共 221 个文件。
- inventory SHA 与 sidecar 和 revision lock 一致。
- 锁中保存的测试记录为 `635 passed, 2 skipped` 和 `69 passed`，本轮只读审计未重跑。
- candidate-screen release gate 对 case69 E200、case141、seeds 3-9 和 full factorial 均为 `NO_GO`。
- candidate-screen 的来源协议标签仍含 `v3_4`，后续 minimal execution 使用另一组 protocol/source SHA；引用时必须分开。

### 5.2 执行与验证修订

- `D:\fuxian\codes-v10安全图联邦功能增强版\pilot_revisions\q1_v3_5_minimal_execution_orchestrator_v4_20260713_201751\EXECUTION_REVISION_LOCK.json`
- `D:\fuxian\codes-v10安全图联邦功能增强版\pilot_revisions\q1_v3_5_case69_seed12_execution_orchestrator_20260713_225717\EXECUTION_REVISION_LOCK.json`
- `D:\fuxian\codes-v10安全图联邦功能增强版\pilot_revisions\q1_v3_5_manifest_set_verifier_v2_20260713_2130\MANIFEST_SET_REVISION_LOCK.json`
- `D:\fuxian\codes-v10安全图联邦功能增强版\timing_revisions\REVISION_STATUS.md`

这些锁用于证明执行编排、manifest 集或 verifier 身份，不能替代正式结果门。

## 6. V3.5 诊断与证据包

### 6.1 基线和协议

- `E:\Codex\q1_v3_5_case69_personalized_debug_20260716\BASELINE_LOCK.json`
- `E:\Codex\q1_v3_5_case69_personalized_debug_20260716\baseline_snapshot\FORMAL_FREEZE.json`
- `stage1\source\analysis_workspace\protocols\q1_physics_aligned_vvc_v3_5_case69_personalized_debug_stage1.json`
- `stage2\source\analysis_workspace\protocols\q1_physics_aligned_vvc_v3_5_case69_personalized_v2_debug_stage2.json`

### 6.2 实验矩阵与状态

| 阶段 | Seed | 拓扑 | 计划/完成 | 证据等级 |
|---|---|---|---:|---|
| Stage1 E2 | 100 | static、reconfiguration | 2/2 | 技术 smoke。 |
| Stage1 E40 | 100 | 两种 | 16/16 | 候选筛选。 |
| Stage1 E100 | 100-102 | 两种 | 66/66 | 完整校准，最终 `stage1_no_go`。 |
| Stage2 E2 | 100 | 两种 | 16/16 训练 | 机制 smoke。 |
| Stage2 E40 | 100 | 两种 | 22/22 | 候选筛选，禁止科学结论。 |
| Stage2 E100 | 100-102 | 两种 | 34/42 | 未完成，不得计算正式 gate。 |
| E200 | 103-105 | 两种 | 0 | confirmation 未执行。 |

### 6.3 关键判定文件

- Stage1：
  - `evidence\STAGE1_ELIGIBILITY_DECISION.json`
  - `evidence\STAGE1_E40_TOP4_SELECTION.json`
  - `evidence\STAGE1_E100_TERMINAL_AUDIT.json`
  - `evidence\STAGE1_E100_SELECTION_DECISION.json`
  - `evidence\STAGE1_E100_SELECTION_BLACKBOX_VERIFICATION.json`
- Stage2：
  - `evidence\STAGE2_E40_RESULTS_TERMINAL_AUDIT.json`
  - `evidence\STAGE2_E40_TOP4_SELECTION.json`
  - `evidence\STAGE2_E40_SELECTION_BLACKBOX_ACCEPTANCE.json`
  - `stage2\STAGE2_E100_ACCEPTANCE_RULE.json`
  - `stage2\STAGE2_E100_EXECUTION_LOCK.json`
  - `runs\stage2_e100_calibration_20260719_171759\E100_STATUS.json`

### 6.4 可写入正文的证据事实

- Stage1 E100 完成 66/66 单元，marker、checkpoint、rollout、federation trace 和指标复算链通过审计，但四个候选全部未通过冻结门，结论是 `NO_GO`。
- Stage2 E40 完成 22/22 单元，只能用于冻结候选。
- Stage2 E100 当前 34/42，没有 calibration summary、terminal audit、blackbox results acceptance、finalist 或 confirmation。
- 全目录 968 个 SHA sidecar 在只读审计中复算一致。
- “流程可运行、证据链完整”不等于“方法性能已获确认”。

### 6.5 指标和门禁

固定优先级：

1. bus-time voltage violation
2. severe violation
3. CVaR90 voltage cost
4. extreme voltage
5. active loss
6. reactive control cost

正式评估单元为 20 episodes × 96 steps。候选选择按最差拓扑优先、两拓扑均值次之的字典序进行，不按训练 reward 或加权总分选取。

## 7. Obsidian 当前资料

### 7.1 当前权威组

根目录：

`E:\Obsidian\个人知识库记录\Rainbell\20 - 工作学习\论文进展\GNN联邦电网项目`

优先文件：

- `00 - 项目导航.md`
- `00_项目总览\当前进展评估_2026-07-22.md`
- `00_项目总览\创新点与贡献边界_2026-07-22.md`
- `00_项目总览\项目整体逻辑_从物理问题到证据闭环_2026-07-22.md`
- `00_项目总览\项目一句话与研究背景.md`
- `00_项目总览\项目总汇总_从生活例子到代码实现.md`
- `00_项目总览\项目全链路超详细说明_从现实电网到代码参数.md`
- `02_代码架构与控制流程\项目代码架构总览.md`
- `02_代码架构与控制流程\参数传递全链路_PQV_PV_SVC_reward.md`
- `02_代码架构与控制流程\obs_action_reward详解.md`
- `03_强化学习与GNN算法\SAC与FMASAC控制逻辑.md`
- `03_强化学习与GNN算法\GNN拓扑编码为什么需要.md`
- `03_强化学习与GNN算法\模糊可解释安全审计模块设计.md`
- `项目情况细节\05 - 实验现状与可信边界.md`
- `项目情况细节\07 - 拓扑关系拓扑扰动与outage取舍.md`
- `项目情况细节\08 - 模糊解释模块可行性与顶刊写法.md`
- `04_联邦学习与前沿论文\算法选择_SAC_TD3_MAPPO_OPF对比.md`
- `05_导师问答与汇报稿\导师问答库.md`
- `05_导师问答与汇报稿\当前进展汇报稿_2026-07-22.md`
- `05_导师问答与汇报稿\5分钟_10分钟_20分钟汇报稿.md`
- `05_导师问答与汇报稿\20页PPT逐页逐字稿_2026-07-22.md`
- `05_导师问答与汇报稿\三项创新理论详解与PPT更新制作大纲_2026-07-22.md`
- `05_导师问答与汇报稿\文献汇报2026722_141节点拓扑图\P06_IEEE141节点拓扑_四区域_PV_SVC.png`
- `05_导师问答与汇报稿\文献汇报2026722_公式SVG_最终版_20260722`

### 7.2 辅助学习组

`安全图功能联邦增强版\12_从零学习与组会汇报` 中的电网基础、OPF、FMASAC、GNN、个性化联邦、严格拓扑重构、证据分级和答辩问题可用于扩写。任何实验数字和动作布局必须用 A1/A2 材料替换。

### 7.3 文献导航

- `安全图功能联邦增强版\相关文献\精读笔记\00_源文件质量审计.md`
- `安全图功能联邦增强版\相关文献\精读笔记\00_总索引与阅读进度.md`
- `安全图功能联邦增强版\相关文献\精读笔记\90_方法与贡献对照矩阵.md` 至 `95_一区审稿证据映射.md`
- 分类精读目录 `01_OPF_MPC与传统控制` 至 `07_工具与仿真`

本地 PDF 存在错装、页面快照和重复。引用前必须以 DOI、出版社页面或原始论文元数据复核，不按文件名直接生成 BibTeX。

## 8. 会话材料

### 8.1 已恢复线程

- 长期主线程：`019e6953-2272-7db1-b045-18663423953d`
  - 152 个真实用户事件。
  - 去除自动注入和流水信息后归并为 20 个实质问题单元。
- 2026-07-23 回放分支：`019f8ed1-8720-7250-84e4-a5e351e23ba2`
  - `has_user_event=0`。
  - 150 个用户事件与长期线程前 150 条逐字一致。
  - 只作回放一致性证据，不重复计入问题。
- 当前主线程：`019fa4ab-5183-7590-8d8a-d6a6b3cfd6fb`
  - 目标是本综合技术全书。

### 8.2 不可恢复线程

`019fa454-2a99-7070-8154-e9ca8eaf3b87` 不在 `state_5.sqlite`、`session_index.jsonl`、sessions 或 archived rollout 中。不得编造其原始问题、回答或时间；只在数据来源局限中登记缺失。

## 9. 冲突与禁用规则

1. 不把旧 PV P/Q+SVC Q 协议与 V3.5 reactive-only 协议混写。
2. 不把旧 case33/69/141、seeds0-9、10/10 wins 表并入 V3.5 主结果。
3. 不用旧 case33/69 `random_reset` 支撑拓扑鲁棒结论。
4. 不把 Stage1 NO_GO 改写成正向结论。
5. 不把 Stage2 E40 或 34/42 的 Stage2 E100 写成最终性能证明。
6. 不声称已执行 E200 或 confirmation seeds。
7. 不声称实现标准 Twin-Q，除非后续源码复核发现第二套独立 Critic。
8. 不把 OPF/QP 写成同信息集、同 horizon 的公平胜负基线；当前主要是 oracle/reference 或执行检查。
9. 不把 fuzzy 写成控制器、训练增强或因果解释。
10. 不把参数共享原型写成具有隐私保证的严格联邦学习。
11. 不把 clipping、metrics、verifier 或 rule shield 写成形式安全证书。
12. 不把浙江工业园区场景写成真实参数校准的数字孪生。

## 10. 明显材料缺口

- Stage2 E100 剩余 8 个单元及 42/42 终态审计。
- finalist 决定和未参与选参的 confirmation seeds。
- E200 确认性实验。
- V3.5 协议对齐的 OPF/MPC、MATD3 或近期 graph/safe-MARL 强基线。
- 真正 current-topology adjacency 输入 GNN 的验证和动态邻接消融。
- none/FedAvg/topology/profile/personalized/random-permuted 的完整因果矩阵。
- 通信成本、客户端隔离、隐私和故障实验。
- 形式安全层、约束 RL 或 fail-closed 投影证据。
- fuzzy 规则忠实度、跨 seed 稳定性和反事实验证。
- 真实浙江园区参数、三相不平衡、延迟、保护配合或硬件在环。
- 项目根目录内统一、可安装的 Python 依赖锁。

## 11. 章节材料映射

| 正文章节 | 首选材料 |
|---|---|
| 1-2 前置与项目全景 | GOAL、Obsidian 2026-07-22 总览、创新边界。 |
| 3-6 电网与现实基础 | Obsidian 零基础材料、可靠教材/标准、新绘技术图。 |
| 7 算例映射 | `env_*.py`、case loader、case141 图、现实场景说明。 |
| 8 控制模型 | `q1_vvc_protocol.py`、`obs_action_reward详解.md`。 |
| 9-11 RL/SAC/FMASAC | 标准原始论文、`networks.py`、`train_masac.py`、`train_fmasac.py`。 |
| 12-13 GNN与个性化 | `networks_gnn.py`、`gnn_utils.py`、`fmasac_utils.py`、Stage1/2 诊断。 |
| 14 拓扑重构 | 冻结 `case33_reconfig.py`、`case69_reconfig.py`、`topology_utils.py`、`topology_evidence.py`。 |
| 15 模糊解释 | `fuzzy_explainer.py`、Obsidian 模糊审计说明。 |
| 16 代码全解 | 冻结 source inventory、主要入口和数据结构。 |
| 17-18 实验与结果 | 预注册、plan、terminal audit、blackbox acceptance、指标文件。 |
| 19 证据体系 | locks、marker、receipt、verifier、SHA sidecar。 |
| 20 问题总汇 | `QUESTION_COVERAGE_MATRIX.md`。 |
| 21 局限与结论 | 本清单第 9、10 节及 Stage2 未完成状态。 |
| 22 附录 | 公式推导、伪代码、参数表、代码索引、材料和问题矩阵。 |

