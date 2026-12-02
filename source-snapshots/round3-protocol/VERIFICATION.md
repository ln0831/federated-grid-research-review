# Round3 实现与验证记录

本文件说明本次代码交付实际做过什么。**没有启动云端付费资源，没有完成正式 200 轮研究实验，也没有在本机验证 CUDA。**

## 版本与环境

- 父提交：`fc780e7b48ade44db091107a023b7e12586cf99b`。
- [父版本 Git 字节核对](validation/local/parent_source_audit.json)：参与 source identity 的 72 个文件全部与父提交 Git blob 一致。
- 原项目 source SHA256：`88ffa6316c1209c6825fdd416e7463628d1fbb79dfbfea719da9abcd018836b4`。
- 本轮 helper SHA256：见 [code_identity.json](validation/local/code_identity.json)。它同时绑定新训练入口、学习/图模块、调度、评估、预检和备份代码；不只检查历史 `01` 源码。
- 实际本地环境：Python 3.12.14、Torch 2.9.1+cpu、NumPy 2.2.6、pandapower 3.3.0、SciPy 1.15.3。
- [完整环境清单](validation/local/pip_freeze_cpu.txt)。源码编译和 bootstrap shell 语法检查通过。

## 1. 实质单元与接口检查

执行 `python -m pytest -q tests`：**59 passed，1 skipped**。唯一跳过项是缺少实际 CUDA 设备的 GPU 检查。

| 范围 | 结果 | 实际覆盖 |
|---|---:|---|
| 学习与图机制 | 28 通过、1 CUDA 跳过 | 实际 Torch 前向/反向/Adam；共享熵与原路径等价；分区温度；近端引用不覆盖本地 Actor/Adam；独立 Cost TD 与梯度隔离；固定惩罚梯度；边界 replay 特征；固定传播；冷进程状态加载 |
| 计划、调度、统计接口 | 20 通过 | 预算、新种子、真实子进程退出码、train→evaluate→backup 顺序、重启不重训、失败保留、重复噪声不充当种子、Pareto 与留出边界 |
| 备份/恢复逻辑 | 11 通过 | SHA、保留最新状态、路径与压缩数据校验、metadata 容器、冲突拒绝、大小上限；这些是离线检查 |

近端模块恢复测试在 e29 或 e31 状态点序列化 Actor/Adam/引用/RNG，再用实际采样和 Adam 更新到 e32，比较 loss、参数、moments 和引用逐位一致。该机制测试不能替代整个物理环境训练进程的恢复验收。

原始回执：[pytest 日志](validation/local/unit_tests.log)、[JUnit XML](validation/local/unit_tests.xml)。调度统计测试使用明确标注的合成 fixture，只验证接口和统计规则，不是研究性能数据。

## 2. 开发期间的真实 CPU 集成调试

4 组实际 CPU＋pandapower 训练均完成 22 轮、2,112 个训练步、10 个验证回合：

| 配置 | 已验证内容 |
|---|---|
| `ANCHOR000` | 原底座真实更新、完整状态、策略导出 |
| proximal＋independent＋per_region＋boundary_gat | Actor/Reward/Bus/α 各 100 次更新，Cost 各 98 次，λ 100 次；四区 α 已分化 |
| small_step＋fixed | 实际弱聚合与固定惩罚更新；没有 λ 优化器 |
| boundary_mlp | 边界输入即使 GAT 关闭仍进入真实学习路径 |

使用新 evaluator 实际冷加载这些模型，核对动作映射和在线参数量，并完成 96 步物理 rollout；另对一个留出场景实际施加 `load×1.1、PV×0.9` 压力与共同噪声，完成 96 步。此处是工程检查，不进入候选选择。

对三种新配置的 policy export 和 fullstate 提取结果核对：Actor/Bus 权重一致、epoch 正确、参数量一致。组合路径在线参数量为 2,047,132；弱聚合＋固定惩罚为 1,994,969；边界 MLP 为 2,021,083。参数量不同也是后续解释收益时要考虑的变量。

这些调试发生在最终 helper 冻结之前，**不能直接作为最终代码的 runtime gate**。原始摘要见 [development_debug.json](validation/local/development_debug.json)。调试发现并修正了固定安全分支元数据仍显示旧 dual 配置、sidecar 覆盖 checkpoint epoch、形式任务读取返回值等集成问题。

## 3. 完整状态的文件恢复

真实 e22 fullstate SHA256：`a55cbafef6870a9593e6d54faa05efaffa637fdda27489db6bd69d45bf976a93`。

实际加载并校验其内嵌科学输出，恢复 **51 个文件、4,703,286 字节**，包括 `eval_metadata.json`；再次恢复具有幂等性。这证明字节完整性，不代表远端已经上传，也不等于换机器后的数值续训已通过。

## 4. 冻结代码的整体验收

**最终冻结 helper 的完整 CPU preflight 已通过。** 命令为 `python round3_preflight.py --root ... --workers 3`，最终 `status=PASS`，物理验证和完整状态恢复均为真。

- 18/18 份实际 Opts 展开；5 个开发日＋5 个新合成留出日均核对唯一数组指纹，未把留出策略结果用于候选选择。
- 5 类连续工程臂全部通过：anchor22、固定电气传播22、边界 MLP22、弱聚合＋固定惩罚32、近端联邦＋独立安全表示＋分区温度＋边界 GAT32。
- 两个 F 臂在第 30 轮聚合前均已有每区 850 次 Actor 更新。弱聚合实际应用参数，近端联邦只更新参考；32 轮终点每区 Actor/α 累计 1,050 次真实更新。
- 另一个相同组合在第 31 轮/2,976 步按预期以退出码 75 中断，从完整状态继续 96 步到第 32 轮。
- 连续与中断续训的模块、梯度、Adam moments、scheduler、replay、环境/验证环境、联邦引用、α、随机状态和 recorder 比较，**差异列表为空**。只规范化明确的 job 身份、各自输出路径和计时字段，数值状态未使用近似容差；此处不宣称逐字节比较全部压缩日志。
- 物理比较覆盖 3 条 96 步轨迹及 5 类压力工况；CPU 适配路径与独立载入的原 pandapower 对照通过，环境状态恢复后的下一步一致。
- 实际新增训练步 **15,552**；7 个训练进程（其中一个为预期中断、一个为恢复），60 个终点评估回合，另有 6 个物理对照回合，总计 66。独立物理验证计 577 个环境步、587 次潮流求解，单列记账。续训新增 96 步由预算账本逐次计量；旧结果字段 `new_environment_steps` 仍为模型 lineage 累计值，不能累加来统计尝试费用。

[验收索引](validation/local/frozen_preflight/INDEX.json) · [完整状态比较](validation/local/frozen_preflight/exact_resume_report.json) · [物理验证](validation/local/frozen_preflight/physics_report.json) · [预算与全部尝试](validation/local/frozen_preflight/budget_receipt.json) · [本地 CPU gate 原始回执](validation/local/frozen_preflight/cpu_runtime_gate.json)。

这些是本地工程证据，不是云端准入文件。云端必须按当前设备/软件版本实际运行自己的 preflight；归档中的绝对路径指向本次本地验证目录，大型工程状态不作为正式实验模型交付。

## 5. 云端必须完成的验证

1. 所选 GPU 上的实际模型梯度、优化器、状态保存和完整续训。CUDA 请求不得静默退到 CPU。
2. 若使用 CUDA 潮流，实际与 pandapower 对比并检查压力场景；默认混合后端也须检查物理环境。
3. GitHub 远端真实写入/重新下载 probe，以及每模型 state、metadata、策略和评估归档的 SHA 核验。
4. 200 轮终点、共同噪声评价、按训练种子配对、留出与压力结果、全部失败/重试账目。

本地验证支持进入云端工程验收。模块是否有效，要以这轮正式实验的配对结果判断。
