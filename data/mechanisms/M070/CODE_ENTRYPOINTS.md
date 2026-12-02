# 从代码哪里开始

先依据 `CELL_SOURCE_BINDING_36.csv` 选对项目。三套 `project` 目录都包含原生 SAC 和图方法文件，但历史运行使用哪个入口由 cell 分组与冻结配置决定，不按文件是否存在推断。

| 历史配置范围 | 目录（位于 `01_training_code`） | 登记源码版本 SHA256 |
|---|---|---|
| case33/141 P0/P1 | `01_最新完整方法/project` | `12c91c2216e5cf2ea98f0b3d98e0407c3e1af1dccd1ed13a5863d8ed6c16fb1e` |
| case69 S0/S1/P0/P1 | `02_case69实验原版/project` | `ba555fb01bc8989f2b6d8aaa83485ca379ddbce0424375e56f8af8dd92b6cc7b` |
| case33/141 S0/S1 | `03_case33_141原生SAC实验版/project` | `2639120d18b5ca8031b8b0bb63678db42b7082ce17413da3b5955959fa1e1864` |

每套项目的主要阅读入口：

- `source/train_fmasac.py`：S0/S1 原有 SAC，不能用图模型的 G0 替代。
- `source/train_gnn.py`：P0/P1 完整方法训练载体。
- `source/networks.py`、`source/networks_gnn.py`：网络与价值结构；实际启用方式继续追踪训练入口。
- `source/global_bus_gnn_encoder.py`、`source/bus_gnn_encoder.py`：图编码相关实现；两个文件存在不代表同时使用。
- `dynamic_actor_federation.py`、`dynamic_actor_optimizer.py`、`dynamic_actor_runtime.py`、`dynamic_actor_window.py`：共享、优化器状态和窗口逻辑。
- `source/safe_rl_r2_runtime.py`、`source/safe_rl_episode_constraint.py`、`source/safe_rl_cost_critic.py`、`source/lagrangian_constraint.py`、`source/safety_cost.py`：风险路径相关实现；依实际训练调用链核查，不把历史备选模块一概当作当前启用。
- `source/reward_variants.py`、`source/reward_dev_execution.py`：Reward 接口。
- `source/sac_rf_training.py`、`source/sac_rf_evaluation.py`、`source/sac_rf_metrics.py`：本轮训练/评价/指标接入。
- `source/env_33.py`、`source/env_69.py`、`source/env_141.py`、对应 loader、`source/q1_vvc_protocol.py`：物理环境、参数与 profile。
- 每套项目的 `tests/`、`protocols/`、`runners/` 和同级 `frozen_run_configs/`：已有测试、协议、驱动和冻结配置。旧测试本次没有重新运行。

以上是文件定位指南，不是新增算法正确性证明。`CODE_FILE_INDEX.csv` 给出本包实际文件位置。结果身份、初始化和硬件/attempt 差异见 `02_final_results/CELL_STATUS_36.csv` 及对应 evidence。
