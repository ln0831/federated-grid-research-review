# Case69 Round3：模块替代与筛选

**最终状态（2026-11-17）：全部34个CPU正式模型完成200轮，2,570回合端点评价完成，680份完整状态远端核验，额外训练重试0。**

[最终中文结果与取舍](evidence/cpu_20261116/final_report/REPORT_ZH.md)、[原始证据/计数/恢复索引](evidence/cpu_20261116/final_campaign/README.md) 为本轮最终入口。并发上限16；确认阶段12个已登记任务同时训练。下文设计和历史阶段记录按各自时点解释。

这是九月原版 Case69 CI/EI 路线的独立后续包，继承 Round2 的 Context＋Bus 底座、物理环境、奖励配方和真实完整状态恢复。历史目录不改。交给云端 Codex 的完整任务见 [CODEX_CLOUD_INSTRUCTIONS_ZH.md](CODEX_CLOUD_INSTRUCTIONS_ZH.md)；本地验证范围见 [VERIFICATION.md](VERIFICATION.md)。

- 仓库分支：`work/case69-round3-module-screening-20261115`。
- 父提交：`fc780e7b48ade44db091107a023b7e12586cf99b`，来自 `work/case69-round2-parallel-20261114`。
- 计划与预算：[experiment_plan.json](experiment_plan.json)。接口：[ORCHESTRATION_CONTRACT.json](ORCHESTRATION_CONTRACT.json)。
- 原始依据：[Round2 结果报告](../13_causal_followup_20261114/analysis_artifacts/REPORT_ZH.md)。既有结果提供假设，本轮重新训练同后端对照。

## 1. 这轮具体比较什么

所有配置都使用固定 Case69 四区域、Q-only、外生 PV 有功、execution state / feasible interval，保留 Context＋Bus、原 CI/EI 更新及匹配的 Cost sidecar。`ANCHOR000` 的 F/G/S 分支关闭，但保留原联合 MLP mixer；它不是完全没有跨区联合建模。

| 候选 | 实际改变 | 想回答的问题 |
|---|---|---|
| `F_small_step` | 原动态聚合的 `fed_alpha=0.3` 再乘 `0.1`，有效混合步长 `0.03` | 降低参数覆盖幅度是否能减轻聚合伤害？ |
| `F_proximal` | 本地 Actor 和 Adam 保留；动态聚合只更新共享层参考，通过 `mu=0.001` 近端项训练 | 用参考约束代替直接覆盖，是否更适合异构区域？ |
| `G_fixed` | 用固定电气权重传播替代学习注意力 | 简单、固定的传播是否更稳定？ |
| `G_boundary_mlp` | 增加实际分区边界母线的 P/Q/V 与掩码，输入 MLP | 原 5 个区域摘要是否丢失了有用边界信息？ |
| `G_boundary_gat` | 与上项相同的边界输入和 MLP，再加入 GAT | 在相同边界信息下，图传播路径是否有净收益？ |
| `S_fixed` | 原安全 cost 上使用固定系数 `10.0`；不创建 λ 优化器 | 动态乘子更新是否是风险/损耗取舍不稳的来源之一？ |
| `S_independent` | Cost 使用独立局部 MLP 编码器（隐藏宽度 64），保留原 cost target 与动态 λ | 安全价值学习使用自己的表示，整条路径能否改善？ |
| `E_per_region` | 四区分别学习 α，目标熵按 `[8,3,3,5]` 动作维数匹配；Actor 和 target Q 同步使用 | 共享温度是否不适合各区不同动作维数？ |

边界输入取自**同一条 replay transition 的原始观测**，不会读取当前环境状态来拼旧样本。这里的 Q 是边界母线观测 Q，不是支路潮流，也不是 Q 裕度。独立安全编码器是局部 MLP，不是另一个 Bus-GCN。弱聚合只实现小步长，不包含 KL 接受阈值或安全回退。

本轮首先判断候选整条路径的净收益。`S_independent` 同时改变表示来源、梯度路径和参数容量，不能把收益仅归因为梯度隔离；F 候选也没有新增同后端原 F 对照。边界 MLP/GAT 输入相同，本次实测注册的在线参数总数均为 2,021,083：原 GraphMixer 在关闭图分支时也创建 GAT 参数。两者启用的计算/梯度路径和有效容量仍不同，不能仅凭相同总参数量宣称纯注意力因果效应。若路径有效，下一步再补有效容量、输入均匹配的机制归因实验。

## 2. 实验数量和晋级规则

| 阶段 | 配置与种子 | 新训练数 |
|---|---|---:|
| 同后端对照 | `ANCHOR000 × 2` 个共同开发种子 | 2 |
| 单模块筛选 | 8 个候选 × 相同 2 个开发种子 | 16 |
| 自适应组合 | 最多 2 个互补组合 × 2 个开发种子 | 最多 4 |
| 新种子确认 | 最多 3 个候选＋`ANCHOR000`，各 3 个全新训练种子 | 最多 12 |
| **总计** | 32 个研究模型＋2 个单列对照 | **最多 34** |

每个正式模型 200 轮、每轮 96 步。80/140 轮只作诊断，200 轮是比较终点。本计划不扩展到 400 轮。组合可以少于 2 个，确认可以少于 3 个；不要为了用满预算而组合无收益的模块。

计划最多 652,800 个正式训练步；额外重试最多 8 次，按每次 19,200 步保守预留，包含失败最多 806,400 步。工程验证另有累计 80,000 步预算，预检成功方案使用 15,552 个新训练步。评估回合及潮流调用单独记录，不能混作训练种子数。重跑预检和失败预检均保留账目。 `run_result.json` 中遗留的 `new_environment_steps` 在续训后仍是该模型 lineage 的累计步数，不能把多次尝试的这个字段直接相加。工程实际新增步看 `budget_receipt.json` 的逐尝试增量；正式队列以每次完整 19,200 步保守预留为预算约束，已知实际步数和未知中断段另列。

主评假设是确定性控制器，四个主要指标为越限频率、CVaR90、网损和实际 ΔQ。按同一种子配对，先在种子内平均场景/噪声，再比较种子间差值。保留 Pareto 取舍，不把两枚开发种子当成显著性证据，不只挑最好的种子。

确认种子固定为 `248411317 / 411136128 / 1714891088`，排除了 Round2 训练种子。新 5 日留出曲线在初始化时登记、预检时生成和核对指纹；选择候选之后才计算留出策略结果。它们仍来自同一个合成曲线生成器和固定拓扑，不代表真实外部数据或新拓扑泛化。

## 3. 云端环境与实际后端

| `--backend` | `--power-flow-backend` | 实际含义 |
|---|---|---|
| `cpu` | `pandapower_cpu` | 神经网络与潮流都在 CPU |
| `cuda` | `pandapower_cpu` | 神经网络在 GPU，潮流在 CPU；默认推荐入口 |
| `cuda` | `cuda` | 神经网络与潮流都在 GPU；必须通过与真实 pandapower 的数值比较 |

同一计划内使用同一训练后端。全部正式策略评估使用 **CPU Torch＋pandapower 参考路径**，以统一评价口径。GPU 利用率低不等于没用 GPU，CPU 潮流和小网络调用均可能限制吞吐；根据实测步速、CPU quota、RAM、VRAM 和磁盘调整并发。

下面以已存在的云端 Linux GPU 环境为例；根据实际持久磁盘修改路径。不要把训练结果存进 `/tmp` 或 Git 工作目录。

```bash
R3_REPO=/mnt/workspace/sac-rf-round3
gh repo clone ln0831/sac-rf-three-case-experiment-archive "$R3_REPO" -- --branch work/case69-round3-module-screening-20261115 --single-branch --depth 1
R3_CODE="$R3_REPO/september_original_retune/package/14_module_screening_20261115"
R3_VENV=/mnt/workspace/venvs/case69-round3
bash "$R3_CODE/bootstrap.sh" --venv "$R3_VENV" --device cuda --wheel cu128
R3_PY="$R3_VENV/bin/python"
R3_ROOT=/mnt/workspace/case69_round3_20261115
cd "$R3_CODE"
"$R3_PY" round3_plan.py init --root "$R3_ROOT" --backend cuda --power-flow-backend pandapower_cpu --python "$R3_PY" --backup-target github://ln0831/sac-rf-three-case-experiment-archive/case69-round3-20261115
```

若已存在 checkout，先查看 `git status`、当前分支与提交再更新，不能覆盖未提交工作。`bootstrap.sh` 使用隔离 Python 3.12 环境，固定 Torch 2.9.1 和已测试的依赖。CUDA wheel 可根据机器使用 `cu126/cu128/cu130`；安装选项来自 [PyTorch 官方历史版本说明](https://pytorch.org/get-started/previous-versions/#v291)。安装后执行真实 GPU 张量与反向传播检查；CUDA 不可用会报错。CPU 环境显式使用 `--device cpu --wheel cpu` 并在计划中选择 CPU。

## 4. 正式启动前完成实际验收

```bash
"$R3_PY" round3_preflight.py --root "$R3_ROOT" --plan-only
"$R3_PY" round3_preflight.py --root "$R3_ROOT" --workers 2
"$R3_PY" round3_backup.py --preflight --root "$R3_ROOT"
```

`--plan-only` 只检查 18 份真实 Opts、曲线/噪声身份和预算，状态为 `PLAN_VALIDATED_RUNTIME_PENDING`。完整预检还会：

1. 做真实物理轨迹/压力场景验证；CUDA 潮流必须实际与 CPU 参考比较。
2. 运行真实张量和梯度机制测试，检查参数、优化器、学习温度及 Cost 编码器更新。
3. 跑 5 类工程臂；F 相关臂到 32 轮，跨过 warmup 后的第 30 轮聚合。
4. 对近端联邦＋独立 Cost＋分区 α＋边界 GAT，比较连续 32 轮与 31 轮中断后续到 32 轮的完整状态、下一段训练与轨迹。
5. 固定代码哈希、实际软件/硬件后端和证据哈希。代码或运行环境变化会使旧 gate 失效。

完整预检完成后、正式训练前，还须按 [整轮账目与 gate 证据归档](CAMPAIGN_RECOVERY.md) 保存其完整依赖；运行期间每 30 分钟及每阶段结束再归档队列和预算。

预检不是训练效果证据。备份预检会实际写入并下载核验一个小对象；本地副本、排队记录和上传返回成功都不能替代远端核验。Release 使用草稿，模型大文件不进入 Git。

## 5. 并发训练、评估与持续备份

在持久会话（例如 tmux）启动备份 watcher，等 `backup_watch/status.json` 显示 `RUNNING`：

```bash
"$R3_PY" round3_backup.py --watch --root "$R3_ROOT" --interval 60
```

另一持久会话运行队列：

```bash
"$R3_PY" round3_queue.py run --root "$R3_ROOT" --stages control development --workers 2 --status-interval 1800
"$R3_PY" round3_queue.py status --root "$R3_ROOT"
"$R3_PY" round3_analysis.py --root "$R3_ROOT" --stage development --verify-traces
```

每个 worker 依次完成 **train → evaluate → remote backup**；同一并发槽覆盖三个阶段。每 worker 的 BLAS/Torch 线程固定为 1。结合预检测量单 worker 和 2/4 worker 的资源与吞吐；只有总吞吐提升且 CPU quota/RAM/VRAM/磁盘充足时才提高。**在正式批次启动前确定并发，或等当前批次全部进入终态后再调整下一批。不要为调并发按 Ctrl+C：它会把中断信号传给在跑模型，续训仍计一次额外尝试。** 不另起第二个 supervisor；监督进程意外丢失时，先查看仍在运行的子进程与回执再恢复队列。

每个开发模型评估 5 日：确定性 `k=0` 各 1 次、`k=0.5/1` 各 3 次，共 35 回合。每个确认模型还评估留出名义场景 35 回合，以及 4 种压力条件的 `k=0/1` 共 80 回合，合计 150 回合。

watcher 每 10 轮完整状态产生后上传并核对远端 SHA；**只有对应远端凭据已持久保存，才删除不属于 latest/previous 的旧完整状态**。最新两份保留，正式策略与评估轨迹另备份。watcher 停止/心跳过期会阻止队列启动新训练；已有子进程状态仍保留。上传失败时先恢复备份，不删除未验证状态来腾空间。

## 6. 组合与确认，继续完成整轮

读取 `analysis/development/REPORT.md`、`selection.json`、`seed_endpoints.csv` 和 `paired_seed_summary.csv`。优先考虑两个共同种子方向一致、风险可接受且位于 Pareto 前沿的路线；分别看确定性、随机执行和 ΔQ 的代价。若有互补机制，生成 JSON 数组，例如：

```json
[
  {"candidate_id":"X_boundary_safe", "sources":["G_boundary_gat","S_independent"], "rationale":"这里填写实际开发证据与互补理由"},
  {"candidate_id":"X_prox_entropy", "sources":["F_proximal","E_per_region"], "rationale":"这里填写实际开发证据与互补理由"}
]
```

这是文件格式示例，**不是预先指定胜出组合**。不要同时合并互斥的 graph/safety/federation 模式。

```bash
"$R3_PY" round3_plan.py combinations --root "$R3_ROOT" --file "$R3_ROOT/selections/proposed_combinations.json"
"$R3_PY" round3_queue.py run --root "$R3_ROOT" --stages combination --workers 2 --status-interval 1800
"$R3_PY" round3_analysis.py --root "$R3_ROOT" --stage development --verify-traces
```

选择 1–3 个值得确认的候选 ID 后执行；`ANCHOR000` 自动加入，不能漏掉：

```bash
"$R3_PY" round3_plan.py confirm --root "$R3_ROOT" --candidates SELECTED_ID_1 SELECTED_ID_2 --rationale '填写基于两个开发种子的具体选择理由'
"$R3_PY" round3_queue.py run --root "$R3_ROOT" --stages confirmation --workers 2 --status-interval 1800
"$R3_PY" round3_analysis.py --root "$R3_ROOT" --stage confirmation --verify-traces
```

若所有候选均被 000 稳定支配，记录停止理由，可以不消耗组合/确认预算；若方向不一致，可选最有价值的一条不确定路线作新种子验证。确认登记后不得根据留出结果重新挑候选或重写开发选择。

## 7. 恢复和故障处理

模型 portable receipt 只覆盖其中列出的模型与文件。整轮恢复还需独立的队列、计费账目和 gate 依赖；完整步骤及可执行归档命令见 [CAMPAIGN_RECOVERY.md](CAMPAIGN_RECOVERY.md)。账目不完整时不能从零建立队列；未结清尝试仍按保守预留处理。

- 队列为每次尝试保存 argv、日志、真实退出码；监督进程重启会检查子进程身份与独立退出回执。训练恢复必须用完整 state，不是只加载 Actor 权重。
- `round3_queue.py retry --root ROOT --job-ids JOB_ID --reason '实际修复原因'` 用于同一源码/runtime 身份下的临时故障恢复，旧失败和预算仍在。**重做 preflight 不会改变旧 checkpoint 的身份**；修改受哈希绑定的代码后，保留旧证据，另登记受影响任务的新身份与累计预算方案，不能把普通 retry 当成跨版本续训。科学上的越限/潮流失效结果不能靠换种子重跑抹去。
- 原 checkpoint 包含 Actor/Reward/Cost/target、Adam、scheduler、四区 α、replay、环境状态、随机状态、联邦窗口/参考、科学日志的原字节前缀。独立 policy 导出须与 `eval_metadata.json` 配套保存；完整状态也内嵌了该 sidecar。便携恢复工具先校验备份再还原；要保持原绝对路径、相同代码与 runtime，不能改 job JSON 来绕过身份校验。
- 详细恢复命令见 `round3_backup.py --help`。跨 GPU 型号/软件版本只可作另立身份的重现实验，不能冒充逐位续训。
- CUDA 报错不静默降级 CPU。先保存错误、后端、已计费步数和最后断点；修复后重新做受影响验收。

## 8. 最终应写回仓库什么

将代码修复和小型结果文件提交到本分支；大模型/完整状态/压缩轨迹放对应草稿 Release，Git 保存索引与核验凭据。建议 `evidence/current/` 中包含执行状态、所有尝试清单、逐种子端点、配对比较、确认与压力报告、实际后端与峰值资源、备份/恢复索引。

中文报告应明确回答：哪些路径支持保留、哪些有害、哪些种子敏感；新增模块是否带来可复现净收益；改善风险付出多少损耗/动作变化代价；剩余证据是否足以归因。未完成/失效/预算停止要如实写出。

### 实现入口

| 文件 | 作用 |
|---|---|
| `runtime/train_gnn.py`、`runtime/r3_learning.py`、`runtime/r3_graph.py` | 明确隔离的新机制及原 CI/EI 训练接入 |
| `round3_profile.py`、`round3_runner.py`、`round3_capture.py` | 实际参数、后端与完整恢复记录 |
| `round3_plan.py`、`round3_queue.py` | 冻结配置、分阶段注册、并发与失败账目 |
| `round3_evaluate.py`、`round3_analysis.py` | 同噪声物理评估、留出/压力、按训练种子配对 |
| `round3_preflight.py`、`round3_backup.py` | 真实验收与核验后备份清理 |

