"""Build versioned review documents from read-only audit receipts. No experiments."""
from pathlib import Path
import csv
import html
import json
import re
import pandas as pd
import markdown

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT.parent
PREV = PARENT / 'optimization-design-20261202'
sources = {r['id']: r for r in json.loads((ROOT/'evidence/source_audit.json').read_text(encoding='utf-8'))}


def expand(text):
    def source_link(m):
        sid, line = m.group(1), m.group(2)
        record = sources[sid]
        if line:
            assert int(line) in [x['line'] for x in record['lines']], (sid, line)
        return f'[{sid}' + (f' L{line}' if line else '') + '](' + record['github_url'] + (f'#L{line}' if line else '') + ')'
    return re.sub(r'\[\[(F\d+)(?::(\d+))?\]\]', source_link, text).strip() + '\n'


def write_doc(name, text):
    text = expand(text)
    (ROOT/(name+'.md')).write_text(text, encoding='utf-8')
    body = markdown.markdown(text, extensions=['tables', 'fenced_code', 'toc'])
    # Keep navigation within this version's rendered documents; CSV/JSON links remain unchanged.
    body = re.sub(r'href="([^"/:]+)\.md"', r'href="\1.html"', body)
    css = 'body{font-family:"Microsoft YaHei",sans-serif;color:#172337;background:#f5f7fa;margin:0;line-height:1.8}main{max-width:1120px;margin:28px auto;padding:38px;background:white}h1,h2,h3{line-height:1.4;color:#163a5c}h2{border-bottom:1px solid #cbd8e4;padding-bottom:8px;margin-top:36px}table{border-collapse:collapse;width:100%;font-size:14px;margin:18px 0}td,th{border:1px solid #d9e2ec;padding:9px;vertical-align:top}th{background:#edf3f9;text-align:left}code,pre{font-family:Consolas,monospace}pre{background:#eef3f8;padding:16px;overflow:auto}a{color:#175e9b;overflow-wrap:anywhere}blockquote{border-left:4px solid #6a94b6;padding-left:18px;color:#425569}p,li{overflow-wrap:anywhere}@media print{body{background:white}main{margin:0;padding:0}thead{display:table-header-group}tr{break-inside:avoid}}'
    page = '<!doctype html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>'+html.escape(name)+'</title><style>'+css+'</style><main>'+body+'</main></html>'
    (ROOT/(name+'.html')).write_text(page, encoding='utf-8')


report = r'''
# 联邦电网优化方案：可行性复审

2026-12-02 · 研究方案 v2 · 两轮自我对抗审查，不是独立专家评审。

**结论：方向 A 有条件值得做；此前方案需要修订后再进入工程诊断。B 暂时是可行动作与信息条件的诊断备选，C 暂缓。现在没有证据保证任何新方向能稳定超过 base。** 本轮发现的主要问题在方案的实施和因果解释中，不能据此宣称已经找到了原实验失败的唯一根因。

这里评估“能否实现、能否区分原因、成本能否约束”，而不是给尚未运行的方法打成功概率。原项目、原报告和上一版方向包均保留。新的验证合同见 [修订后的最小验证方案](修订后的最小验证方案.md)。本轮未修改训练实现，未加载权重、训练、推理、构建电网环境或执行潮流。

## 1. 方向排序与可行性判断

| 方向 | 现有证据 | 工程可行性 | 当前决定 |
|---|---|---|---|
| A：确定性部署对应的 Cost 目标、Actor 安全项和 dual | R4 同轮存在执行方式改变后安全排序反转；折扣成本下降也未保证全天风险下降。但这些只是机制线索 | 中等改动：一阶 TD、Actor 均值路径、Cost 链已有；配置、采样门控、梯度及记录合同要补齐 | **首选，但先做工程诊断，再小规模比较 A1/A2，并用同期 A0 判断是否解决 base 问题** |
| B：实际 Q 的受约束修正 | 有明确执行器物理映射；尚无证据证明同信息条件下有足够的低代价修正空间 | Oracle 诊断较可行；可部署控制器难度中高，缺预测误差处理、无副作用试算和闭环预算验证 | **备选，先检查有限候选；满足条件再考虑 QP** |
| C：Cost ensemble 保守估计 | 原校准既有高估也有低估；尚未确认危险动作上的系统低估 | 参数内存增量可控；相关性、同策略校准和决策收益仍未解决 | **暂缓，不因“多一个 critic”容易就先做** |
| H：A 的全天目标后续消融 | 折扣起点成本与全天评价有直接符号冲突 | 成本 γ 接口和数值尺度需要独立处理；已有时间信息可以复用 | 不列为第四条并行主线；A/D0 支持后再考虑 |

“证据强”在此表示问题现象可核查，不表示对应解法已被证实。历史 S/Twin/联邦负面结果继续保留，不能用方案新名称绕过已有反证。

## 2. 支持 A 的事实，以及它们不能证明的内容

R4 的同轮、同种子、holdout nominal 比较，`SINGLE_S_INDEPENDENT` 相对 `SINGLE_ANCHOR`：确定性执行下，折扣起点成本均值约下降 **11.78%**，全天深度成本反而上升 **4.01%**，越限率上升 **4.81%**，CVaR90 上升 **2.83%**。3 个种子中，起点成本均下降，但全天深度和 CVaR 各有 2 个种子恶化。相同方法对比在随机执行下，越限率均值约下降 **5.64%**，CVaR90 下降 **11.96%**。这些数值来自上一阶段已复算表，本轮没有增加独立训练样本；[逐指标原表](../optimization-design-20261202/tables/within_round_summary.csv)、[逐种子符号冲突](../optimization-design-20261202/tables/proxy_sign_conflicts.csv)。

这些结果支持“评价策略和风险功能需要明确区分”。它们还不能区分：Cost 估计偏差、Actor 安全梯度、折扣时域、随机行为覆盖以及种子差异各占多少。Round3/Round4 同时改变了训练种子、场景和执行实现，不能直接拼接成对照来认定 CPU/GPU 或某个模块是根因。

还应纠正一个过强解释：**随机训练、确定性评价本身不是 SAC 的实现错误。** SAC 优化随机策略，官方基准也使用无动作噪声的均值策略评价。因此 A 是针对本任务确定性安全目标设计的待验证混合变体，不是已证实必要的修复。[SAC 算法说明](https://spinningup.openai.com/en/latest/algorithms/sac.html)、[官方评价协议](https://spinningup.openai.com/en/latest/spinningup/bench.html)。

### A 的实现已有基础，但不能只改一行采样

Actor 的 `forward` 返回高斯均值和 log-std；可微的部署动作是 `tanh(mean)`。现有评价函数最终转成 NumPy，不能直接拿它构造训练安全梯度。需要在 target、Actor 安全项和初始状态 dual 三处统一动作策略，并保留 reward/entropy 路径。确定性安全项不直接作用于 log-std 专用输出头，但共享主干变化仍可间接改变探索。[[F01:25]]、[[F12:57]]。

原配置锁定 `NSTEP_TD`、n=3、`cost_data_control_horizon=3`。底层允许 `1STEP_TD`，但只把 n 改成 1 会违反类型约束；搜索配方目前也没有完整暴露这些因素。因此工程工作是补齐明确配置与校验，而不是重写 SAC。[[F06:70]]、[[F09:75]]、[[F10:332]]。

**新的关键混杂因素是更新可用性。** 训练器先尝试构造 `cost_data_control_horizon`，失败会跳过 Cost 更新。一个已归档 R4 S 运行中，Actor/dual 各更新 17,200 次，Cost critic/mixer 更新 16,910 次，相差 290。该计数不能单独证明 290 次的全部原因，但源码确实存在 horizon 门控；把三步目标改成一步的同时把数据可用 horizon 改成 1，可能同时改变有效更新量。[[F05:2887]]、[[F05:3034]]；[计数证据](evidence/resource_accounting.json)。

修正：A3/A1/A2 都先保留相同的三步数据可用性规则；A1/A2 只使用一步目标所需的当前 transition 与下一观测。记录 replay 索引、有效 mask 和实际更新数。不同策略训练后轨迹会分化，不能要求它们的全部状态字节永远相同；要控制的是采样规则与更新机会，并披露剩余差异。若希望额外利用一步 TD 的更多样本，另设工程因素，不能把收益全归给动作策略。

## 3. D0 校准需要改写，否则会检验错误对象

旧 Cost critic 的名义后续策略是随机 π，且有多步、离策略近似误差。把确定性动作 μ 输入旧 `Qc(s,a)`，最多是在问“第一步 μ，随后按旧名义策略继续”的成本；**这不会把旧网络变成 Qμ**。因此不能用旧 `Qc(s,μ(s))` 与全程确定性的 MC 差，直接证明确定性 critic 校准失败。新 A2 训练后才有其自身的确定性目标 critic。[[F05:3034]]、[[F05:3074]]。

零训练诊断仍可比较同场景下两种执行方式的真实风险，或检查旧 critic 与它名义后续策略匹配的回报。实际条件校准必须记录初始状态、首动作、后续策略、折扣、终止和噪声副本；一条轨迹上的 suffix return 是一个实现回报，不是该状态的精确条件期望。无需先证明一个尚未训练的 Qμ 校准正确才能开始 A。

资源也要改写：20 个完整回合 ×96=**1,920** 步，可以产生轨迹及沿途实际 suffix 回报；若从这 20 回合的每个状态分别重跑到终点，则每一种后续规则、每个噪声副本需要 `20×(96+…+1)=93,120` 次环境推进，还不含重建状态。可以先每条轨迹选 t=0/24/48/72 四个探针，共 `20×(96+72+48+24)=4,800` 次推进/后续规则/副本，并报告采样局限。[复算](evidence/numerical_audit.json)。

### 预算看起来宽松，不代表安全项没有作用

不能仅因最终评价 MC/d 很低就取消 A，或认定应进一步收紧预算。源码使用 `λ=softplus(ρ)` 并通过 Adam 更新 ρ。按原 λ初值 10、步长 0.0003、预算 0.001192998，在“预测成本恒为零”的纯标量示例中，17,200 次更新后 λ仍约 **4.85**。这只是说明初值和有限更新速度可能保留明显惩罚；不是原训练 λ 历史，也不证明实际安全梯度非零。[[F08:168]]；[可复算示例](tables/scalar_dual_illustration.csv)。

决定预算分支需要实际 λ、dual 残差与安全梯度量级；缺日志应保留未知。本轮对冻结树和一个指定 Release 的检查，未取得该运行完整逐 epoch λ/梯度日志；这不等于整个 GitHub 没有这些记录，也不能从最终 checkpoint 反推训练轨迹。

## 4. H 的可行性：已有时间信息，不应重复加入

原方案把 `cost_time_context_enabled=False` 视为可能需要补时间信息。复审发现，R4 实际启用了 `retune_execution_state`，观测尾部已经有时间相位 sin/cos 与剩余回合比例；独立 Cost 编码器保留整个 raw observation。该配置只关闭额外 Cost 专用通道，**不代表 Cost 不知道时间**。[[F02:78]]、[[F11:124]]；[有效配置](evidence/resource_accounting.json)。

因此 H 两臂应复用已有时间尾部，不增加新输入；如果另加 τ 通道，必须明确它是冗余特征消融。另一项真实工程缺口是目前 Cost 多步回报和 Cost 更新使用 reward 的 `opts.gamma`。H 必须单独引入并记录 `cost_gamma`，不能改全局 γ而一起改变 reward 任务。[[F05:2896]]、[[F05:3128]]。

从原始成本改成 `c/Zγ` 或 `c/96`，不只是单位变化：它改变 Cost MSE、梯度裁剪及 Adam 数值条件。`λ_new=Zλ_old` 只保持代数项 λQc 的量级，并不保持 softplus/Adam 的训练动态。H 需先做数值合同验证，现阶段不宜与 A 一起批量展开。第96步虽然 profile 索引循环到0，episode 已终止，Cost target 不得继续 bootstrap；失败终止成本仍须显式计入。[[F04:601]]。

## 5. B 的主要障碍是时序和试算接口

### 决策时序不是“拿当前网络计算 QP，再直接执行”

| 时刻 | 原环境实际行为 | 策略可获得的信息 |
|---|---|---|
| 观测阶段 | 读取当前网络 P/Q/V、已执行 Q、当前能力、时间尾部 | 当前已执行状态；观测函数不读下一个 profile |
| 策略输出 | Actor 根据当前观测给归一化命令 u | 尚未读到下一时刻真实负荷/PV |
| step 内部 | 先推进 profile，改变负荷/PV/上级电压，先做 Q 能力投影 | 下一状态此时才被环境应用 |
| 动作执行 | 再根据新的能力和 previous-Q 将 u 映射成 Q，求潮流 | 原策略的命令已在此前给出 |

这是源码明确保留的 delayed-action 协议。[[F02:8]]、[[F03:631]]、[[F04:610]]。

原 B 若在 profile 推进后读取真实状态并筛选候选，相比原 Actor 增加了未来外生信息。它可作为**精确信息下、已测候选的诊断参考**，不能当作同信息算法增益，也不是全局最优上界。可部署 B 必须在原决策时刻，使用当前观测或事先定义的预测量；使用全网状态估计或预测本身也要声明新增信息成本。不得悄悄把环境顺序改成“先观测下一 profile 再选动作”。

### Q 修正必须经过原命令接口

对 `feasible_interval` 映射，profile 能力投影后有 `L=max(-cap,qprev-ramp)`、`U=min(cap,qprev+ramp)`。当 U>L，可用 `u=2(q-L)/(U-L)-1`；U=L 时选合法占位命令并核对实际执行值。其他参数化须用其自己的逆映射。直接向网络写入候选 Q 会绕开协议，不能作为控制器实现。[[F04:467]]。

在可部署预测版本中，预测 L/U 不一定等于执行时真实 L/U，所以期望 Q 不保证精确执行；必须记录预测误差和实际映射误差。动作前强制能力投影、控制动作增量、相邻时刻实际 Q 变化也应分列，最终仍按原 actual-ΔQ 指标比较。

### 候选试算不是无副作用调用

本次检查未发现现成的完整事务式候选试算接口。调用 `step` 会推进 profile、计数、previous-Q、网络及指标等状态。实现 B 前需要可验证的 snapshot/restore 或隔离副本，覆盖 RNG、设备 Q、profile 游标、episode 计数、统计项与后端缓存；只保存网络 Q 或一个 federation pre-action 状态不足以证明恢复完整。必须先通过 no-op 和回放一致性检查，再比较候选。

960 个状态×3候选的 **2,880** 次潮流只是候选部分。元数据给出 19 个动作坐标；若都需要有限差分，单边扰动另需 `960×19=18,240` 次、中心差分另需 **36,480** 次，另加参考点、重建及闭环评价。边界点可能不能双向扰动，求导方案需单独说明；批处理改变耗时，不改变被计算的网络状态数量。[动作维度来源](evidence/cloud_inventory.json)。

先用少量有限候选测试是否存在受控代价的修正，比直接写 QP、蒸馏或 residual actor 更合算。单状态“slack 下降”不等于原越限率/CVaR 改善：可能把一个深越限变成多个浅越限。同状态接受条件须同时约束越限计数和原 z 指标，并经完整闭环比较全天 CVaR。沿修正轨迹对 base 动作的逐步网损/ΔQ约束，不保证相对独立 base 轨迹的全天预算。

## 6. C 的成本可控，但进入证据还不足

一个已归档 S 模型的 Cost critics+mixer 共 699,367 个可训练参数。若使用三套完整独立 Cost 链而不是一套，额外可训练参数和 target 参数各 1,398,734 个；按 FP32 权重、梯度、Adam 一/二阶矩及 target 合计约 **26.68 MiB**。这是参数状态估算，未含激活、replay、分配器、框架缓存，不能拿它承诺显存峰值或训练时长。[参数表与计算](evidence/resource_accounting.json)。

若三头仍共享编码器或 mixer，std 不能直接表示完整联合 Cost 估计的不确定性。即使三套独立，也可能高度相关。建议保留同容量 β=0 对照，只在同策略校准及危险动作排序确有低估问题时研究 β>0；不把 ensemble std 说成有置信覆盖率的上界。现有原校准的混合偏差使这一方向优先级仍低于 A。

## 7. 结果目标与资源是否现实

2%的网损/ΔQ工作上限有历史均值上的可达线索，尚无稳定性保证：R3 的 S 和 GS 在 nominal deterministic 的两项安全均值改善且满足 +2%效率限制，但逐种子四项联合通过都只有 **1/3**；R4 的 S、Twin、Twin+S 对 SINGLE_ANCHOR 均未同时改善两项安全均值。不能把“历史均值可行”升级成“新方法很可能逐种子稳定达标”。完整 +1%、+2%、+5%描述性结果见 [预算敏感性表](tables/historical_budget_feasibility.csv)。

2个种子适合筛选，3个新种子应称“扩展复查”，不称已验证普遍鲁棒。作为分辨率示例，在独立、无平局、方向概率0.5的双侧符号检验中，即使全部同向，n=3 的 p=0.25，n=5 为0.0625，n=6 为0.03125。它不使用效应大小，也不是样本量或功效论证，不能据此机械规定“6个就够”。[计算表](tables/sign_test_resolution.csv)、[精确二项检验接口](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html)。

| 工作 | 修订后的资源认识 |
|---|---|
| A 开发四臂×2种子，200×96步 | 上限153,600训练环境步；分阶段启用，评价、校准和工程诊断另计 |
| A0/A1/A2×3新种子 | 172,800训练环境步；开发通过后才讨论，属于扩展复查 |
| D0轨迹与稀疏条件探针 | 1,920轨迹步不等于充分校准；稀疏探针每规则/副本4,800步另计 |
| B候选及导数 | 候选2,880；有限差分另18,240或36,480；不是总潮流成本 |
| H或C各两臂×2种子 | 每分支76,800训练步，均不是默认启用预算 |

不承诺 GPU 小时。归档运行有 `elapsed_scope=current_process`、`resumed=true`，不能直接用一个进程耗时推导全矩阵耗时；设备、恢复、导数和评估成本也不同。

## 8. 云端资料与实际运行条件

12个本地小型源码文件已逐一与 GitHub 固定提交 `627e3e4b8ac8003728f026e117a03b68ee014df1` 的 blob 校验，必要的 R4副本一致；因此本轮复用本地源码有远端身份支撑。[源码与行号收据](evidence/source_audit.json)。

远端检查包括冻结树13,705项，以及一个 R4 S 确认运行的 draft Release（ID460104809）。为检查恢复范围，仅在内存读取219,749字节元数据包和18,015字节恢复索引；只解析选定 JSON，没有加载包内 epsilon 数组，也没有保存原始归档。重复核查的传输不应说成“零下载”，但没有获取权重或46MB级最终归档。[云端收据](evidence/cloud_inventory.json)。

该索引明确 `runtime_restore_tested=false`。这不证明恢复失败，只说明这份记录没有证明运行恢复成功；GitHub 备份存在也不等于当前有可用的云端会话。下一阶段如需诊断，先在权重原有云端确认访问、依赖、恢复与同后端基准一致性，再导出小 CSV。现在的工程就绪状态为**尚未验证**。

## 9. 推荐的下一步与可证伪条件

建议把下一阶段目标限定为：**确认确定性部署 Cost 变体可以被公平实现，并检验它是否带来同期 base 之上的安全收益。** 先补齐工程合同，首轮只开 A 的必要矩阵；预算调整、H 和 ensemble 不同时加入。

若 A2 只胜 A1而不胜 A0，说明它改变了安全机制，却尚未解决“不如 base”；若连 A1都不胜，或仅折扣成本改善而全天风险不降，就降低该方向优先级。若明显收益来自额外 Cost 更新、改变信息或换后端，先修比较再下算法结论。若安全改善但效率超出工作预算，只能报告可解释的取舍。

B 可以在 A 不成立时提供另一种价值：回答低代价可行动作是否存在、信息误差是否是主要障碍。Oracle 成功而因果控制器失败，不能继续堆 Actor 模块；应转向明确的预测/信息问题。所有候选失败也不证明电网物理不可行，只约束已经检验的候选和模型。

本轮完成的是方案与证据修订。动态梯度、快照恢复、云端恢复和真实性能仍是下一阶段待验证项，没有被标为“通过”。
'''

protocol = r'''
# 修订后的最小验证方案 v2

2026-12-02。用于下一阶段讨论，不代表已启动实验。它替代上一版有关 D0 校准、A 的 horizon 控制、H 时间信息、B 信息时序及资源估计的设计；原报告保留，不覆盖历史。

## 1. 固定目标、比较对象与评价身份

工程锚点 A0 是同期生成的 `SINGLE_ANCHOR`：Round4 的单 reward-Q 配方及原 Bus/Context、观测、动作参数化、分区、200×96步、温度、后端、检查点规则。它不是原生 S0。A3/A1/A2 使用同一 `SINGLE_S_INDEPENDENT` 容量与输入；A2对A1回答动作策略机制，A2对A0回答整套方法是否解决 base 问题，后者不能当作纯单因素因果比较。

主目标：确定性执行的越限率和原 CVaR90 均值下降，全天深度不恶化，潮流失败不增加；网损和原 actual-ΔQ以 +2%为暂定工程上限，并列 +1%、+5%描述性敏感性。越限率约10%改善是候选目标量级，不是已证明可达的门槛。最差种子恶化超过10%可作扩算警戒，阈值须在运行前冻结。基准为零时使用预设绝对容差，不能计算相对改善率。它们都不是电网法规或统计等效界限。

训练种子是独立单位；先汇总同种子场景/噪声，再同种子配对。旧 holdout 已被研究使用，新方向另冻结开发、扩展复查、压力场景身份。后端和设备固定；共享初始化、数据及行为随机流可核查，额外 Cost 随机流隔离。新策略导致的数据分布变化属于方法结果，不能用“相同种子”声称所有训练样本相同。失败、恢复与不合规运行全部留档。

## 2. 在任何完整训练前通过工程检查 G0/G1

| 检查 | 需要通过的具体条件 | 当前状态 |
|---|---|---|
| G0 云端可运行 | 原有权重可访问；依赖及后端身份明确；模型与配置哈希匹配；同协议固定场景恢复/评价可对照 | 未执行；备份索引不证明运行恢复成功 |
| G1 配方 | 显式记录 target_type、n、data_control_horizon、cost_policy、cost_gamma、成本/预算单位、输入及容量；非法组合报错 | 底层路径存在，接口未实现 |
| G1 可微动作 | 训练用 `tanh(actor.forward(state)[0])`；Actor安全项保留梯度；target/dual按用途detach；不复用NumPy评价接口 | 源码可行，动态梯度未检查 |
| G1 多区域语义 | target/dual全部区域使用同一π或μ规则；更新区域i时按原合同冻结其他actor；Cost critic/mixer同语义 | 待验证 |
| G1 样本可用性 | A3/A1/A2统一三步可用性规则；记录索引、有效mask、跳过原因、Cost/dual/Actor实际更新数 | 原日志有更新数差异；不能先假设一样 |
| G1 无效安全项对照 | λ=0或安全项关闭时，公共路径及随机流无意外改变；检查额外采样是否消耗行为RNG | 待验证 |
| G1 回报与终止 | 构造可手算的短transition检查一步/三步target；96步终止和失败成本正确 | 下一阶段少量工程检查，不是性能实验 |

这些检查只要求小规模固定输入/少量更新，不应先跑完整200 epoch才能发现配置错误。本轮没有执行它们。未通过时停止该分支，保留记录。

## 3. D0：只诊断已有对象，避免循环先决条件

先找同一次训练的 λ、dual Qc−d、梯度范数/夹角及Cost误差记录。每 epoch首次更新快照不等于全epoch均值；未保存的历史不能从终点模型恢复。若现有证据已经足够，不需要为了仪式额外采样。

如需要云端新诊断，先2个已有训练种子×2个模型×5个开发场景，共20条确定性轨迹/1,920步；随机执行另计轨迹数和共同噪声副本。导出小CSV包含状态/场景/模型哈希、t、实际Q、原风险指标、Qc、λ及评价策略身份。

| 诊断对象 | 合法的回报参照 | 不能声称的内容 |
|---|---|---|
| 旧名义Qπ(s,a) | 同状态同首动作a，后续随机π，注明n-step/离策略近似 | 不是Qμ，也不因输入a=μ就自动改变后续策略 |
| 旧模型全程μ的轨迹 | 真实确定性部署风险；可报告沿途suffix实现回报 | 不能直接据旧Qc与其之差认定确定性critic估计偏差 |
| 新A2的Qμ | A2训练后，同状态同首动作、后续μ、同γ/终止 | 在A2之前不能要求它先校准通过 |

条件MC若需要重启状态，先每条轨迹 t=0/24/48/72 四个探针：4,800次推进/后续规则/噪声副本，状态重建另计。完整逐状态suffix重跑为93,120次，而非1,920次。单个随机副本不能精确估计条件期望；预算不足就减少问题范围，保留不确定性。

进入 A 的门槛是：问题现象有复算支撑、配置/梯度合同可检查，且安全梯度有作用或其强弱可测；不要求先证明 A 一定有效。若实际记录显示安全梯度长期可忽略，优先研究预算/尺度；只看 MC<d 不足以作此判断。若日志缺失，先工程诊断，不凭空设定根因。

## 4. A：唯一优先的训练矩阵

μ定义为`tanh(高斯均值)`，不是变换后随机动作的精确数学期望。replay仍存原命令u和真实transition；环境物理映射F保持原样。

```text
共同随机行为：u ~ πθ；真实成本 c 来自原环境
A1：y = c + γc(1-done) Qc_target(s', u'~πθ)
A2：y = c + γc(1-done) Qc_target(s', μθ(s'))
共同Critic回归：Qc(s,u_behavior) -> y
A1安全项/dual动作：π采样
A2安全项/dual动作：μ
dual状态分布：按原完整episode初始状态合同，预算单位与目标一致
reward/entropy：原SAC路径；首轮γc保持原值，不研究γ改变
```

这是离策略、部分观测、多区域混合优化变体，不是精确CMDP安全保证。确定性安全路径不直接给log-std输出头梯度；探索分布和随机执行风险仍要作为辅助指标记录。

| 单元 | Cost目标/动作 | data_control_horizon | 用途 |
|---|---|---|---|
| A0 | 同期SINGLE_ANCHOR，原sidecar合同，Actor安全关闭 | 原配置 | 工程base |
| A3 | 原独立S；NSTEP_TD，n=3，π | 3 | 原机制桥接 |
| A1 | 独立S；1STEP_TD，n=1，π | **仍为3** | 检验一步目标；不同时放宽数据可用性 |
| A2 | 独立S；1STEP_TD，n=1，μ | **仍为3** | 对A1检验部署Cost语义 |

A1/A2不用三步经验回报替代一步c；保留三步门控仅用于控制更新可用性。需要检查现有配置校验是否允许该组合，并使合同显式化。固定采样规则、更新计划；记录实际偏离，不能用未披露的补更新“凑齐次数”。

阶段1：A3/A1×2开发种子，上限4×19,200=76,800训练步。若一步目标出现结构性错误、梯度失效或明显崩溃，暂停修正，不继续解释A2。

阶段2：通过后增加A2/A0×相同2种子，再76,800步；完整开发上限153,600。A1数据复用，不算新独立训练。算法比较以200 epoch固定终点为主，不能看到结果后切换最佳检查点；若需要中间曲线，仅作诊断。

开发若显示A2仅胜A1、不胜A0，判为“机制有变化，尚未解决base”；只起点成本下降而全天不改善，判为“目标代理改善，任务收益未成立”；主安全改善但网损/ΔQ超预算，报告取舍并停止默认扩算。

扩展复查：方案冻结后才讨论A0/A1/A2×3新训练种子，共172,800步。3种子仍不足以证明普遍稳定性。报告绝对/相对差、逐种子方向、最差表现和所有失败，不把回合数当训练种子数。

若原安全梯度确实无效，预算调整作为替代分支：同期A0/原S/仅改d的S×2种子，上限115,200步。新预算从开发锚点同策略同风险功能制定，不能从已读holdout倒推；不与A全矩阵默认相加。

## 5. H：有条件的时域消融

仅当A/D0仍支持“折扣与全天冲突”为主要剩余问题时考虑。复用已有phase与remaining_fraction，两臂不增加时间输入。引入独立cost_gamma并使replay回报、bootstrap、dual、校准、配置和checkpoint元数据一致，reward γ不变。

候选目标：H0 `Σγ^t c_t/Zγ`，H1 `Σc_t/96`。预算各按开发锚点相应功能乘同κ制定，说明是相同相对收紧、不同约束功能，不是同一个可行集合。

在正式对照前核验Cost目标/预算/λ/梯度/裁剪/Adam尺度。`λ_new=Zλ_old`只是代数关系，不是优化器等价。需要报告两臂初始及过程中的安全梯度量级；不得靠新方法结果选一个有利缩放。96步done必须阻断bootstrap，即使物理profile已环回0；失败不能靠提前done逃避成本。

H0/H1×2种子额外76,800训练步，只在上述条件通过后安排。全天平均深度目标也不等于原CVaR90；后者是每回合96个 `z_t=Σe+10Σe²` 的最大10项均值。若只改善平均不改善尾部，先报告取舍，不同时叠加分布式critic和新reward。

## 6. B：先确认控制余量和信息代价

分开两种问题，保留各自身份：

| 版本 | 决策信息 | 能回答什么 |
|---|---|---|
| B-oracle诊断 | 分支中已知下一profile真实值和模型 | 已测状态、候选和预算内是否存在更好动作；不是全局最优上界 |
| B-causal控制器 | 原决策时刻可用信息；预测器只读当前/历史数据 | 在声明的信息与计算成本下能否闭环改进 |

禁止让B-causal读取真实下一个profile，或先推进环境再给策略补观测。若引入全网状态估计/预测，声明额外传感通信条件，并以匹配信息的简单控制器作对照。模型准确性与预测误差不同，都要记录。

工程准入：完整状态快照/恢复；同命令no-op结果与原路径一致；候选测试顺序不影响最终状态；一次实际执行只推进一步。覆盖profile、step、previous-Q、网络、统计、RNG和相关后端缓存；若使用纯副本接口，需证明与原transition一致。

实际Q候选满足能力/ramp；feasible_interval情况下按 `u=2(q-L)/(U-L)-1` 回到原接口，退化区间单独处理。预测版本按预测映射选命令后仍经真实F执行，必须报告预期Q与执行Q误差。不得直接写Q来绕过原接口。

先做有限候选B0：2已有开发种子×5场景×96=960状态，每状态最多3候选，2,880候选潮流。按任务允许信息生成简单droop/局部扰动候选，不预设QP必需。参考潮流、重建、导数、闭环推进全部另计；19坐标单边/中心差分另18,240/36,480次，不把它称免费Jacobian。

同状态接受条件要明确：物理合法、潮流成功，越限计数及原z不增加且至少一项有明确下降，网损和实际动作增量在预设增量预算内；数值容差及零分母绝对阈值先冻结。这只是保守筛选规则，可能拒绝有跨时段收益的动作。Oracle用真实AC结果筛选；B-causal只能用当时合法模型/预测结果，真实下一状态结果只能事后评分，不能泄漏进接受决策。

随后以各自状态轨迹独立运行原A0、简单B0，只有必要时加QP；按全天指标和独立base轨迹检查+1/2/5%效率限制。瞬时约束不保证全天CVaR或效率预算。记录强制能力投影、原actual-ΔQ、候选拒绝、潮流失败、额外计算、P50/P95/P99延迟及fallback次数。

停止条件：有限候选无收益则暂停该候选实现，不能证明物理无解；oracle有收益而causal无收益则优先分析信息/预测；单状态有收益而闭环无收益则不进入蒸馏/residual训练；QP对简单候选没有净收益则保留简单方案。部署时限在试验前明确，当前没有时限依据，不宣称实时可用。

## 7. C：只在同策略低估证据成立后进入

要求低估发生在决策相关状态/动作，且与危险选择或dual行为相关；历史混合偏差不能满足这一要求。建议3套完整Cost估计链，用同容量β=0与冻结β>0对照；共享组件的相关性须披露，std不视为统计置信界。

Actor与dual统一使用mean+βstd；target是否保守另作因素。估计额外FP32参数/梯度/Adam/target状态26.68MiB，不含激活等，不等于总显存预测。两臂×2种子最多76,800训练步。若只改善Qc数值却不改善真实危险动作排序，或安全收益仅靠超预算动作/网损，停止。

## 8. 下一阶段的最小交付

先交付G0/G1结果、配置差异与动态诊断小CSV，以及A3/A1必要桥接的可执行合同；通过后按分阶段矩阵推进。每次记录源码提交、配置、模型、场景、epsilon和后端身份，训练步数与评价潮流分别记账。

默认优先路径为 **G0/G1 → 必要D0 → A3/A1 → A2/A0 → 扩展复查**。B是独立备选，H/C有进入条件。所有预算为候选上限，不自动相加。本阶段到此仍是研究和讨论交付，原训练实现及实验状态保持原样。
'''

issues = [
('R01','高','B读取下一profile的真实值会增加未来信息','F02/F03/F04','拆分oracle诊断和causal控制器，保留原时序','方案已修订；动态接口未实现'),
('R02','高','误把cost_time_context关闭理解为没有时间信息','F02/F11 + run effective_options','H复用原phase/remaining尾部，不宣称补齐缺失信息','直接证据支持，已纠正'),
('R03','高','D0把旧Qπ输入μ当作新Qμ','F05','分清首动作与后续策略；旧critic按名义策略校准','已修订；条件校准未执行'),
('R04','高','n=3改n=1可能同时改变有效Cost更新量','F05/F06/F10 + optimizer_counts','目标类型同步修改；统一data_control_horizon并记mask/次数','机制直接支持；290差值的逐次原因未确认'),
('R05','中','一步和全天方案并非现配方可直接改参','F06/F09/F10','补配置、验证、manifest字段；非法组合失败','工程路径可行但未实现'),
('R06','高','Cost和reward共用gamma；归一化不保持优化动态','F05/F08','独立cost_gamma；核验预算/λ/MSE/Adam/裁剪尺度','H延期，动态合同待测'),
('R07','中','把SAC随机训练/确定性评价本身称为缺陷过强','官方SAC与benchmark文档','A定位待验证任务变体，现象不等于根因','已纠正'),
('R08','高','候选试算可能污染profile、previous-Q、RNG和指标','F03/F04','先完整snapshot/restore、no-op、顺序无关检查','工程门槛新增，未验证'),
('R09','高','候选Q直接执行可能绕过原动作映射','F04','逆映射返回u；退化区间/预测误差单独验证','已写入合同'),
('R10','高','1,920轨迹步被误用作条件MC校准成本','数值求和及96步协议','区分沿途实现回报与独立suffix；93,120全探针或4,800稀疏探针','已复算并修订'),
('R11','中','B的2,880候选不含Jacobian和闭环成本','epsilon manifest action_dimensions=[8,3,3,5]','有限差分另18,240/36,480，先有限候选','已复算；耗时未知'),
('R12','高','最终MC低于预算不能证明λ/安全梯度无效','F08 + scalar example','优先实际曲线；标量示例只反驳必然推论','原训练活跃性仍无法判定'),
('R13','中','三个共享头的std不等于完整联合Cost不确定性','参数表及ensemble设计逻辑','完整链/披露共享相关性；同容量β0对照','设计已收紧；效果无直接证据'),
('R14','高','单步slack/代价通过不保证原CVaR和全天预算','原z/CVaR定义及动作状态耦合','明确局部风险向量，最终独立闭环对照','方案已修订，动态效果未知'),
('R15','中','均值2%达标和3新种子不足以支持稳定有效','historical_budget_feasibility/sign_test_resolution','列逐种子联合通过；改称扩展复查','已复算并修订'),
('R16','高','GitHub备份存在被等同于当前云端已就绪','Release460104809 restore_index runtime_restore_tested=false','G0确认运行恢复；不从历史耗时承诺新矩阵小时数','可运行性未验证'),
('R17','中','A2对A0差异不只动作策略；两者Cost结构不同','前版baseline身份 + F11','机制主比较A2对A1；A2对A0仅工程增益','解释边界已修订'),
]


def main():
    write_doc('方案可行性复审报告', report)
    write_doc('修订后的最小验证方案', protocol)
    issue_rows = [dict(zip(['issue_id','priority','issue','evidence','revision','status'], x)) for x in issues]
    pd.DataFrame(issue_rows).to_csv(ROOT/'tables/审查问题与修正.csv',index=False,encoding='utf-8-sig')
    ledger = '''# 审查问题与修正记录

本轮使用auto-review-loop的有界审查方式，进行了两轮自我对抗审查，未使用独立智能体或外部专家。第一轮逐项攻击实现、信息时序、可校准性和资源假设；第二轮检查修订是否仍混淆因果、统计单位、可执行状态及未运行证据。下表“已修订”仅指文档，不代表训练实现或动态验证已通过。

''' + pd.DataFrame(issue_rows).rename(columns={'issue_id':'编号','priority':'重要度','issue':'问题','evidence':'证据','revision':'修订','status':'状态'}).to_markdown(index=False) + '''

## 第二轮保留下来的开放问题

- R01/R08/R09：可部署信息合同、完整状态恢复和映射误差需实际接口验证；纸面修订没有消除工程风险。
- R04：计数差290不是已证实的逐次horizon归因，更不是实际n=1与n=3实验差；只作为必须记录更新机会的理由。
- R06：单独cost_gamma及优化尺度还没有实现；H保持延期。
- R12：原λ与安全梯度历史未取得，不用标量例子替代真实日志。
- R14/R15：单状态和均值收益不能外推逐种子全天收益；n=3扩展复查仍是小样本。
- R16：恢复索引未测试不等于不可恢复；当前云端是否可运行保持未知。

停止本轮审查的条件是：有证据的问题已落实到新版合同，未验证事项有明确门槛，未重复展开新的算法假设。没有将这些开放问题标为已解决，也没有以“审查通过”授权下一阶段训练。
'''
    write_doc('审查问题与修正', ledger)
    source_rows=[]
    for sid,r in sources.items():
        source_rows.append({'编号':sid,'文件':Path(r['local_path']).name,'校验':r['github_match'],'GitHub固定提交':[r['github_url']][0]})
    source_md='\n'.join('| '+r['编号']+' | '+r['文件']+' | '+r['校验']+' | [源码]('+r['GitHub固定提交']+') |' for r in source_rows)
    evidence = '''# 可行性复审证据索引

固定GitHub提交：`627e3e4b8ac8003728f026e117a03b68ee014df1`。源码blob与本地字节（或明确LF规范化）匹配后才复用；提取的行号、SHA256及R4副本校验见 [source_audit.json](evidence/source_audit.json)。

| 编号 | 文件 | 匹配方式 | 远端来源 |
|---|---|---|---|
''' + source_md + '''

## 数据及计算

| 附件 | 用途与边界 |
|---|---|
| [cloud_inventory.json](evidence/cloud_inventory.json) | 冻结树搜索范围、指定draft Release、小元数据哈希、19动作维度、restore索引；不是全仓历史日志缺失证明 |
| [resource_accounting.json](evidence/resource_accounting.json) | 既存E015文本归档中的一个R4运行参数/更新计数；26.68MiB是状态估计，不是峰值显存 |
| [numerical_audit.json](evidence/numerical_audit.json) | 条件suffix成本、计数差、标量dual示例；没有模型执行 |
| [historical_budget_feasibility.csv](tables/historical_budget_feasibility.csv) | 复用父报告已重算的逐种子预算敏感性，筛选holdout nominal deterministic；无新增种子 |
| [sign_test_resolution.csv](tables/sign_test_resolution.csv) | 全方向同向时双侧符号检验分辨率；不是功效计算 |
| [scalar_dual_illustration.csv](tables/scalar_dual_illustration.csv) | 假设Qc恒为0的softplus/Adam数学示例；不是原λ曲线或训练 |
| [审查问题与修正.csv](tables/审查问题与修正.csv) | 17项审查问题，证据、修订及开放状态 |

## 外部原始来源

- [SAC官方算法说明](https://spinningup.openai.com/en/latest/algorithms/sac.html)：随机策略优化的定义；本报告没有将单reward-Q原项目称为标准SAC全部结构。
- [Spinning Up官方基准协议](https://spinningup.openai.com/en/latest/spinningup/bench.html)：SAC以均值策略无动作噪声评价的实例，用于反驳“随机训练/确定性评价本身必然错误”。
- [SciPy binomtest文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html)：二项检验接口；表中数值由独立二项公式计算并用本地SciPy交叉检查。

文献和第三方实现的更广泛筛查保留在 [上一阶段文献与项目核查](../optimization-design-20261202/文献与项目核查.md)，本轮重点检查其能否落入原工程，不重复把项目存在当效果证据。

## 复算方式与访问边界

`python scripts/audit_feasibility.py` 会读取已有本地文本和GitHub树/指定小元数据。原始Release元数据包只在内存解包读取JSON，未加载包内NPY。它不clone、不取模型权重、不导入torch、不构建环境、不运行潮流。

`python scripts/build_reports.py` 仅重建本目录Markdown/HTML和审查表。`python scripts/validate_delivery.py` 仅检查文本、哈希、数值及链接，不访问云端或运行实验。

最终原报告56份交付清单、上一方向包27份清单和本轮12份源码的保留检查见 [delivery_validation.json](evidence/delivery_validation.json)。完整本轮文件哈希见 [delivery_files.csv](evidence/delivery_files.csv)。清单不递归包含自身及运行时校验收据，避免循环哈希。
'''
    write_doc('证据索引', evidence)
    write_doc('README', '''# 联邦电网方案可行性复审

建议先读 [方案可行性复审报告](方案可行性复审报告.md)，再看 [修订后的最小验证方案](修订后的最小验证方案.md)。

结论：优先A，但先补齐配置、更新可用性和梯度合同；B须拆分oracle诊断与可部署控制器；H复用已有时间信息并隔离Cost γ；C等待同策略低估证据。现阶段没有算法已经稳定超过base的证明。

- [17项审查问题及修正](审查问题与修正.md)
- [源码、数据和复算索引](证据索引.md)
- [原项目评估报告](../原项目评估报告.md)
- [上一版方向研究](../optimization-design-20261202/优化方向研究报告.md)

本轮仅研究、静态审计和数值复算。未修改原训练实现，未获取权重或大归档，未启动训练、推理或潮流。所有新产物保存在本目录；旧交付按哈希核验保留。
''')
    print(json.dumps({'documents':5,'issue_rows':len(issues),'source_records':len(sources)},ensure_ascii=False))


if __name__=='__main__':main()
