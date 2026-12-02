# Case69 Round2 实际结果报告


## 执行与结论边界

原执行完成门已 PASS；41 个新训练模型均完成 200 轮，结构 8、温度对照 8、GFS 16、新种子确认 9。另复用 12 个经过配方与 SHA 核查的旧策略，6 个 INVALID_RECIPE 不进入比较。默认 200→400 续训未执行。执行完成与备份完成分别核查。

开发集冻结选择为 Context+Bus、初始 α=.05；在这个骨干和统一 Cost sidecar 下，GFS 八格按预先规则选择 000。因此 BEST_GFS 与 ANCHOR000 相同，确认只需三个不同配置、每个三个新训练种子。确认、压力和噪声结果不再参与改选。

以下比较均为有限训练种子下的描述性结果。仍使用同五个验证场景，未读取最终测试集。场景与噪声重复先在训练种子内平均，不能作为新增独立训练重复。工程阈值是本轮预先偏好，不是电网标准或统计显著性界值。


已报告训练步数（含已登记工程与失败尝试）831,648，计费训练步数 864,960 / 1,050,000；实际/计费评估回合 3,993/4,243，上限 6,000。额外尝试 13/14，历史费用未清零。所有正式评估共 2,575 回合逐条核验身份与原轨迹 SHA；完整 96 步且物理有效 2,575 回合，未满长度 0、潮流失败 0、非法动作计数 0.0。原始轨迹字节检查不等同于异地优化器/环境恢复验收。


## 三个新种子的确认结果

各项越小越好。越限频率显示为百分比；其余为原量纲。单元格为均值 ± 样本标准差，n=3。

| 策略模式 | 角色 | 越限频率 | CVaR90 电压成本 | 有功网损均值/MW | 执行无功动作变化/L1 |
|---|---|---|---|---|---|
| deterministic | S0_TUNED | 0.788399 ± 0.348677 | 0.0102766 ± 0.00614742 | 0.177385 ± 0.00670061 | 52.8993 ± 3.06391 |
| deterministic | ANCHOR000 | 0.640319 ± 0.0720464 | 0.00897318 ± 0.00199301 | 0.178726 ± 0.00307928 | 55.4102 ± 6.74453 |
| deterministic | FULL111 | 0.766953 ± 0.0705544 | 0.0083769 ± 0.00105247 | 0.177487 ± 0.00194995 | 49.3023 ± 0.511443 |
| stochastic | S0_TUNED | 1.39706 ± 0.284126 | 0.0190716 ± 0.00526916 | 0.187741 ± 0.00454933 | 215.906 ± 0.691243 |
| stochastic | ANCHOR000 | 1.32693 ± 0.278109 | 0.0178109 ± 0.00251353 | 0.188589 ± 0.00183913 | 216.472 ± 1.15512 |
| stochastic | FULL111 | 1.68471 ± 0.106216 | 0.023375 ± 0.00200621 | 0.186779 ± 0.000916541 | 217.95 ± 1.6224 |


三个新训练种子的均值：确定模式从 000 到 111，越限频率 0.640319%→0.766953%，CVaR90 0.00897318→0.0083769，网损 0.178726→0.177487 MW，动作变化 55.4102→49.3023；随机模式从 000 到 111，越限频率 1.32693%→1.68471%，CVaR90 0.0178109→0.023375，网损 0.188589→0.186779 MW，动作变化 216.472→217.95。各指标和模式需共同判断，以上为 n=3 描述性确认，不把任何单项降低解释为整体优势或统计显著性。

S0_TUNED 为 C0B0/α=.05/Cost0，ANCHOR000 为 C1B1/α=.05/Cost1，二者同时涉及结构与 Cost sidecar，不能解释为单独结构因素的确认。FULL111 与 ANCHOR000 匹配骨干和 sidecar，比较的是 G/F/S 整体开关组合；单个 G、F、S 的效应仍主要来自两个开发种子的八格设计。

### 配对变化与种子方向

比较名称 A_minus_B 表示 A−B；负值表示 A 的该指标较低。越限频率差使用百分点；相对均值变化是百分比，分母为零时记 NA。降低/升高种子数之外还可能存在相等值，不能自动补为任一方向。

| 比较 | 模式 | 指标 | 配对均值变化 | 降低种子 | 升高种子 | 相对均值变化/% |
|---|---|---|---|---|---|---|
| ANCHOR000_minus_S0_TUNED | deterministic | 有功网损均值/MW | 0.00134049 | 1 | 2 | 0.755695 |
| ANCHOR000_minus_S0_TUNED | deterministic | 越限频率 | -0.14808 | 2 | 1 | -18.7824 |
| ANCHOR000_minus_S0_TUNED | deterministic | CVaR90 电压成本 | -0.00130345 | 2 | 1 | -12.6836 |
| ANCHOR000_minus_S0_TUNED | deterministic | 执行无功动作变化/L1 | 2.5109 | 0 | 3 | 4.74658 |
| ANCHOR000_minus_S0_TUNED | stochastic | 有功网损均值/MW | 0.000847686 | 2 | 1 | 0.451518 |
| ANCHOR000_minus_S0_TUNED | stochastic | 越限频率 | -0.0701253 | 3 | 0 | -5.01949 |
| ANCHOR000_minus_S0_TUNED | stochastic | CVaR90 电压成本 | -0.0012607 | 1 | 2 | -6.61037 |
| ANCHOR000_minus_S0_TUNED | stochastic | 执行无功动作变化/L1 | 0.565854 | 1 | 2 | 0.262084 |
| FULL111_minus_ANCHOR000 | deterministic | 有功网损均值/MW | -0.00123815 | 2 | 1 | -0.692766 |
| FULL111_minus_ANCHOR000 | deterministic | 越限频率 | 0.126634 | 1 | 2 | 19.7767 |
| FULL111_minus_ANCHOR000 | deterministic | CVaR90 电压成本 | -0.000596283 | 2 | 1 | -6.64516 |
| FULL111_minus_ANCHOR000 | deterministic | 执行无功动作变化/L1 | -6.10789 | 3 | 0 | -11.0231 |
| FULL111_minus_ANCHOR000 | stochastic | 有功网损均值/MW | -0.0018099 | 3 | 0 | -0.959709 |
| FULL111_minus_ANCHOR000 | stochastic | 越限频率 | 0.357775 | 0 | 3 | 26.9625 |
| FULL111_minus_ANCHOR000 | stochastic | CVaR90 电压成本 | 0.00556404 | 0 | 3 | 31.2395 |
| FULL111_minus_ANCHOR000 | stochastic | 执行无功动作变化/L1 | 1.47803 | 0 | 3 | 0.682783 |


![新种子确认](confirmation/confirmation_seed_panel.png)

## 结构与温度开发比较

以下 n=2，均相对 C0B0、α=.05、Cost0 的同模式均值。比值 <1 表示指标较低；保留不满足偏好的候选，不把它们删除。

| 配置 | 模式 | 越限比 | CVaR比 | 网损比 | 动作变化比 | 满足偏好 |
|---|---|---|---|---|---|---|
| C0B0_A002_G0F0S0_COST0 | deterministic | 0.838028 | 0.857791 | 1.02116 | 1.47181 | False |
| C0B0_A002_G0F0S0_COST0 | stochastic | 0.792072 | 0.70613 | 0.991389 | 0.92397 | False |
| C0B0_A005_G0F0S0_COST0 | deterministic | 1 | 1 | 1 | 1 | True |
| C0B0_A005_G0F0S0_COST0 | stochastic | 1 | 1 | 1 | 1 | True |
| C0B1_A002_G0F0S0_COST0 | deterministic | 0.938967 | 1.08319 | 1.00398 | 1.50364 | False |
| C0B1_A002_G0F0S0_COST0 | stochastic | 0.835826 | 0.781914 | 0.9784 | 0.923518 | False |
| C0B1_A005_G0F0S0_COST0 | deterministic | 0.793427 | 0.627188 | 1.01718 | 1.1191 | True |
| C0B1_A005_G0F0S0_COST0 | stochastic | 0.931937 | 0.863924 | 1.00273 | 1.0016 | True |
| C1B0_A002_G0F0S0_COST0 | deterministic | 1.1831 | 1.15146 | 1.01012 | 1.37717 | False |
| C1B0_A002_G0F0S0_COST0 | stochastic | 0.897158 | 0.801977 | 0.982624 | 0.916274 | False |
| C1B0_A005_G0F0S0_COST0 | deterministic | 0.976526 | 0.913661 | 1.00958 | 1.06141 | True |
| C1B0_A005_G0F0S0_COST0 | stochastic | 1.05011 | 1.08708 | 0.993281 | 1.00028 | True |
| C1B1_A002_G0F0S0_COST0 | deterministic | 0.866197 | 0.754716 | 1.02104 | 1.6391 | False |
| C1B1_A002_G0F0S0_COST0 | stochastic | 0.725131 | 0.644856 | 0.989507 | 0.945829 | False |
| C1B1_A005_G0F0S0_COST0 | deterministic | 0.633803 | 0.464284 | 1.03698 | 1.0888 | True |
| C1B1_A005_G0F0S0_COST0 | stochastic | 0.883321 | 0.843315 | 1.01484 | 0.998078 | True |


α=.05 的四结构另有五个训练种子配对面板，其中三个为旧结构重复种子；不能把它们称为本轮三个新确认种子。温度 .02/.05 的直接比较只有两个开发训练种子。

![结构五种子](structure_seed_panel/structure_paired_seeds.png)

## G/F/S 八格结果

以下在 C1B1、α=.05、统一 Cost sidecar 下，n=2，均相对匹配 000 对照。

| GFS格 | 模式 | 越限比 | CVaR比 | 网损比 | 动作变化比 | 满足偏好 |
|---|---|---|---|---|---|---|
| G0F0S0_COST1 | deterministic | 1 | 1 | 1 | 1 | True |
| G0F0S0_COST1 | stochastic | 1 | 1 | 1 | 1 | True |
| G0F0S1_COST1 | deterministic | 1.13704 | 1.49756 | 0.985511 | 1.02071 | False |
| G0F0S1_COST1 | stochastic | 0.916173 | 0.934878 | 0.997161 | 1.00212 | False |
| G0F1S0_COST1 | deterministic | 1.58148 | 2.08432 | 0.955265 | 0.906915 | False |
| G0F1S0_COST1 | stochastic | 1.23201 | 1.28441 | 0.981095 | 1.0121 | False |
| G0F1S1_COST1 | deterministic | 1.33704 | 1.50515 | 0.970429 | 0.913386 | False |
| G0F1S1_COST1 | stochastic | 1.19433 | 1.24606 | 0.988962 | 1.0152 | False |
| G1F0S0_COST1 | deterministic | 1.44074 | 2.00227 | 0.963744 | 1.03522 | False |
| G1F0S0_COST1 | stochastic | 1.09314 | 1.11826 | 0.980104 | 0.996072 | False |
| G1F0S1_COST1 | deterministic | 1.32593 | 1.62293 | 0.970234 | 0.972602 | False |
| G1F0S1_COST1 | stochastic | 1.02964 | 1.03641 | 0.985038 | 0.995508 | False |
| G1F1S0_COST1 | deterministic | 1.73704 | 2.42991 | 0.954309 | 0.906518 | False |
| G1F1S0_COST1 | stochastic | 1.31499 | 1.47227 | 0.976339 | 1.00877 | False |
| G1F1S1_COST1 | deterministic | 1.47037 | 1.85612 | 0.964825 | 0.910341 | False |
| G1F1S1_COST1 | stochastic | 1.14776 | 1.25744 | 0.980931 | 1.00184 | False |


000 被冻结规则选中；其他组合存在风险、网损、动作变化之间的取舍。开发集的个别随机模式改善不能推广为双模式优势，也不能替代新种子确认。G 是区域 reward/cost mixer 的 GAT，而不是 Bus encoder；S 是 Actor cost/dual 机制，所有格仍共用原可行区间动作映射。

![GFS八格](gfs/gfs_metric_ratios.png)

## 同次联邦聚合前后

12 次实际聚合事件、24 份 pre/post 策略，在 80/140/200 轮配对测量；每格只有两个独立训练种子。两快照之间没有优化步骤，因此可描述该次聚合的即时改变；不能排除长期优化、种子、其他交互对最终结果的影响。

| 格 | 轮次 | 模式 | 指标 | post−pre均值 | 降低种子 | 升高种子 |
|---|---|---|---|---|---|---|
| G0F1S0_COST1 | 80 | deterministic | 有功网损均值/MW | -0.0016374 | 2 | 0 |
| G0F1S0_COST1 | 80 | deterministic | 越限频率 | 0.0857843 | 0 | 2 |
| G0F1S0_COST1 | 80 | deterministic | CVaR90 电压成本 | 0.000631439 | 0 | 2 |
| G0F1S0_COST1 | 80 | deterministic | 执行无功动作变化/L1 | -2.72803 | 2 | 0 |
| G0F1S0_COST1 | 80 | stochastic | 有功网损均值/MW | -0.00135603 | 2 | 0 |
| G0F1S0_COST1 | 80 | stochastic | 越限频率 | 0.248162 | 0 | 2 |
| G0F1S0_COST1 | 80 | stochastic | CVaR90 电压成本 | 0.00386536 | 0 | 2 |
| G0F1S0_COST1 | 80 | stochastic | 执行无功动作变化/L1 | 2.48219 | 0 | 2 |
| G0F1S0_COST1 | 140 | deterministic | 有功网损均值/MW | -0.000747872 | 2 | 0 |
| G0F1S0_COST1 | 140 | deterministic | 越限频率 | 0.0413603 | 0 | 2 |
| G0F1S0_COST1 | 140 | deterministic | CVaR90 电压成本 | 0.0010691 | 0 | 2 |
| G0F1S0_COST1 | 140 | deterministic | 执行无功动作变化/L1 | -4.17773 | 2 | 0 |
| G0F1S0_COST1 | 140 | stochastic | 有功网损均值/MW | 0.000247216 | 0 | 2 |
| G0F1S0_COST1 | 140 | stochastic | 越限频率 | 0.194036 | 0 | 2 |
| G0F1S0_COST1 | 140 | stochastic | CVaR90 电压成本 | 0.00472545 | 0 | 2 |
| G0F1S0_COST1 | 140 | stochastic | 执行无功动作变化/L1 | 2.45007 | 0 | 2 |
| G0F1S0_COST1 | 200 | deterministic | 有功网损均值/MW | -0.00079363 | 2 | 0 |
| G0F1S0_COST1 | 200 | deterministic | 越限频率 | 0.0367647 | 0 | 1 |
| G0F1S0_COST1 | 200 | deterministic | CVaR90 电压成本 | 0.000849487 | 0 | 2 |
| G0F1S0_COST1 | 200 | deterministic | 执行无功动作变化/L1 | -2.09102 | 2 | 0 |
| G0F1S0_COST1 | 200 | stochastic | 有功网损均值/MW | 0.000236299 | 0 | 2 |
| G0F1S0_COST1 | 200 | stochastic | 越限频率 | 0.117443 | 0 | 1 |
| G0F1S0_COST1 | 200 | stochastic | CVaR90 电压成本 | 0.00249276 | 1 | 1 |
| G0F1S0_COST1 | 200 | stochastic | 执行无功动作变化/L1 | 1.40581 | 0 | 2 |
| G1F1S1_COST1 | 80 | deterministic | 有功网损均值/MW | -0.00209909 | 2 | 0 |
| G1F1S1_COST1 | 80 | deterministic | 越限频率 | 0.0520833 | 0 | 2 |
| G1F1S1_COST1 | 80 | deterministic | CVaR90 电压成本 | 0.00149727 | 0 | 2 |
| G1F1S1_COST1 | 80 | deterministic | 执行无功动作变化/L1 | -3.68111 | 2 | 0 |
| G1F1S1_COST1 | 80 | stochastic | 有功网损均值/MW | -0.000752466 | 2 | 0 |
| G1F1S1_COST1 | 80 | stochastic | 越限频率 | 0.249183 | 0 | 2 |
| G1F1S1_COST1 | 80 | stochastic | CVaR90 电压成本 | 0.00759951 | 0 | 2 |
| G1F1S1_COST1 | 80 | stochastic | 执行无功动作变化/L1 | 2.61286 | 0 | 2 |
| G1F1S1_COST1 | 140 | deterministic | 有功网损均值/MW | -0.00185409 | 2 | 0 |
| G1F1S1_COST1 | 140 | deterministic | 越限频率 | 0.0582108 | 0 | 2 |
| G1F1S1_COST1 | 140 | deterministic | CVaR90 电压成本 | 0.00107009 | 0 | 2 |
| G1F1S1_COST1 | 140 | deterministic | 执行无功动作变化/L1 | -4.43327 | 2 | 0 |
| G1F1S1_COST1 | 140 | stochastic | 有功网损均值/MW | -0.000293742 | 2 | 0 |
| G1F1S1_COST1 | 140 | stochastic | 越限频率 | 0.249694 | 0 | 2 |
| G1F1S1_COST1 | 140 | stochastic | CVaR90 电压成本 | 0.00532009 | 0 | 2 |
| G1F1S1_COST1 | 140 | stochastic | 执行无功动作变化/L1 | 3.09054 | 0 | 2 |
| G1F1S1_COST1 | 200 | deterministic | 有功网损均值/MW | -0.000495066 | 2 | 0 |
| G1F1S1_COST1 | 200 | deterministic | 越限频率 | 0.0520833 | 0 | 2 |
| G1F1S1_COST1 | 200 | deterministic | CVaR90 电压成本 | 0.000775915 | 0 | 2 |
| G1F1S1_COST1 | 200 | deterministic | 执行无功动作变化/L1 | -3.65424 | 2 | 0 |
| G1F1S1_COST1 | 200 | stochastic | 有功网损均值/MW | 0.000128434 | 0 | 2 |
| G1F1S1_COST1 | 200 | stochastic | 越限频率 | 0.217525 | 0 | 2 |
| G1F1S1_COST1 | 200 | stochastic | CVaR90 电压成本 | 0.00418535 | 0 | 2 |
| G1F1S1_COST1 | 200 | stochastic | 执行无功动作变化/L1 | 2.20155 | 0 | 2 |


![同次聚合配对](federation/federation_paired_changes.png)

## 压力与噪声敏感性

四组固定拓扑的负荷/PV缩放：负荷+10%、PV+10%、负荷+10%且PV−10%、负荷−10%且PV+10%。PV 可用比例裁剪到额定 1.0；不是新拓扑或未知场景测试。下图每个点为训练种子内汇总，短横线为三个种子的均值。

![压力敏感性](sensitivity/stress_seed_panel.png)

![显式噪声](sensitivity/noise_seed_panel.png)

噪声 k=0 每场景一次，k=.5 和 k=1 每场景使用三个显式共同噪声重复。k=.5 只做选后诊断，不参与排序。完整按种子端点与汇总见 [sensitivity_summary.csv](sensitivity/sensitivity_summary.csv)，无效或缺失指标保留为 NA。

## 是否更换模块

工程上保留冻结选出的 000 作为本轮默认候选。是否在应用中改用完整 111，应同时检查上面的新种子风险、网损和动作变化，不能用单项回报或单个模式的改善宣称整体升级。本轮没有证明个别 G/F/S 开关在未知场景上的优势；未执行的外部测试、更多独立种子和长期聚合干预不能当作已验证。回报是最大化指标且可能为负，报告不使用负回报的百分比变化推导“提升”。

## 复现、证据与资产

原科学入口、冻结计划、seed/job 身份、运行环境、失败费用及实际清单均在包内保存。图表生成脚本在 `operations/`；各目录 provenance 绑定输入与输出 SHA。原始正式结果在 `evidence/current/`，模型和完整状态在私有 Release 分片，通过统一 asset-ID 还原索引定位。普通 Git 保存代码、结果与索引；不把大模型镜像到本机。

备份是否完成以单独的 `backup/status.json`、索引 SHA/大小及独立核查终态为准。异地检查的具体范围必须看审计回执；字节还原、加载结构检查与精确续训恢复是不同验收层级。
