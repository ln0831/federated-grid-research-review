# SAC/RF 三环境：代码与数据整合包（2026-09-26）

这是新整理的 **训练源码 + 最终结果 + 分析代码 + 最新论文核查资料**，不是新的训练版本。没有改算法、配置、checkpoint 或实验数值，没有启动训练、策略评价或潮流。本包用于本人备份和向 GPT 提供代码/数据审查上下文，不是匿名投稿附件。

## 先看什么

1. `CODE_ENTRYPOINTS.md`：三套实际训练版本、关键实现入口及冻结配置位置。
2. `CELL_SOURCE_BINDING_36.csv`：36 个 cell 对应代码版本、实际入口、选定 attempt 和最终 checkpoint 哈希。
3. `02_final_results/SCIENTIFIC_STATUS.json`、`FINAL_SUMMARY_CN.md`、`three_cases_results_by_seed.csv`：最终结果和全部种子。
4. `03_analysis_data/data/`：整理后的逐 episode/seed、Cost、测时、训练和验证表；`scripts/` 是离线统计和绘图脚本。
5. `04_review_context_20260926/`：最新论文源码/PDF、公式说明、源码审计及未解决项，供对照阅读。
6. `PACKAGE_CHECKS.json`、`MEMBER_SHA256.csv`、`SOURCE_FILES.csv`：本次实际核验与逐文件来源。

## 当前结果：不要沿用旧 35/36 快照

case33/case69/case141 × S0/S1/P0/P1 × 689509/654624/824148，共 **36 个 final200**，每条训练 200×96 步；每个最终端点 20 个共同评价 episode，共 **720 个策略评价 episode**。240 个工程参照 episode 单列。

case141/P0/824148 采用逻辑 attempt6。历史 35/36 和单独 150 轮补充不是本包主结果；历史失败不会因此改成成功。最终反馈记录列 58 个 attempt，其中 36 完成、21 失败、1 中断；这属于 2026-09-10 的已保存实验记录，不是本次新查询的运行状态。

代码项目的旧 README/Goal、操作脚本及历史 evidence 按原样保留，其中可能出现更早的“未实现”“未训练”“35/36”或路径说明。**它们是历史文件，当前结果以 `02_final_results/SCIENTIFIC_STATUS.json` 和选定 attempt 证据为准。** 原代码整理包单独的旧 `04_冻结来源与结果` 未重复放入本包，避免把旧结果作为入口。

## 代码版本没有混用

- `01_training_code/01_最新完整方法/`：case33/141 P0/P1 的实际版本。
- `01_training_code/02_case69实验原版/`：case69 四组的实际版本。
- `01_training_code/03_case33_141原生SAC实验版/`：case33/141 S0/S1 的实际版本。

不能把“最新完整方法”目录冒充全部 36 条历史训练的实际执行代码。代码/配置从原整理包逐字节复制，并依据其逐文件清单核验；源码版本标识与最终 cell 状态表对齐。此处不是重新计算原项目的聚合源码指纹，也不是重新审计算法每条执行路径。

case69 的 12 行原结果表没有填写 `execution_source_sha256`，原文件保持为空；新对应表使用已有 `CELL_STATUS_36`、`EFFECTIVE_CONFIG_MATRIX` 与代码来源清单交叉定位，明确标出该原字段缺失，不事后伪造原记录。36 个 final200 checkpoint 哈希另行逐项对齐。

## 可做与不可直接做

离线分析入口（只读保存数据并在本包内写派生表/图）：

```text
cd 03_analysis_data
python scripts/analyze_saved_tables.py
python scripts/redraw_figures.py
```

分析依赖见 `ANALYSIS_ENVIRONMENT.json`。这与历史训练环境不同。每套训练项目保留 `requirements-runtime-observed-py310.txt` 等已有环境记录；不代表当前机器已经安装或通过端到端运行验收。

**不要直接运行旧批处理、operations、finish/launch 脚本。** 原配置中的云端绝对路径保留不改；移植和重训需要单独安排。本次只打包并做保存表格的离线核验，没有安装依赖、连接云实例或执行训练代码。

## 边界与仍缺的材料

- 不含 100/150/200 大权重、全量训练 replay/transition、全部原始失败日志和第三方论文全文；不称为完整实验备份。
- `02_final_results/evidence` 保留已有摘要、映射和证据，但不替代大归档。完整归档位置见 `05_provenance/FULL_ARCHIVE_LOCATIONS.md`。
- 保存的 69,120 条逐步 Cost/测时记录不是逐母线电压向量或完整外生 PV/load 数组；不由汇总均值伪造这些数据。
- 最新审计中“缺完整训练源码”等描述反映当时可见资料范围。本包现在提供三套训练代码供继续核对，但**没有自动把审计未解决项改成通过**，也没有新增模块消融、外部学习基线或分布外结果。
- 仍保留 S1/P1 不利对比、33 零基线、预算差与末期回升，不按不同奖励总分选赢家。
- 包含历史运行路径、版本哈希及内部记录；凭据模式检查不是完整隐私/匿名性保证，上传前应按接收方要求审查。

“2026-09-26 最新”指本次整合日期：训练代码仍是实验实际冻结版本，最终结果来自 attempt6 收尾，分析数据来自 9 月22日交付，论文核查资料来自 9 月26日。不得理解为 9 月26日又运行了训练。
