# 图联邦 SAC / RF 三电网实验与开发包归档

本私有仓库保存 **IEEE case33 / case69 / case141 的 SAC、图联邦完整方法及 RF 奖励对照实验**：历史训练源码、冻结配置、36组最终结果与模型、完整运行归档，以及后续开发包。各批材料与实际状态见[批次总索引](BATCH_INDEX.md)和[机器可读目录](BATCH_CATALOG.json)。

## 最新批次：2026-11-06

[Case69连通分区修复、批量筛选与完整断点续训](batches/2026-11-06-case69-fixed-batch-resume/README.md)已单独归档；[下载原始交付ZIP](https://github.com/ln0831/sac-rf-three-case-experiment-archive/releases/tag/case69-fixed-batch-resume-20261106)（约38.24 MB）。包中包含短程训练和续训验收记录，**尚未交付新一轮完整200轮参数搜索及五种子确认结果**。其历史结果目录保持原样，不作为修复后新实验的结果。最新批次的校验状态见[本批备份报告](batches/2026-11-06-case69-fixed-batch-resume/BACKUP_VERIFICATION.json)。

## 历史36组主实验备份

**以下历史备份已完成：13个原始压缩包共7,752,067,823字节（约7.75 GB），分为4个Release保存。** 包括23个数据附件和8个校验附件，31个附件的远端大小及GitHub服务端SHA256全部与本地一致。代码整合包和最终结果对应ZIP另做了实际下载回验；未把全量7.75 GB重新下载并重建。先看[历史四批核验状态](BACKUP_STATUS.json)，再按[下载总索引](DOWNLOAD_INDEX.md)取文件；逐附件凭据见[历史远端校验报告](REMOTE_VERIFICATION.json)。这些数量和历史完成状态不包含上方的新开发批次。

## 你应该从哪里开始

|用途|入口|
|---|---|
|在线阅读源码、最终结果、训练曲线与记录|[代码数据说明](code_and_data/README_FIRST.md)|
|选对实际执行的源码版本|[代码入口](code_and_data/CODE_ENTRYPOINTS.md)、[36组源码绑定](code_and_data/CELL_SOURCE_BINDING_36.csv)|
|阅读最终结论与所有种子|[结果复盘](code_and_data/02_final_results/FINAL_SUMMARY_CN.md)、[逐种子结果](code_and_data/02_final_results/three_cases_results_by_seed.csv)|
|阅读训练与验证记录|[7200行训练表](code_and_data/03_analysis_data/data/training.csv)、[720行验证表](code_and_data/03_analysis_data/data/validation.csv)|
|查完成、失败、中断与重试|[58次尝试映射](code_and_data/02_final_results/ATTEMPT_MAPPING.csv)、[36组终态](code_and_data/02_final_results/CELL_STATUS_36.csv)|
|找最终模型及结果对应关系|[模型对应表](provenance/final-weights-results-20261014/MODEL_RESULT_MAPPING.csv)、[原始权重说明](provenance/final-weights-results-20261014/00_README_CN.md)|
|下载原始压缩包、权重、全部已有运行归档|[下载总索引](DOWNLOAD_INDEX.md)、[全部 Releases](https://github.com/ln0831/sac-rf-three-case-experiment-archive/releases)|

## 历史四批材料如何对应

|Release|原材料日期与含义|内容|
|---|---|---|
|[代码与数据整合包](https://github.com/ln0831/sac-rf-three-case-experiment-archive/releases/tag/code-data-20260926)|2026-09-26为整理日期|原始 `SAC_RF_LATEST_CODE_AND_DATA_20260926_v1.zip`；可浏览副本在 `code_and_data/`，保持1576个原文件字节不变|
|[最终模型与结果](https://github.com/ln0831/sac-rf-three-case-experiment-archive/releases/tag/final-weights-results-20261014)|2026-10-14为整理日期|36个final200 checkpoint分为5个权重ZIP；另有最终结果及模型对应ZIP|
|[历史完整运行归档](https://github.com/ln0831/sac-rf-three-case-experiment-archive/releases/tag/historical-full-20260910)|2026-09-10较早收尾快照|`case69_full`、`native33_141_full`、`full_method33_141_history`，另保留分析导出和case69证据适配器|
|[attempt6补充归档](https://github.com/ln0831/sac-rf-three-case-experiment-archive/releases/tag/attempt6-increment-20260910)|2026-09-10最终收尾增量|补齐case141/P0/824148的逻辑attempt6及其训练、评价与权重证据；必须与历史包一起保留|

最终科学结果来自 **2026-09-10 attempt6收尾版**，不是9月26日或10月14日又训练了一轮。各包保留自己的原始时间和名称；不同批次在独立目录解压，先比对来源与attempt映射，再定位所需文件，不直接相互覆盖。

## 历史主实验范围与源码选择

三电网 × S0/S1/P0/P1四组 × 种子689509/654624/824148，共 **36组final200**。每个模型训练200轮、每轮96步；最终每模型20个共同评价episode，共720个策略测试episode。工程参照另有240个episode，不计入36个学习模型。

S0/S1采用原生SAC，P0/P1采用图网络、动态个性化联邦及风险路径组成的完整方法；0/1分别为原奖励/RF奖励。实际启用路径以冻结配置和源码绑定为准，不因某模块文件存在就认定训练使用了它。

|实际历史运行范围|冻结代码目录|
|---|---|
|case33/141 P0/P1|`code_and_data/01_training_code/01_最新完整方法/project`|
|case69 S0/S1/P0/P1|`code_and_data/01_training_code/02_case69实验原版/project`|
|case33/141 S0/S1|`code_and_data/01_training_code/03_case33_141原生SAC实验版/project`|

三套源码不能相互冒充。case69原结果表的12行 `execution_source_sha256` 为空，原字段保持为空；补充绑定表给出交叉定位依据，没有补造历史原记录。

运行尝试总计58次：36完成、21失败、1中断。最终36组训练与最终评价均完成，失败和中断历史仍保留。结果入口以 `code_and_data/02_final_results/SCIENTIFIC_STATUS.json` 为准；旧源码README、历史归档中的35/36状态及独立150轮补充反映当时状态，不覆盖最终结论。

## 历史归档的下载、校验与恢复

本节命令只针对历史四批；新开发包的下载与核验见[对应批次README](batches/2026-11-06-case69-fixed-batch-resume/README.md#下载与核验)。

需要已登录该私有仓库账号的 GitHub CLI，或在浏览器中登录后从Release下载。仅克隆仓库不会下载Release中的大权重和原始运行归档。

```powershell
gh repo clone ln0831/sac-rf-three-case-experiment-archive
cd sac-rf-three-case-experiment-archive
python tools/verify_backup.py --browse

gh release download code-data-20260926 --dir downloads/code-data-20260926
gh release download final-weights-results-20261014 --dir downloads/final-weights-results-20261014
gh release download historical-full-20260910 --dir downloads/historical-full-20260910
gh release download attempt6-increment-20260910 --dir downloads/attempt6-increment-20260910

python tools/verify_backup.py --assets downloads
python tools/verify_backup.py --assets downloads --reassemble restored
```

校验工具需要Python 3.11或更新版本，只使用标准库，不执行训练代码或加载checkpoint。每个Release都有独立SHA256清单。超过512 MiB的原始归档按原始字节切为 `.part001` 等分片；工具按清单顺序拼接并检查原文件SHA256。`restored/<release>/` 生成完整 `.tar.gz` 后，再用归档工具解压到对应的独立目录。未分片的ZIP/TAR保留在下载目录，校验后直接从那里解压。

**`WEIGHTS_case69_part01.zip`、`part02.zip`、`part03.zip` 是原交付的三个独立ZIP，分别解压；不要拼接。** 自动生成的 `Source code (zip/tar.gz)` 仅为Git快照，不含Release大附件。

只下载某一批次时加 `--release <tag>`，例如：

```powershell
python tools/verify_backup.py --assets downloads --release final-weights-results-20261014
```

## 结果应如何理解

case33的S0三个种子均无越限；case69中RF降低越限，同时增加损耗和实际无功变化；case141的P1/S1存在代价权衡，完整方法没有在全部种子、全部指标上一致领先。详细数值、负面比较及末期验证回升均保留。三个训练种子不等于720个独立训练种子，200轮也不自动等于收敛。

## 备份与复现边界

`code_and_data/`和`provenance/`共1600份文件为已核对SHA256的原文件副本；原始ZIP和TAR在Releases保留原字节，切片归档可无损还原。三份分片大归档都已在本地实际重建并核对原文件SHA256。具体见[本地及下载回验](LOCAL_VERIFICATION.json)、[Git文件树核验](GIT_REMOTE_VERIFICATION.json)和[Release服务端核验](REMOTE_VERIFICATION.json)，明确区分这些核验范围，不把已有历史凭据当成本次远端核验。

本仓库保存所列**已有归档**，不保证历史上所有运行时对象或完整续训状态都曾导出。全量transition/replay、逐母线电压向量或完整外生PV/load数组是否存在，应按原归档清单检查；不从汇总表推造。69,120条已保存Cost/测时记录不是完整电压或外生数据。

原配置含历史云端绝对路径，恢复后需适配环境。不要直接运行旧 `operations`、批量launch/finish脚本；本次备份未验证在当前机器端到端重训，也未重新加载模型或复现推理性能。原仓库没有的许可或第三方再分发授权不会由这次私有备份新增。

更早的[图联邦源码仓库](https://github.com/ln0831/case69-safe-rl-graph-federated)、[RF开发归档](https://github.com/ln0831/reward-dev-33-69-141)和[case69后续历史实验仓库](https://github.com/ln0831/case69-safe-rl-experiments)分别保留其原范围，本仓库专门补存这里列明的三电网36组材料。
