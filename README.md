# Federated Grid Research Review · 联邦电网实验复盘与方案审查

用于外部研究者及 Claude 复核的公开证据包，整理截至 **2026-12-02** 的原实验结果、进度、复算、方向研究和可行性审查。核心问题：**为什么图/联邦/安全增强有时不如匹配 base，以及下一步怎样做有可证伪性的改进。**

本仓库提供可公开阅读的结果、必要源码与配置。原始实验归档也已于2026-12-02按用户要求公开：[sac-rf-three-case-experiment-archive](https://github.com/ln0831/sac-rf-three-case-experiment-archive)。请结合原库各工作分支、固定提交和已发布Release核查，不只读取默认分支README。本仓库是分析快照，不是原项目完整Git镜像；模型权重、replay、运行环境及大型二进制留在原归档。

## 给 Claude 的入口

先读 **[CLAUDE.md](CLAUDE.md)** 和 **[交接与独立审查任务](docs/CLAUDE_REVIEW_BRIEF_ZH.md)**。请质疑已有结论，先研究，不自动训练或改算法。

| 阅读顺序 | 内容 |
|---|---|
| 1 | [原项目评估报告](reviews/2026-12-02/原项目评估报告.md)：版本、base身份、真实收益与失败、Round3/Round4边界 |
| 2 | [方向研究报告](reviews/2026-12-02/optimization-design-20261202/优化方向研究报告.md)及[文献/项目核查](reviews/2026-12-02/optimization-design-20261202/文献与项目核查.md) |
| 3 | **[最新可行性复审](reviews/2026-12-02/feasibility-review-20261202/方案可行性复审报告.md)**、**[修订后的最小验证方案v2](reviews/2026-12-02/feasibility-review-20261202/修订后的最小验证方案.md)** |
| 4 | [17项问题与修正](reviews/2026-12-02/feasibility-review-20261202/审查问题与修正.md)、[完整证据附件](reviews/2026-12-02/可核查证据附件.md) |
| 5 | [各阶段导航](docs/ROUND_RESULTS_INDEX.md)、[E/M/F来源索引](indexes/source_index.csv)、[关键实现的公开导航](docs/SOURCE_CODE_MAP.md) |

**版本关系：可行性复审v2修订了上一版 D0、A的样本可用性、H时间信息、B信息时序与计算预算。旧报告保留是为了追溯，不代表所有解释仍有效。** 本次对抗审查为两轮自我审查，不是独立专家验证。

## 当前结论与未完成事项

- 首选候选 A：研究确定性部署对应的 Cost target、Actor安全项和dual；已有反转现象支持研究，不证明它必然有效。先检查工程合同，再与同期 `SINGLE_ANCHOR` 比较。
- B是备选：原环境先推进profile再执行动作，必须区分已知下一profile的oracle诊断与实际可用信息下的控制器。尚未验证快照恢复、闭环收益与时延。
- H只作后续时域消融：原Cost已能读取时间尾部；需要隔离cost_gamma与优化尺度。C保守Cost ensemble暂缓，等待同策略低估证据。
- 未启动以上新实验，没有稳定超过base的证明；3个种子的历史结果不能支持普遍鲁棒结论。

## 收录范围

- 18个版本阶段，早期设计、个性化、Dynamic Actor、Safe RL、紧预算、图/联邦消融、三算例SAC/RF、十月调优、十一月诊断、Round2—Round4。
- 110份本轮三阶段分析产物；25个E类结果来源、83个M类机制/历史来源、12个F类审查源码来源均有直接副本及哈希。
- 原始逐种子CSV、R4小型文本归档及51个可直接浏览的归档成员、原方案和负面/无效结果记录。
- 关键训练、环境、动作映射、安全模块、R3/R4运行源码及配置；源码供阅读，不能视为完整可训练发行包。

具体数量与初次发布状态见 [发布清单](indexes/publication_inventory.json)。其“原库仍私有”记录属于首次发布时的历史状态，之后用户另行要求将主原库公开。其他历史仓库和草稿Release仍可能需要权限；当前分析所引用的E/M/F文件可通过本仓库索引直接读取。详见 [来源与覆盖边界](docs/PROVENANCE_AND_SCOPE.md)。

## 复算与完整性

```bash
python tools/verify_public_bundle.py
python -m pip install -r requirements-analysis.txt
python tools/recompute_r3_r4.py
```

第一个命令只读文件并核验SHA256；第二个脚本仅从公开的R3/R4 CSV复算，输出到`outputs/`。两者不加载权重、不构建环境、不训练、不执行潮流。历史脚本按原字节归档，部分保留Windows绝对路径及私有API调用，不能假定直接可移植运行。

统计单位是训练种子：先在种子内汇总场景，再配对；阶段/执行方式/压力条件分开。1%、2%、5%只是描述性代价容差，不是电气标准或统计等效界限。
