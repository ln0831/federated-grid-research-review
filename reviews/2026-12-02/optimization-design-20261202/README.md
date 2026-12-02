# 本轮研究交付

这是 2026-12-02 原项目复盘之后的方向研究，旧报告保留在上一级目录。本轮没有修改原训练实现、训练模型、推理、仿真或潮流，也没有下载权重或克隆仓库。

推荐阅读顺序：

1. [优化方向研究报告](优化方向研究报告.md)：新增事实、三个候选、优先级和边界。
2. [最小验证方案](最小验证方案.md)：算法语义、门控、控制组、资源和失败条件；属于待讨论设计。
3. [文献与项目核查](文献与项目核查.md)：8 篇直接相关论文、4 个本轮 GitHub 项目及原项目复用边界。
4. [对抗审查记录](对抗审查记录.md)：两轮自我对抗审查，22 项问题与修正；未使用独立审稿人。
5. [关键数据与来源](关键数据与来源.md)：精确数值、逐种子方向、最差变化和证据位置。

每份 Markdown 均有同名 HTML，均使用本地图片，不依赖在线脚本。

## 复算与核查脚本

`scripts/analyze_objective_policy.py` 只读既有 CSV/JSON：得到 16 个候选—执行方式均值、216 个种子—指标配对、72 个汇总行和 2 张图。独立训练 n 仍为每个比较 3，216 行不是 216 次训练。`scripts/local_mechanism_audit.py` 只读已有源码和小证据包，核查额外源码 Git blob。`scripts/remote_project_audit.py` 通过 GitHub API 读取明确列出的小型文本，保存哈希/行号；不会下载模型。

```powershell
python E:/Codex/projects/federated-grid-reassessment-20261202/optimization-design-20261202/scripts/analyze_objective_policy.py
python E:/Codex/projects/federated-grid-reassessment-20261202/optimization-design-20261202/scripts/local_mechanism_audit.py
python E:/Codex/projects/federated-grid-reassessment-20261202/optimization-design-20261202/scripts/remote_project_audit.py
python E:/Codex/projects/federated-grid-reassessment-20261202/optimization-design-20261202/scripts/build_and_validate.py
```

后两个审计脚本需要 GitHub 只读访问；当前环境已有 gh 登录。本轮记录中的完整提交可复核，脚本再次运行则会重新记录当前分支 HEAD，应保留本轮回执再比较，不将未来 HEAD 当本轮身份。

## 原始来源与可追溯性

- 原始 CSV 及成员 SHA-256：[numeric_checks.json](evidence/numeric_checks.json)。
- 原实现语义、行号、额外 Git blob 验证：[local_mechanism_audit.json](evidence/local_mechanism_audit.json)。
- 外部项目提交、许可证及相关源码行：[remote_project_audit.json](evidence/remote_project_audit.json)。
- 本轮交付/数据检查：[delivery_validation.json](evidence/delivery_validation.json)。
- [上一轮原项目评估](../原项目评估报告.md)和[上一轮源码匹配表](../tables/github_source_matches.csv)。

限制：本轮没有补齐所有 epoch 的 λ/梯度曲线，没有运行新的动作反事实；未把拟议实验写成已完成，也未把所选代码的可访问性等同于论文复现成功。
