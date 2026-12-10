# 训练与评估数学策略

[English](../math-distill.md) · [中文手册](README.md)

`transformers-math-onpolicy-v1` 在训练进程中用学生模型生成新回答并评分。这个参考后端支持 CPU 或复制式数据并行 GPU 上的 eager float32 训练，不支持张量并行或流水线并行。

## 安装并运行

在 Linux Git 工作副本中使用 Python 3.10+ 安装可选依赖。先试运行随附的 [OPD 配置](../../examples/distill/opd.yaml)。其中的小模型和模拟教师需要显式启用测试输入。

```bash
pip install -e '.[distill]'
harborrl distill train examples/distill/opd.yaml --allow-synthetic --dry-run
harborrl distill train examples/distill/opd.yaml --allow-synthetic
```

路径相对于 YAML 解析。使用新的输出目录。SSH 目标须能按相同绝对路径访问代码、数据和模型。数据并行时，全局批大小必须能被 rank 数整除。使用 `harborrl distill evaluate "$CONFIG" --checkpoint "$CHECKPOINT" --output "$RESULT"` 单独评估可信检查点（测试输入需加 `--allow-synthetic`）。

## 数据与评分

`exact_rational_v1` 比较限定范围内的数值答案，不执行生成文本。正确、错误、无法解析和不支持的答案分别得 +1、−1、0 和 0。`reinforce` 使用最终奖励，`prm` 使用各步至结束的累计奖励，`opd` 比较冻结教师和行为策略对采样 token 的对数概率，`prm_opd` 合并后两项。导入的精选文本缺少行为概率，不能作为同策略训练批次。

`hf_local` 仅加载本地因果模型，禁用远程代码。快速分词器、词表、特殊 token 和序列化方式必须一致，不支持填充词表。反向传播前核验掩码、身份和冻结的行为概率。恢复时，用 `--resume` 指向可信检查点，选择新输出目录，并将 `training.steps` 设为目标总步数。保持训练目标和全局批配置兼容。
