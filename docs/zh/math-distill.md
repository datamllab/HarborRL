# 训练与评估数学策略

[English](../math-distill.md) · [中文手册](README.md)

`transformers-math-onpolicy-v1` 在训练进程中用学生模型生成新回答并评分。这个参考后端支持 CPU 或复制式数据并行 GPU 上的 eager float32 训练，不支持张量并行或流水线并行。

## 用本地预训练权重完成首次更新

在 Linux Git 工作副本根目录运行。环境需已有 Python 3.10+ 和 `distill` 依赖（PyTorch `>=2.5,<3`、Transformers `>=4.49,<5`）。`python -m harborrl.distill.cli` 与 `harborrl distill` 使用同一命令入口，无需将控制台脚本加入 `PATH`。

[单步 OPD 配方](../../examples/distill/first-update.yaml) 要求用户提供两个可信、完整且预训练权重不同的 Hugging Face 本地因果模型目录。可考虑 DistilGPT2 学生和 GPT-2 small 教师，**具体快照必须满足以下条件**。无需登录、下载、远程代码或模拟教师。

- 两个模型均须支持 eager FP32 和至少 128 个位置。快速分词器的序列化结果、特殊 token 映射、聊天模板和词表须完全一致。每个模型的词表大小须等于分词器长度，不支持填充词表。必须有 EOS，缺少 PAD 时使用 EOS。提示按原文添加特殊 token，不套用聊天模板。
- 传入已导入的规范 `tasks.jsonl`（最多 16 MiB）。训练需要 `train` 行。提示编码后加 8 个回答 token 不得超过 128 个位置。OPD 配方从首条训练任务采样一条新轨迹，不将导入的答案当作采样结果。
- 两种配方的 `tasks.eval_split` 都要与实际留出集对应，默认是 `test`。若留出集是 `validation`，请在训练前将所用 YAML 的 `tasks.eval_split` 设为 `validation`，保留原 `tasks.path`。此字段参与检查点签名，评估与恢复时须保持一致。
- 默认使用 CPU。单卡只需将训练命令中的 `--device cpu` 改为 `--device cuda`，保留 `world_size: 1`。显存须能同时容纳两个模型、学生梯度、AdamW 状态和激活值。配方不保证 GPU 容量或性能。

替换下面的输入路径。命令行路径相对于当前目录，YAML 中的路径相对于 YAML 所在目录。使用全新输出目录。可先在训练命令末尾加 `--dry-run` 预览数据和启动方案，此时不打开权重，也不创建运行文件。

```bash
RUN=runs/math-first-update
python -m harborrl.distill.cli train examples/distill/first-update.yaml \
  --tasks /data/imported/tasks.jsonl --student-checkpoint /models/distilgpt2 \
  --teacher-checkpoint /models/gpt2 --device cpu --out-dir "$RUN"
python examples/distill/check_update.py "$RUN"
```

### 只有一个本地检查点

使用 [REINFORCE 配方](../../examples/distill/reinforce.yaml)，`--student-checkpoint` 会将学生切换为 `hf_local`。无需教师、模拟评分器或 `--allow-synthetic`。同样可用 `--device cuda` 切换到单卡。下例只跑一步，沿用配方的 64 条轨迹，每条最多生成 1 个 token。若回答全部无法解析，奖励为零，可能没有有效更新。

```bash
RUN=runs/math-single
python -m harborrl.distill.cli train examples/distill/reinforce.yaml \
  --student-checkpoint /models/distilgpt2 --tasks /data/imported/tasks.jsonl \
  --out-dir "$RUN" --device cpu --steps 1
python examples/distill/check_update.py "$RUN"
```

### 复算更新证据

[标准库检查脚本](../../examples/distill/check_update.py) 读取运行信息、摘要和 rank 0 的逐步指标，适用于本次恰好新增一步的单进程训练，也支持恢复后新增一步。退出码 0 表示有效更新，1 表示无有效更新，2 表示证据缺失或不一致。脚本检查检查点文件是否存在，下面的评估命令会重新加载可信检查点并核验其状态摘要。

在 `metrics/000001-rank0.json` 中同时核对三项条件。裁剪前的 `gradient_norm` 有限且大于 0，`optimizer_step_succeeded` 为真（普通 AdamW 正常返回），`trainable_digest_before` 与 `trainable_digest_after` 不同。可训练参数的 SHA-256 摘要排除缓冲区、冻结参数和重复的共享权重。加载模型和每次更新后，训练器在计算完整模型版本时同步计算该摘要，并复用为下一步的起始值。非有限梯度范数会在 AdamW 前终止训练。梯度为零时即使动量使参数移动，或参数没有变化，都记为 `effective_update: false`。教师与行为策略的分数完全相同时，OPD 没有信号。

`summary.json` 的 `optimizer_steps`、`nonzero_gradient_steps` 和 `effective_update_steps` 只统计本次运行。`first_effective_step` 为绝对步号，无有效更新时为 `null`。运行完成本身不能证明发生了有效更新或数学能力提升。JSON 检查也无法认证本地权重的来源。

### 评估与恢复

复用保存的配置，保持任务和权重不变。评估也可以额外指定 `--device cpu`。恢复时用新目录，将 `--steps` 设为目标总步数，并保持训练目标和全局批配置不变。

```bash
python -m harborrl.distill.cli evaluate "$RUN/config.json" \
  --checkpoint "$RUN/checkpoint-000001.pt" --output "$RUN/evaluation.json"
python -m harborrl.distill.cli train "$RUN/config.json" \
  --resume "$RUN/checkpoint-000001.pt" --steps 2 --out-dir "${RUN}-resume"
python examples/distill/check_update.py "${RUN}-resume"
```

## 合成输入的 CPU 冒烟测试

[测试配方](../../examples/distill/opd.yaml) 使用随机初始化的 `tiny_qwen`、字节分词器和模拟教师。训练、评估和恢复均需显式传入 `--allow-synthetic`。结果仅说明流程运行情况。

```bash
python -m harborrl.distill.cli train examples/distill/opd.yaml --allow-synthetic --steps 1
python examples/distill/check_update.py runs/math-opd-smoke
```

## 数据与评分

`exact_rational_v1` 比较限定范围内的数值答案，不执行生成文本。正确、错误、无法解析和不支持的答案分别得 +1、−1、0 和 0。`reinforce` 使用最终奖励，`prm` 使用各步至结束的累计奖励，`opd` 比较冻结教师和行为策略对采样 token 的对数概率，`prm_opd` 合并后两项。导入的精选文本缺少行为概率，不能作为同策略训练批次。

反向传播前核验掩码、身份和冻结的行为概率。数据并行时，全局批大小必须能被 rank 数整除。SSH 目标须能按相同绝对路径访问代码、数据和模型。
