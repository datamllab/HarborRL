# 核对训练与推理的对数概率

[English](../train-inference-consistency.md) · [中文手册](README.md)

在优化器更新前，对照相同前缀下同一批回答 token 的对数概率。用行为策略 `q` 与冻结的训练策略 `p0` 衡量后端偏差，用当前训练策略与 `p0` 衡量优化引起的偏差。指标只覆盖采样 token，原生损失函数保持不变。

## 配置模式

`consistency.mode` 默认为 `off`。原生训练可用 `--set consistency.mode=audit` 记录数值超限。`enforce` 要求显式设置 `max_abs_delta`，在准入前拒绝超限数据。阈值应根据目标精度、模型、内核和并行布局校准。两种模式都会拒绝结构证据缺失或无效的数据。

## 原生 Megatron / SGLang

使用稠密模型、同步全量 NCCL 同步、PP=CP=1，按需使用 TP/DP。temperature 和 top-p 均为 1，关闭 top-k。不支持 critic、旧 actor 队列、MoE、release-train 及 routing replay。每次同步（包括末次）后，每个引擎都须通过相同的固定 token 探针。实际 rollout 批次另核验 token、掩码、策略、分词器、模板及所请求采样参数的摘要。

解析器收到的文本必须与全部生成 ID 的可见解码一致。仅可省略请求中声明且由 SGLang 明确报告命中的末尾停止串。在 `consistency/` 下查看逐批及同步报告。[数学训练后端](math-distill.md)在反向传播前对冻结批次执行教师强制计算，并继续执行自身的 `training.behavior_tolerance` 检查。
