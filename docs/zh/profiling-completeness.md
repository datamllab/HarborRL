# 分析运行耗时与核对对数概率

[English](../profiling-completeness.md) · [中文手册](README.md)

原生训练和数学训练配置默认使用 `profiling.mode: metrics`。各进程将主机侧区间写入 JSONL，无需每轮采集 GPU 轨迹。`off` 关闭写入。需要深入分析某个阶段时，可用 `detailed` 指定从零开始的 rollout 编号。

## 查看运行记录

```bash
harborrl profile watch "$RUN_DIR" --once
harborrl profile inspect "$RUN_DIR"
harborrl profile export "$RUN_DIR" --format csv --output "$CSV"
```

watch 显示最近处理的调度样本及样本数。离线 inspect 可从运行目录或解出的性能目录中的 `events/` 重建采样时间线。沿驱动端依次查看 rollout、训练、权重同步和检查点。保存调用结束只说明驱动端调用已返回，异步存储是否持久化须另行核实。

## 定位冷启动耗时

以 `startup.models` 为驱动端总耗时。子区间分别记录资源放置、跟踪初始化、创建 rollout 管理器、创建训练模型、首次权重同步，以及按条件执行的权重加载、比对和 KV 加载。`startup.models.initial_weight_sync` 已包含等待训练端 `training.weight_sync` 和调用内一致性检查的时间，相加会重复计时。

在同一 Hub 工作进程的日志中，按 `parent_span_id` 将 `rollout.hub.*` 和 `rollout.attempt` 匹配到同一个 `rollout.hub_attempt`。用 attempt 开始时的 `monotonic_time` 减去父区间开始时间，得到前置间隔。父区间总时长还包含执行与清理。子区间分列导入、tokenizer 加载、指纹计算与核验、后端准备、网关启动和 attempt 准备，剩余间隔保留为未归因。`first_in_process` 标记该进程首次进入 Hub 执行器，包含失败或合成请求，不能据此断定依赖或文件系统缓存处于冷态。

## 时间与覆盖范围

阶段墙钟时间以驱动端区间为准。调度器从收件时刻计算首 token 延迟，预填充从前向开始到预填充完成，解码从首个到末个被接纳的 token。端到端吞吐包含排队。时间戳缺失或乱序时，相应指标留空。

在 SGLang 环境安装 HarborRL；若用 `SGLANG_PLUGINS` 筛选插件，须包含 `harborrl_profile`。在 `profiling` 下设置 `engine_sampler.interval_sec` 采集调度决策（零表示关闭）。按分片、PID 和 rank 查看队列与运行批次，各分片的工作可能重叠。在各采样环境安装 `nvidia-ml-py`。按 PID 筛选的 NVML 采样只对间隔不超过两秒的相邻设备时间戳积分。`resource_sampler.interval_sec` 控制采样间隔（零表示关闭）。

跨主机比较前先检查 `continuous.missing`、丢失事件及时间校准。缺少有效校准时，按本地单调时钟排序。

<a id="gpu-waits"></a>

## 沿关键路径定位 GPU 等待

轨迹在等待工具、验证或环境时仍然活跃，此时可能没有在途的推理请求。请求在途只指后端调用尚未完成，可以包含排队或传输，并不代表 GPU kernel 正在执行。判断 GPU 活动需要设备侧观测。

1. 对照 rollout 墙钟时间，查看环境准备、智能体交互、验证、清理和训练。根据重叠的执行器区间找出拖尾任务。各区间相加得到执行器累计时间，可能超过阶段墙钟时间。
2. 在同一引擎上，将调度器收件、前向开始、预填充结束、首末 token 的时刻，对齐采样到的批大小和队列深度。队列积压且推理进程繁忙时，应检查推理阶段；准备环境时队列为空，则应先检查任务供给。
3. 按主机、角色和物理设备对照 `busy_process_sec` 与 `covered_process_sec`。多个 PID 可同时累积进程秒。整机 GPU 负载需单独查看。首次采样、长间隔或不可见的 PID 均无覆盖区间，只有实测空闲区间才支持活动量为零的判断。

### 每次验证一个改动

固定任务顺序、策略、token 与轮次预算。每次只调整一个因素（如执行器并发数），对照同一阶段、获准训练的 token 数和采样覆盖范围。保留被拒组的时间线。确认生成被拒后，会向协调端上报字段和原因；分别统计通知、替换及清理耗时。通知携带尝试身份、回答标识和原因码。被拒输出仅用作诊断证据，即使写入证据失败，也不能将其用于训练或按传输失败重试。残缺组不能进入训练。

## 深入追踪

在 `profiling.trace.rollouts` 中选择 rollout 编号，并在 `profiling` 下开启 `trace.pytorch` 或 `trace.sglang`。用 `memory.snapshot_rollouts` 指定内存快照窗口。写入队列有上限，压力过大时可能丢失事件。采集与刷新错误用于诊断，原始训练异常会保留。

<a id="logprob-consistency"></a>

## 核对训练与推理的对数概率

在优化器更新前，对照相同前缀下同一批回答 token 的对数概率。用行为策略 `q` 与冻结的训练策略 `p0` 衡量后端偏差，用当前训练策略与 `p0` 衡量优化引起的偏差。指标只覆盖采样 token，原生损失函数保持不变。

`consistency.mode` 默认为 `off`。原生训练可用 `--set consistency.mode=audit` 记录数值超限。`enforce` 要求显式设置 `max_abs_delta`，在准入前拒绝超限数据。阈值应根据目标精度、模型、内核和并行布局校准。两种模式都会拒绝结构证据缺失或无效的数据。

### 原生 Megatron / SGLang

使用稠密模型、同步全量 NCCL 同步、PP=CP=1，按需使用 TP/DP。temperature 和 top-p 均为 1，关闭 top-k。不支持 critic、旧 actor 队列、MoE、release-train 及 routing replay。每次权重同步（包括末次）后，每个引擎都须针对该策略版本通过相同的固定 token 探针。实际 rollout 批次另核验 token、掩码、策略、分词器、模板及所请求采样参数的摘要。

解析器收到的文本必须与全部生成 ID 的可见解码一致。仅可省略请求中声明且由 SGLang 明确报告命中的末尾停止串。在 `consistency/` 下查看逐批及同步报告。[数学训练后端](math-distill.md)在反向传播前对冻结批次执行教师强制计算，并继续执行自身的 `training.behavior_tolerance` 检查。
