# 追踪训练与 rollout 的各个阶段

[English](../profiling-completeness.md) · [中文手册](README.md)

原生训练和数学训练配置默认使用 `profiling.mode: metrics`。各进程将主机侧区间写入 JSONL，无需每轮采集 GPU 轨迹。`off` 关闭写入。需要深入分析某个阶段时，可用 `detailed` 指定从零开始的 rollout 编号。

## 查看运行记录

```bash
harborrl profile watch "$RUN_DIR" --once
harborrl profile inspect "$RUN_DIR"
harborrl profile export "$RUN_DIR" --format csv --output "$CSV"
```

watch 显示最近处理的调度样本及样本数。离线 inspect 可从运行目录或解出的性能目录中的 `events/` 重建采样时间线。沿驱动端依次查看 rollout、训练、权重同步和检查点。保存调用结束只说明驱动端调用已返回，异步存储是否持久化须另行核实。

## 时间与覆盖范围

阶段墙钟时间以驱动端区间为准。并发执行器的耗时会重叠，在途请求数也包含等待中的请求。调度器从收件时刻计算首 token 延迟，预填充从前向开始到预填充完成，解码从首个到末个被接纳的 token。端到端吞吐包含排队。时间戳缺失或乱序时，相应指标留空。

在 SGLang 环境安装 HarborRL；若用 `SGLANG_PLUGINS` 筛选插件，须包含 `harborrl_profile`。在 `profiling` 下设置 `engine_sampler.interval_sec` 采集调度决策（零表示关闭）。按分片、PID 和 rank 查看队列与运行批次，各分片的工作可能重叠。在各采样环境安装 `nvidia-ml-py`。按 PID 筛选的 NVML 采样只对间隔不超过两秒的相邻设备时间戳积分。`resource_sampler.interval_sec` 控制采样间隔（零表示关闭）。

跨主机比较前先检查 `continuous.missing`、丢失事件及时间校准。缺少有效校准时，按本地单调时钟排序。区分缺测和实测为零。变更设置前，可按 [GPU 诊断指南](gpu-utilization.md)缩小原因范围。

## 深入追踪

在 `profiling.trace.rollouts` 中选择 rollout 编号，并在 `profiling` 下开启 `trace.pytorch` 或 `trace.sglang`。用 `memory.snapshot_rollouts` 指定内存快照窗口。写入队列有上限，压力过大时可能丢失事件。采集与刷新错误用于诊断，原始训练异常会保留。
