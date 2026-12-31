# 执行沙箱任务与恢复 rollout

[English](../sandbox-rollout.md) · [中文手册](README.md)

## 配置标准 OpenSandbox

默认环境为 Docker。要使用 OpenSandbox，在 Python 3.12+、Harbor 0.23.0 的 Linux 执行器上运行 `pip install -e '.[sandbox]'`。从 [Sandbox 配置示例](../../examples/native/sandbox.yaml)开始，填写不带 `/v1` 的服务地址、权限受限的凭据文件和精确镜像绑定。适配器选项不得内含凭据，仅允许可信配置选择适配器。

训练 YAML 中设置 `harbor.environment.runtime: sandbox` 和 `harbor.environment.config`。服务部署还需设置 `rollout.provider: sandbox`。本地传输要求执行器列表为空。SSH 传输须列出执行器，在各端安装适配器并使用相同共享路径。对以 Dockerfile 定义的任务，用 `task_digests` 将原任务构建的镜像绑定到任务摘要。摘要覆盖文件内容和模式，任务变更后不能退回名称匹配。

在试运行中查看解析出的命令。`deployment.layout: colocate` 要求 actor、rollout 和总 GPU 数一致，此时才向 Slime 传递 `--colocate`。分离部署分别分配训练与推理资源。

## 智能体安装与准入

常规安装可能需要网络。若使用固定版本的 Claude 可执行文件，在 `installation` 中设置 `mode: offline_binary`、`version`、`binary` 和 `sha256`。目标系统须为 Linux x86_64 glibc，且 HOME 可写。原生 Claude 保留 token 计数，跳过逐步估价和 CLI 总金额解析。金额留空，不能据此判断是否收费。

固定版本 Claude Code `2.1.141` 只有在会话、逻辑轮数、末次工具调用和 `error_max_turns` 匹配，原验证器奖励存在且清理已确认时，才能接纳预算截断轨迹。保留采样文本、token ID 和对数概率。不能因零奖励而重试。环境启动、智能体安装以及 SDK 创建和请求各有独立时限。

每次 Sandbox 尝试都要取得容量租约，同时占用 `max_live_instances` 总配额和对应镜像配额。`startup_concurrency` 单独限制并发创建数。跨主机锁目录需要共享文件系统支持 flock。槽位失败后，先取消并等待同组其余任务结束，再决定是否恢复。

### 并行写入生命周期事件和快照

在可信 Sandbox YAML 顶层设置 `overlap_lifecycle_fsync: true`，可让同一状态的两次写入并行执行。该字段仅接受布尔值，与 `overlap_binary_checksum` 相互独立。省略时保留原配置和运行时摘要，显式设置的值参与摘要计算。省略或设为 `false` 均使用串行写入。

调用线程发布不可变事件，保留原有冲突检查及文件和目录同步。一个临时线程负责将快照写入独立的临时文件，刷新缓冲区、同步并关闭文件。调用线程即使遇到取消也会等待该线程退出，只有两路均成功后才原子替换快照。失败时保留旧快照并清理临时文件，已发布的事件可能领先于快照。两路均失败时优先报告事件发布错误。每次调用同步完成，释放容量仍需独立删除证据。

在 `metrics` 或 `detailed` 模式且分析记录器启用时，`sandbox.lifecycle_io` 为每个状态记录一次 `end` 或 `error` 事件。`duration_sec` 从状态更新后开始，计至替换完成或失败清理结束，包含线程创建和等待退出。属性 `status` 和 `overlap_lifecycle_fsync` 分别标明状态和开关。`publish_sec` 覆盖事件发布全过程，`snapshot_sec` 从创建临时文件计至关闭，`replace_sec` 仅计原子替换。失败时只记录已尝试的阶段。两路都执行时，`overlap_sec` 表示发布与快照写入区间的交集。总耗时以 `duration_sec` 为准，合并各阶段耗时需扣除一次交集，也不要把这部分耗时再加到所属状态的持续时间上。

### 在等待就绪时并行计算本地摘要

使用 `installation.mode: offline_binary` 时，可在可信 Sandbox YAML 顶层设置 `overlap_binary_checksum: true`。省略该字段或设为 `false` 时保持原有串行校验。该配置受运行时摘要约束，智能体和模型输入无法开启。

记录创建成功后，执行器在 Harbor 验证就绪期间为本次尝试启动一次本地 SHA-256 读取。安装时等待剩余读取完成，文件状态、安装配置或沙箱归属有变则拒绝安装。上传后的摘要和 CLI 版本仍须校验。取消时通知读取线程在两个 1 MiB 数据块之间停止，正在进行的文件读取可能继续至该块结束。仅在本地存储能承受并发读取时启用。

这可以缩短就绪到完成安装的时间。就绪探测、认证、重试间隔和超时保持原样。每个进程持有自己的尝试，沙箱和摘要均不跨尝试复用，也不提前请求模型。释放容量仍需独立删除证据。

## 同步轮次的 Rollout 性能

### Hub 工作进程

Hub、工作进程和 Runner 需一起更新。在现有 `python -m harborrl.deployment.hub_client` 的 rollout 命令中保留原有 profile 和部署参数，按需追加以下参数。

```sh
--rollout-slots 4 --max-inflight-inference 2 --prepare-ahead 1 --adaptive-rollout
```

两项功能默认关闭。启用任一项会同时打开取消监视，需要至少两个任务槽和支持 `/pull/rollout_task/sync` 的 Hub。Hub 在分配前匹配运行、轮次、批次和锁定策略。每个进程只持有一份租约，报告结束后才可再次领取。不会增加槽数或复用环境。共享沙箱仍需在各槽使用同一个工作进程私有的 `HARBORRL_SANDBOX_ADMISSION_DIR` 和一致的 `HARBORRL_NATIVE_SANDBOX`。

- `--prepare-ahead N` 在任务槽内最多提前准备 N 个尝试，取值为 `0 <= N < 槽数`。关闭自适应时，活跃 Agent 上限为 `min(槽数 - N, max_inflight)`。独立 Trial 在 Harbor 的 `agent-start` 钩子等待放行。`agent-end` 释放 Agent 名额，原生验证与回收仍持有任务槽和沙箱租约。等待计入原有尝试超时。
- `--adaptive-rollout` 从一个活跃 Agent 开始。每秒评估一次，当前名额用满且推理有余量时可增加一个。请求饱和、等待许可、请求报错或有请求连续 30 秒无进展时，目标减半。已运行的 Agent 正常结束。上限为 `min(槽数, max_inflight)`，推理仍受进程共享信号量限制。空队列沿用长轮询和退避。

### 沙箱安装

原有 `offline_binary` 默认上传流程保留。在该安装配置内添加 `batch_install: true`，可合并一次上传前后的远端检查。使用可信预置镜像时，在沙箱配置中采用以下片段，替换锁定版本及小写 SHA-256。

```yaml
batch_log_types: true
installation:
  mode: image_binary
  binary: /opt/agents/claude
  version: "1.2.3"
  sha256: "<64 位小写十六进制摘要>"
```

预置文件须位于 `/opt` 下的只读挂载，限单链接常规文件，最大 512 MiB。两条优化路径需要 Linux x86-64 glibc、Python 3 和无符号链接的可写 HOME 路径。安装时校验副本摘要、设置 0755 权限、原子替换 HOME 下的可执行文件并检查版本。预置校验在每次沙箱安装时执行，主机探测会标注延后检查。此模式须关闭 `overlap_binary_checksum`。出错即中止安装。

`batch_log_types` 独立启用，适用于托管 OpenSandbox 适配器中已停止写入、未挂载的 Linux 日志目录。它预读一次 SDK 列表，将 `/logs/agent` 和 `/logs/verifier` 各自顶层 2 至 64 个类型未知的简单文件名合并探测。传输、过滤、权限和奖励解析仍由 Harbor 执行。嵌套路径和指定用户的检查走原生逻辑。小目录可能因额外列目录开销而变慢。重写 `download_dir` 的适配器需要调用托管父类，无需修改 SDK。

### 观测

```sh
python -m pytest -q -s tests/harborrl/test_rollout_supply.py::test_same_load_cli_pipeline
harborrl profile inspect RUN_DIR
```

CPU 对照固定六个合成尝试、四个槽和一个推理许可，只调整提前准备数，输出总耗时和各阶段两两重叠秒数。它使用内存传输与模拟阶段耗时。实际对照应固定题目、策略、奖励、槽数和沙箱配额，多轮比较。

每轮 JSON 的 `inference_activity` 包含请求墙钟并集 `union_sec`、覆盖率 `coverage`（0 至 1）、空闲秒数 `idle_sec`、峰值 `peak_concurrency` 和各并发度累计秒数。`active_attempts` 统计含准入和清理的 `rollout.attempt`。时间窗优先取 `rollout.generation` 并集，缺失时依次使用 `rollout.total`、`iteration.rollout`。跨机估算要求区间两端均有邻近的同步时钟参考。先看 `status` 和 `reasons`，部分数据只代表已观测区间，证据不足时空闲秒数为空。覆盖率描述客户端请求时间，无法据此推断 GPU 利用率。

`inference_activity.local_attempt_window` 使用同一台 Runner 的单调时钟，从首个尝试开始到最后一个尝试结束，包含中间空档。该局部窗口单独输出同名请求指标及 `active_attempts`。请看它自己的 `status` 和 `reasons`。标为 `observed` 需要主机和运行身份唯一明确、批次和策略一致、事件成对、请求标识唯一且完整落在所属尝试内。证据不足时局部空闲时间和覆盖率为空。该窗口不含首尾尝试以外的耗时，跨机无法对时时也不会回填全局覆盖率或空闲时间。

## 原生 Hub 执行器的 Qwen 工具 JSON 策略

启动前，在每个真实 **rollout puller** 进程的环境中设置 `HARBORRL_HUB_INVALID_TOOL_JSON=verbatim_text`，同一轮训练保持一致。默认值为 `strict`，其他值会触发配置错误。仅在 actor 上设置无效，任务请求或模型输出也不能开启此策略。开关只作用于执行器创建的 Qwen SGLang 后端。

仅当原始 logprob 已审计、权重版本匹配、token 证据完整、解码文本逐字一致且正常 `stop` 时，才允许把一个闭合 `<tool_call>` 内的 JSON 语法错误作为单个原文文本块结束本轮。块外只允许空白，块内须为括号和引号配对的对象。显式匹配的停止标记须为末尾 EOS token。混合动作、嵌套标记、思考块、截断、非有限数、字段结构错误和证据不一致仍会拒绝。合法调用仍生成 `tool_use`。

执行器保留全部原文及空白、token ID、logprob、服务输出摘要和采样设置，不执行文本内的工具，不补造结果，也不重采。封存的回合记录 `verbatim_reason=qwen_tool_json_syntax` 和实际消费内容摘要。开启性能分析时，`inference.invalid_tool_json.verbatim_text` 事件的属性仅含原因。原生会话必须逐字确认最终内容，奖励仍由验证器决定，导出仍要求完整组。

<a id="runtime-recovery"></a>

## 封存尝试与恢复运行环境

关闭一次尝试后，其凭据被撤销。封存时先等待在途请求结束，再持久化 `trace.json`，然后释放完整轮次和错误信息。重复封存读取不可变记录，写入失败则保留内容以便重试。系统保留精简的身份记录，以检查唯一性及策略版本准入条件。切换推理权重版本前先排空请求并封存当前组，随后才能接纳新版本的样本。

<a id="independent-cleanup-and-admission-debt"></a>

## 独立核验清理与恢复准入

独立观察进程在原 Linux 执行器上核验进程归属、会话和启动身份。对于已知分配，必须同时取得 GET 404、完整一致的分页清单中无此分配以及进程清理证明。仅有 DELETE 回执不足以放行。创建结果未知时先核实归属。保留标记和不可变核验回执，欠账解决前继续占用容量配额。

未解决的 `cleanup-required.json` 会阻止 Docker 与 Sandbox 接纳新尝试，重启后仍然有效。检查尝试级和执行器子目录中的记录，在资源所属主机确认相应资源已删除。保留其他证据，仅处理已确认解决的标记。归属不明时继续阻止准入。

## 整批 rollout 恢复

可重试的基础设施故障会使整批未完成的生成失效。固定任务顺序、槽位、采样策略和推理版本。重跑使用新身份，只接纳通过审计的完整组。启动前通过 `HARBORRL_NATIVE_GENERATION_POLICY` 设置尝试数、失败组数及种子重跑上限，持久化预算跨重启有效。协议错误、取消、预算耗尽或清理未完成时均不能走此恢复路径。

用 `training.resume` 指定 Slime 检查点根目录以恢复原生训练。`training.num_rollout` 是目标总数，从编号 `k` 恢复至少要设为 `k + 2` 才会再次更新。`training.max_ckpt_keep` 控制保留数量；回收旧检查点前，须为完整的新检查点预留空间。可用 `training.export_hf` 单独导出推理权重，与优化器状态分开保存。

## 嵌入式事件循环

连续的 Slime 同步调用共享缓存的运行环境、事件循环及信号量。更换配置前，在两次调用之间且没有活动事件循环时执行 `harborrl.rollout.runtime.close_runtime()`。它会取消并等待任务结束，关闭网关、执行器和事件循环。跨循环复用会触发 `RuntimeLifecycleError`。RolloutService 有自己的常驻循环。
