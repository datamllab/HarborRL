# 在 OpenSandbox 中执行任务

[English](../sandbox-rollout.md) · [中文手册](README.md)

## 配置标准 OpenSandbox

默认环境为 Docker。要使用 OpenSandbox，在 Python 3.12+、Harbor 0.23.0 的 Linux 执行器上运行 `pip install -e '.[sandbox]'`。从 [Sandbox 配置示例](../../examples/native/sandbox.yaml)开始，填写不带 `/v1` 的服务地址、权限受限的凭据文件和精确镜像绑定。适配器选项不得内含凭据，仅允许可信配置选择适配器。

训练 YAML 中设置 `harbor.environment.runtime: sandbox` 和 `harbor.environment.config`。服务部署还需设置 `rollout.provider: sandbox`。本地传输要求执行器列表为空。SSH 传输须列出执行器，在各端安装适配器并使用相同共享路径。对以 Dockerfile 定义的任务，用 `task_digests` 将原任务构建的镜像绑定到任务摘要。摘要覆盖文件内容和模式，任务变更后不能退回名称匹配。

## 智能体安装与准入

常规安装可能需要网络。若使用固定版本的 Claude 可执行文件，在 `installation` 中设置 `mode: offline_binary`、`version`、`binary` 和 `sha256`。目标系统须为 Linux x86_64 glibc，且 HOME 可写。原生 Claude 保留 token 计数，跳过逐步估价和 CLI 总金额解析。金额留空，不能据此判断是否收费。

固定版本 Claude Code `2.1.141` 只有在会话、逻辑轮数、末次工具调用和 `error_max_turns` 匹配，原验证器奖励存在且清理已确认时，才能接纳预算截断轨迹。保留采样文本、token ID 和对数概率。不能因零奖励而重试。环境启动、智能体安装以及 SDK 创建和请求各有独立时限。

`max_live_instances` 限制存活实例总数，各镜像另有配额。`startup_concurrency` 单独限制并发创建数。跨主机锁目录需要共享文件系统支持 flock。槽位失败后，先取消并等待同组其余任务结束，再决定是否恢复。

<a id="independent-cleanup-and-admission-debt"></a>

## 独立核验清理与恢复准入

独立观察进程在原 Linux 执行器上核验进程归属、会话和启动身份。对于已知分配，必须同时取得 GET 404、完整一致的分页清单中无此分配以及进程清理证明。仅有 DELETE 回执不足以放行。创建结果未知时先核实归属。保留标记和不可变核验回执，欠账解决前继续占用容量配额。

## 整批 rollout 恢复

可重试的基础设施故障会使整批未完成的生成失效。固定任务顺序、槽位、采样策略和推理版本。重跑使用新身份，只接纳通过审计的完整组。启动前通过 `HARBORRL_NATIVE_GENERATION_POLICY` 设置尝试数、失败组数及种子重跑上限，持久化预算跨重启有效。协议错误、取消、预算耗尽或清理未完成时均不能走此恢复路径。

用 `training.resume` 指定 Slime 检查点根目录以恢复原生训练。`training.num_rollout` 是目标总数，从编号 `k` 恢复至少要设为 `k + 2` 才会再次更新。`training.max_ckpt_keep` 控制保留数量；回收旧检查点前，须为完整的新检查点预留空间。可用 `training.export_hf` 单独导出推理权重，与优化器状态分开保存。
