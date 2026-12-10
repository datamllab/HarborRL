# 部署控制端、训练端与执行器

[English](../deployment.md) · [中文手册](README.md)

任务选择和采样参数保存在训练 YAML 中。机器角色、解释器、端口和共享路径参见[部署示例](../../examples/native)。显式指定的部署文件优先于当前目录的 `deployment.yaml`。两者均未提供时，启动器使用本地嵌入模式。

```bash
harborrl train "$CONFIG" --deployment "$DEPLOYMENT" --dry-run
harborrl doctor --config "$CONFIG" --deployment "$DEPLOYMENT"
```

试运行解析启动计划。doctor 检查控制端、GPU 端、执行器及控制链路地址。服务模式需公布各端可达的非回环地址，端口须与配置一致。凭据保存在 YAML 之外。SSH 目标使用自己的工作副本和解释器。各角色须能按配置路径访问共享记录。

## 服务关闭与恢复

GPU 端运行一个 Slime 作业。RolloutService 通过 HTTP 传递路径和摘要，轨迹保存在共享存储中。提交超时后轮询原组。重启后，已完成组返回持久化结果。状态未知的组会阻止继续接纳任务。核实资源清理，保留记录，并用新运行继续。关闭服务时，既要排空生成请求，也要等待执行器完成清理。参见[运行恢复](rollout-runtime-lifecycle.md)。

<a id="hub-training-with-remote-workers"></a>

## 用远程执行器进行 Hub 训练

设置 `manager.mode: hub`、`hub_port`、可达的 `hub_url`、GPU 池和 `rollout.provider: hub_pull`。执行器拉取任务并发布轨迹。训练端接纳前核验摘要、槽位身份、就绪状态和策略版本。默认使用 Docker，[Sandbox](sandbox-rollout.md) 遵循相同约束。

在训练端设置 `HARBORRL_HUB_URL` 和 `HARBORRL_HUB_TOKEN_FILE`。Ray 可通过 `HARBORRL_HUB_ENV_FILE` 读取这些设置。每个执行器都须设置 `HARBORRL_HUB_ATTEMPT_MIRROR`，指向训练端可见的同一绝对共享路径。若任务根目录不同，用 `HARBORRL_HUB_TASK_PATH_MAP` 指定映射（多个 `shared_path=worker_path` 用逗号分隔）。从执行环境内部验证网关可达性。
