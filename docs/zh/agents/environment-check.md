# 启动前检查部署环境

[English](../../agents/environment-check.md) · [中文手册](../README.md)

先说明目标验收级别、配置，以及控制端、执行器和 GPU 节点的分工。先做只读检查。写入配置、安装依赖、下载权重、拉取镜像、挂载存储或启动服务前，须取得明确授权。不得索取或披露凭据。每次完成获准的变更后，重新执行受影响的检查。

## CPU 开发环境

准备 Git 工作副本、Python 3.10+ 和 uv 0.9+。先用 `uv sync --extra dev --dry-run` 预览锁定环境的安装计划。获得授权后，在控制端执行以下命令。CLI 和测试均通过后才能记录 `cpu_development`。

```bash
uv sync --extra dev
uv run harborrl --help
uv run pytest
```

## 原生训练部署

在路径所属的机器上做检查。Linux 执行器需核实 Python 3.12+、Harbor 0.23.0、任务可见性及 Docker 或所选 Sandbox 适配器。GPU 端需确认设备、模型和分词器可访问，后端可导入。如需安装固定版本的后端，在 GPU 端执行以下命令，并在启动训练的 shell 中加载环境。

```bash
bash scripts/bootstrap_backends.sh "$BACKEND_DIR"
. "$BACKEND_DIR/harborrl-backend.env"
```

核实各端相同路径的共享存储、所选 SSH 连接，以及包括任务容器在内的各调用端的域名解析和路由。在控制端检查[部署](../deployment.md)计划。

```bash
uv run harborrl doctor --config "$CONFIG"
uv run harborrl train "$CONFIG" --dry-run
```

逐角色说明`ready`、`not_ready` 或 `unknown`，列出命令、退出状态、依据、待查原因及能解决当前问题的最小操作。所有可静态核实的角色检查、doctor 和启动计划通过后才能记录 `deployment_preflight`。在线网关和镜像检查可以待定。实际训练需另获授权，只有真实训练记录才能支持 `training` 级别。
