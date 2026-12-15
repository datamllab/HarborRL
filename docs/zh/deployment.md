# 配置并启动训练

[English](../deployment.md) · [中文手册](README.md)

任务选择和采样参数保存在训练 YAML 中。机器角色、解释器、端口和共享路径参见[部署示例](../../examples/native)。显式指定的部署文件优先于当前目录的 `deployment.yaml`。两者均未提供时，启动器使用本地嵌入模式。

<a id="environment-check"></a>

## 按角色检查环境

先说明目标验收级别、配置，以及控制端、执行器和 GPU 节点的分工。先做只读检查。写入配置、安装依赖、下载权重、拉取镜像、挂载存储或启动服务前，须取得明确授权。不得索取或披露凭据。每次完成获准的变更后，重新执行受影响的检查。

### CPU 开发环境

准备 Git 工作副本、Python 3.10+ 和 uv 0.9+。先用 `uv sync --extra dev --dry-run` 预览锁定环境的安装计划。获得授权后，在控制端执行以下命令。CLI 和测试均通过后才能记录 `cpu_development`。

```bash
uv sync --extra dev
uv run harborrl --help
uv run pytest
```

### 原生训练部署

在路径所属的机器上做检查。Linux 执行器需核实 Python 3.12+、Harbor 0.23.0、任务可见性及 Docker 或所选 Sandbox 适配器。GPU 端需确认设备、模型和分词器可访问，后端可导入。如需安装固定版本的后端，将 `BACKEND_DIR` 设为 GPU 端的安装目录，并在启动训练的 shell 中加载环境。

```bash
bash scripts/bootstrap_backends.sh "$BACKEND_DIR"
. "$BACKEND_DIR/harborrl-backend.env"
```

核实各端同路径的共享存储、所选 SSH 连接，以及各调用端（含任务容器）的路由和域名解析。

<a id="configuration-wizard"></a>

## 用向导生成配置

离线向导生成配套的训练配置（schema 2）和部署配置（schema 1）。选择模型、任务提供方或智能体框架前，先查看已注册能力。数据集支持状态和本地是否有任务文件是两个独立字段。

```bash
harborrl options deployments --json
harborrl options fields --json
```

使用 `harborrl hub inspect --tasks-dir "$TASKS" --dataset "$DATASET" --revision "$REVISION" --run-dir "$INSPECTION"` 检查固定修订版的 Harbor 任务。从符合条件的 `NEEDS_PROBE` 记录构建[任务清单](../../examples/native/catalog.jsonl)，填写稳定的 `id`、`revision`、检查所得的 `path` 和 `task_digest`，以及验证器的 `reward_profile`。保留无效和不支持状态。

在 GPU 端准备检查点和参考模型，加载实际使用的分词器，通过 `harborrl.rollout.runtime.tokenizer_fingerprint(tokenizer)` 获取分词器及模板摘要。准备固定版本的智能体配置，以及 Sandbox 所需的镜像绑定。替换[答案模板](../../examples/options)中的所有占位符。

```bash
harborrl init --answers "$ANSWERS" --out-dir "$NEW_SITE"
harborrl validate "$NEW_SITE/config.yaml" --deployment "$NEW_SITE/deployment.yaml" --check-files --json
```

交互预览时可省略 `--answers`。非交互模式需要完整答案和新的输出目录。父目录必须已存在，训练覆盖项中的相对路径以最终配置所在目录为准。生成的配置包含 `config.yaml`、`deployment.yaml`，以及记录摘要和待查项的 `setup-manifest.json`。基本校验检查字段和跨文件一致性。加上 `--check-files` 会在控制端检查本地引用。

## 核验启动计划

在控制端使用刚通过校验的配置。

```bash
CONFIG="$NEW_SITE/config.yaml"
DEPLOYMENT="$NEW_SITE/deployment.yaml"
harborrl train "$CONFIG" --deployment "$DEPLOYMENT" --dry-run
harborrl doctor --config "$CONFIG" --deployment "$DEPLOYMENT"
```

试运行解析启动计划。doctor 检查控制端、GPU 端、执行器及控制链路地址。服务模式需公布各端可达的非回环地址，端口须与配置一致。凭据保存在 YAML 之外。SSH 目标使用自己的工作副本和解释器。

逐角色说明`ready`、`not_ready` 或 `unknown`，列出命令、退出状态、依据、待查原因及能解决当前问题的最小操作。所有可静态核实的角色检查、doctor 和启动计划通过后才能记录 `deployment_preflight`。在线网关和镜像检查可以待定。实际训练需另获授权，只有真实训练记录才能支持 `training` 级别。

<a id="hub-training-with-remote-workers"></a>

## 用远程执行器进行 Hub 训练

设置 `manager.mode: hub`、`hub_port`、可达的 `hub_url`、GPU 池和 `rollout.provider: hub_pull`。Hub 协调尝试。执行器拉取尝试、执行任务并发布轨迹。训练端接纳前核验摘要、槽位身份、就绪状态和策略版本。默认使用 Docker，[Sandbox](sandbox-rollout.md) 遵循相同约束。

在训练端设置 `HARBORRL_HUB_URL` 和 `HARBORRL_HUB_TOKEN_FILE`。Ray 可通过 `HARBORRL_HUB_ENV_FILE` 读取这些设置。每个执行器都须设置 `HARBORRL_HUB_ATTEMPT_MIRROR`，指向训练端可见的同一绝对共享路径。若任务根目录不同，用 `HARBORRL_HUB_TASK_PATH_MAP` 指定映射（多个 `shared_path=worker_path` 用逗号分隔）。从执行环境内部验证网关可达性。

若要让首次导入 Transformers 与训练端模型启动重叠，请提前启动每个常驻的 `python -m harborrl.deployment.hub_client --node-type rollout` 进程，在原有参数（含 `--profile`）上加 `--prewarm-transformers`。预热默认关闭。每个进程在轮询前导入一次 `AutoTokenizer`，期间不领取任务、不加载模型。`prewarm_transformers` 日志记录进程号、状态和耗时（秒）。导入失败后仍会轮询。每次实时请求仍按原流程导入、加载并校验各自的分词器。

## 服务关闭与恢复

GPU 端运行一个 Slime 作业。RolloutService 通过 HTTP 传递路径和摘要，轨迹保存在共享存储中。提交超时后轮询原组。重启后，已完成组返回持久化结果。状态未知的组会阻止继续接纳任务。核实资源清理，保留记录，并用新运行继续。关闭服务时，既要排空生成请求，也要等待执行器完成清理。参见[运行恢复](sandbox-rollout.md#runtime-recovery)。

<a id="web-console"></a>

## 从 Web 控制台启动

```bash
harborrl web --workspace "$WORKSPACE"
```

保持服务终端开启。每个工作目录由一个进程持有，一次执行一个作业。按[向导](#configuration-wizard)准备输入，检查本地文件，核对生成的 YAML。保存新配置，查看试运行计划，再执行 doctor，然后启动训练。Windows 支持配置与试运行；在线 doctor 和训练需要 POSIX 控制端及相应的训练环境。

### 连接远程控制端

先在控制端启动服务，再从工作站转发其回环端口。在本地打开服务输出的网址时保留 token 片段。会话 token 同时保护读写操作，请妥善保管；此单用户服务不得通过公共代理暴露。

```bash
harborrl web --workspace "$WORKSPACE" --port 8765 --no-browser
```

```bash
ssh -N -L 127.0.0.1:8765:127.0.0.1:8765 "$CONTROLLER"
```

### 作业与关闭

每个作业保存输入快照、`job.json` 和 `console.log`。Runs 页面显示控制端日志末尾，有独立 GPU 日志时一并显示。控制端没有新日志时，不能据此判断 GPU 进度。Stop 请求中断作业，关闭浏览器标签页不会终止作业。等待清理完成后才能复用资源。

崩溃后，`unknown` 状态会阻止启动新作业。检查目标进程、共享记录及 Sandbox 清理证据，确认外部清理完成后才能点击 **Confirm cleanup**。确认操作只记录人工核验结果，不会向旧记录中的 PID 发送信号。
