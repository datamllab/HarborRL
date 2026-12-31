# 配置并启动训练

[English](../deployment.md) · [中文手册](README.md)

任务选择和采样参数保存在训练 YAML 中。机器角色、解释器、端口和共享路径参见[部署示例](../../examples/native)。显式指定的部署文件优先于当前目录的 `deployment.yaml`。两者均未提供时，启动器使用本地嵌入模式。

## 两台 GPU 主机同步训练同一模型

在仓库根目录预览 [text_math 双机各 8 卡配置](../../examples/math/train-2x8.yaml)或原生训练示例。下列命令只生成计划，无需 Ray 地址、GPU 或在线服务。

```bash
harborrl train examples/math/train-2x8.yaml --dry-run
harborrl train examples/native/train_qwen_native.yaml --dry-run \
  --set deployment.layout=colocate --set deployment.num_nodes=2 --set deployment.gpus_per_node=8 \
  --set deployment.num_gpus=16 --set deployment.actor_gpus=16 --set deployment.rollout_gpus=16 \
  --set sampling.groups_per_batch=8
```

原生示例使用仓库中的 Linux 任务锁。若本地权限位或路径格式有差异，请用 `--set "tasks.catalog=$catalog"` 指向已核对的[本地任务目录清单](#portable-tasks)。正式训练前替换示例模型路径和原生网关摘要。

训练 schema 2 省略两个拓扑字段时沿用单机行为。显式配置时两个字段都要填正整数，`num_nodes` 支持 1、2 或 4。多机要求 `colocate` 且 `num_gpus = actor_gpus = rollout_gpus = num_nodes × gpus_per_node`。同一作业在同一批卡上交替生成和同步更新模型。每机卡数须能分别被 actor TP 和每个 rollout 引擎的卡数整除。示例传给 Slime 的是 `--actor-num-nodes 2 --num-gpus-per-node 8 --actor-num-gpus-per-node 8 --rollout-num-gpus 16`，每机两个四卡引擎。

- `harbor_job` 与 `text_math` 均可用嵌入模式、本地 GPU 目标和 `embedded` rollout。用相同配置运行 `harborrl doctor` 后，去掉 `--dry-run`，**只在 GPU Head 上执行一次** `harborrl train`。不支持 service、SSH 训练目标、双机 split 或异构 GPU 节点。
- 原生受管 Hub 也可用 `--deployment FILE --submit-hub`，搭配 `http_pull` 和 `hub_pull`。Head 上只安排一个 GPU 拉取端，目标池条目和 `gpu_target.expected_gpus` 都填**本机 8 卡**。Hub 向外部执行器分发 rollout 任务，仍使用训练器的推理池。保留 `HARBORRL_HUB_SERVING_ENDPOINT` 等既有 Hub 设置。其他 GPU 目标用于独立作业。分配完成后由 GPU 拉取端执行实机预检。
- 预先准备作业独占的 Ray 集群。在 Head 作业或 GPU 拉取端的进程环境中设置 `RAY_ADDRESS` 为确切的 GCS `host:port`。不接受 YAML 地址、`auto`、`local` 或 Ray Client URL。两机须具备一致的 Slime、Megatron、Ray、SGLang 和 HarborRL 环境，NCCL 与推理路由互通，代码、模型、输入和输出按相同路径共享。设置 `SLIME_DIR`，单独部署 Megatron 时还需 `MEGATRON_DIR`。此例要求 Head 上的 PyTorch 恰好可见 8 张卡。驱动在 Slime 分配资源前核实所在 Head，要求恰好两台活跃 GPU 主机，卡数和 Ray 加速器标签一致。离线节点和纯 CPU 节点不计。HarborRL 不创建集群，也不负责排除其他作业。
- 若集群启用了 token 认证，在 GPU 作业环境中设置 `RAY_AUTH_MODE=token` 和绝对路径 `HOME`。Ray 自行读取该目录下的默认令牌文件。不要在计划或启动覆盖项中传递认证模式、主目录、令牌值或自定义令牌路径。

## 四机训练和更新验证

[原生四机各 8 卡示例](../../examples/native/train-4x8.yaml)同步训练 3 轮，每轮 4 组，每组 2 条轨迹。32 张卡采用 `colocate`，TP4 限于机内，PP 和 CP 均为 1，DP8，每机两个四卡引擎。启动器拒绝模型预设中冲突的并行参数。原生和 `text_math` 均支持该拓扑。使用嵌入式本地目标，或原生受管 Hub。只运行一个驱动，`expected_gpus` 填本机的 8。

准备与当前目录匹配的任务锁，核对示例路径和摘要。可用下列命令离线预览严格模式。

```bash
harborrl train examples/native/train-4x8.yaml --dry-run \
  --set "tasks.catalog=$catalog" --set training.strict_update_check=true
```

实机启动前，在已分配的 Head 上对同一配置和覆盖项运行 `harborrl doctor`。准备就绪后，训练命令去掉 `--dry-run`。Hub 提交端检查冻结计划，获分配的 GPU 执行器负责实机预检。四机使用已认证的独占 Ray 集群，在 GPU 作业中设置 `RAY_AUTH_MODE=token`、绝对路径 `HOME` 和 `RAY_TMPDIR`。Head 的 `SLIME_HOST_IP` 和 `RAY_ADDRESS` 主机部分均填本机内网 IPv4。每个节点在 Ray 启动前配置自己的接口、Ray 本地目录和 Slime 地址。驱动不会把 Head 的节点设置或认证信息下发给各节点。各机以同一路径共享运行目录。实际连接必须恰有四个不同的活跃节点，包含驱动所在的唯一 Head，加速器标签一致，不接受额外纯 CPU 节点。Slime 路由必须属于已核验成员，端口范围为 1024–65535。四机 Hub 使用实际路由，忽略静态推理端点覆盖。

默认指标模式在 `RUN_DIR` 下写入 `updates/<轮次>/batch.json`、`rank-*.json` 和 `summary.json`，时间线仅记录代表 rank 时也采集各 rank 的更新证据。`varying_groups` 统计实际入选轨迹奖励有差异的组数。非零优势词元来自真实损失和掩码，TP 副本一致后每个 DP 分片只计一次。无法观测的值为 `null`。分别查看梯度范数范围、optimizer 调用及成功次数、连续无信号步数 `no_signal_streak`、覆盖范围和策略版本。仅凭 optimizer 成功或版本推进无法证明参数有效更新。默认不抽样参数，也不额外回读末轮引擎。

- `--set training.final_pool_readback=true` 在末轮同步和 KV 恢复后、引擎销毁前回读一次。查询管理器、成员、健康和版本共用 30 秒 Ray 等待预算。只有全体成员健康、版本一致且比最近一次推理快照更新，才发布到 `policy-pool.json` 及其历史。能够观测到更新器版本时还须与其一致。中间版本不补写。
- `--set training.strict_update_check=true` 自动开启末轮回读，关闭 profiling 时也生效。当前支持每轮一步、PP=CP=1 的同步原生 GRPO，不支持 critic、评估或释放训练 actor。每个 rank 紧贴 `optimizer.step` 前后抽样至多 8192 个本地持有的模型参数元素。`active_changed` 统计同一位置既有非零梯度又发生变化的元素数。只有各轮 rank 和 TP/DP 覆盖完整、版本吻合、训练信号非零、每个 rank 都有交集且末轮回读匹配，最后一轮摘要才会给出 `verified_update=true`。该结论仅覆盖抽样。缺少分片接口、证据不全或出现 `no_signal` 时，严格验证不能通过，进程返回非零。验证不会跳过优化器步骤、检查点或同步。`text_math` 支持默认统计和可选回读。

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

<a id="portable-tasks"></a>

## 在 CPU 上接入自己的任务

以下示例从仓库根目录的 POSIX shell 运行。先激活已安装核心包的环境（用 uv 安装后执行 `. .venv/bin/activate`）。每次输出都用任务目录外的新建本地目录。CPU 流程无需模型、容器、PyTorch 或 Slime。

### 检查、锁定与回放

```bash
work="$(mktemp -d)" || exit 1
mkdir "$work/tasks"
cp -R examples/native/tasks/orders "$work/tasks/orders"
catalog="$work/tasks.jsonl"
harborrl hub inspect --tasks-dir "$work/tasks" --dataset example --revision v1 \
  --run-dir "$work/inspection" --task orders --write-catalog "$catalog"
harborrl run orders --catalog "$catalog" --replay --site local --to bundle --output "$work/bundle"
harborrl bundle verify "$work/bundle" --allow-synthetic
```

`hub inspect` 在本地读取任务，无需连接 Hub。`NEEDS_PROBE` 表示通过静态检查。新建的 `.json` 数组或 `.jsonl` 文件只收录本次检查中符合条件的任务。重复指定 `--task ID` 选择子集，省略时收录全部合格任务。使用固定的源修订版。`--reward-profile FILE` 为所选任务绑定同一份 JSON 配置，例如 `{"key":"accuracy","scale":2,"offset":-1,"raw_range":[0,1]}`。键名须与验证器实际输出一致。

每条锁记录包含唯一的 `id`、`revision`、相对于清单的 `path`、`task_digest` 和 `reward_profile`。摘要涵盖每个文件相对于任务根目录的路径、权限位和内容。迁移到新站点时请保留目录结构和权限。若路径、权限或内容有变，先复核副本，再在新站点用新的输出名重新执行 `hub inspect --write-catalog`。不得关闭校验。

回放校验全部记录，只打开精确匹配 ID 的任务目录。清单和任务须放在本地，避免使用链接。直接传任务目录时使用默认奖励配置。必须显式指定 `--replay`。这个两轮订单查表示例读取 `instruction.md` 和大小受限、含字符串 `target` 的 `table.json`，不会执行任务脚本或启动 Harbor 作业。

保留同一命令，更换 `--site`、`--to` 和新的 `--output` 目录即可切换组合。`--site` 也接受仅含 `mode: local` 或 `mode: hub` 的 YAML 文件。

| 运行位置 | `--to bundle`（默认） | `--to slime` |
| --- | --- | --- |
| `--site local`（默认） | 进程内采集并发布已验证的批次包 | 校验逐轮样本并写出 `slime-summary.json` |
| `--site hub` | 通过回环地址提交、领取、报告，再发布批次包 | 经同一回环流程校验逐轮样本 |

临时 Hub 绑定 `127.0.0.1` 的随机端口，返回时关闭。四种组合都产生 `CONTRACT_READY` 合成证据。Slime 模式只检查样本转换，不启动训练器。训练会拒绝合成证据。

### 离线生成训练输入

把同一清单用于[训练模板](../../examples/native/train_qwen_native.yaml)。仅在这次预览中保留模型和部署占位符。训练路径先检查清单中的**全部**任务目录，再按清单顺序选取 `-task ID` 或 YAML `tasks.ids` 指定的任务。

```bash
harborrl train examples/native/train_qwen_native.yaml --set "tasks.catalog=$catalog" \
  -task orders --dry-run > "$work/plan.json"
python -m harborrl.platform.native_train "$work/plan.json" --materialize-only "$work/inputs"
```

`--materialize-only` 复核已固定的原生计划，在新目录中写出 `config/native_catalog.json` 和 `config/native_tasks.jsonl`。请保留原始文件及其位置。任务或配置变更后，先复核，再重新生成锁和计划。此过程不做在线探测或训练。

### 安装可信的任务锁生成器

先审查[独立提供方包](../../examples/native/provider_package)。安装和显式运行生成器都可能执行代码。获得授权后，激活已安装核心包的隔离环境，在仓库根目录依次执行以下命令。

```bash
uv pip install --no-deps ./examples/native/provider_package
harborrl options providers --json
python - <<'PY'
from harborrl.tasks.external_providers import resolve_provider
print(resolve_provider('orders', 1))
PY
```

CLI、Web 控制台和 `resolve_provider` 只读取安装声明，不导入或运行提供方。`declared` 不代表通过验证或可用于训练。协议 `harborrl.task_providers.v1` 用入口点名称作为提供方 ID，目标为 `module:main`。解析只支持 v1，同一版本内重名或与内置任务提供方同名都会被拒绝。请先移除冲突包或更改入口点名称。

```bash
orders="$(mktemp -d)" || exit 1
cp -R examples/native/tasks/orders "$orders/orders"
harborrl-orders --tasks-dir "$orders/orders" --revision v1 --output "$orders/lock.jsonl"
harborrl run orders --catalog "$orders/lock.jsonl" --replay --output "$orders/bundle"
```

`python -m harborrl_orders_provider` 与 `harborrl-orders` 参数相同。它按默认奖励配置锁定整个集合，以唯一的任务目录名作为 ID，所有任务都须通过静态检查。卸载提供方后，只要任务仍在记录的路径且保持原样，核心包就能继续读取 `.json` 或 `.jsonl` 锁。

### 在独立程序中扩展和读取批次

将[独立适配器](../../examples/native/orders_adapter.py) 复制到任意目录。可用 `--input` 指定 JSON 记录，例如 `{"schema":"orders/v1","order_id":"parcel-7","revision":"v1","status":"packed"}`。省略时使用内置记录。受信任的 Python 程序将其映射为静态任务，调用 `harborrl.tasks.write_catalog`，再按 ID 回放。

```bash
ext="$(mktemp -d)" || exit 1
cp examples/native/orders_adapter.py "$ext/"
(cd "$ext" && python orders_adapter.py --output delivery)
python - "$ext/delivery/bundle" <<'PY'
import sys
from harborrl.export.bundle import read_bundle, verify_receipt
from harborrl.export.validate import validate_batch
batch, groups = read_bundle(sys.argv[1], allow_synthetic=True)
validate_batch(batch)
print(batch.schema_version, len(groups))
print(verify_receipt(sys.argv[1], consumer="orders-reader", allow_synthetic=True))
PY
```

`read_bundle` 检查提交标记、清单及分片，再重建 `TrainingBatch` 和分组的 Native IR v2。`verify_receipt` 只读复验批次包，逐字节比对适配器已生成的回执。回执缺失或有变时校验失败。记录接收可用 `acknowledge_bundle` 或 `harborrl bundle ack "$ext/delivery/bundle" --consumer orders-reader --allow-synthetic`。重复确认返回同一回执。`received` 只确认接收（`training_committed: false`）。

使用真实证据时省略合成授权。调用 `harborrl.portable.collect` 或 `run` 时，可以关闭回放，在受信任的 `collector(locked_task)` 与 `ir_groups` 两者中选一个。两种来源都须提供与任务及奖励摘要匹配的完整 IR 嵌套列表。采集器在调用者进程中运行，自行控制超时。

另可运行 `bash examples/native/cpu_contract_smoke.sh` 检查 Messages/Qwen 工具调用。加 `--checkpoint "$LOCAL_QWEN"` 可用受信任、支持工具调用的 safetensors 权重、分词器、PyTorch 和 Transformers 做离线推理。`python -m examples.native.export_contract` 可单独检查合成导出。

## 为文本建索引并续读

`data index` 按输入顺序将单个 UTF-8 JSONL 或 CSV 文件流式写入分片。自定义字段可用 `--input-column`、`--id-column`、`--target-column` 或 `--split-column` 指定。建索引时答案可选。发布后请保持目录内容不变。

```bash
text="$(mktemp -d)" || exit 1
harborrl data index examples/math/questions.jsonl --source example --license MIT --output "$text/index"
harborrl data sample "$text/index" --limit 1 --json > "$text/page.json"
cursor="$(python -c 'import json, sys; print(json.load(sys.stdin)["cursor"])' < "$text/page.json")"
harborrl data sample "$text/index" --cursor "$cursor" --limit 1 --json
harborrl data sample "$text/index" --limit 2 --for-import > "$text/rows.jsonl"
harborrl data import "$text/rows.jsonl" --source example --license MIT \
  --verifier exact_rational_v1 --output "$text/math"
```

`sample` 会验证访问的每个分片，每次最多读取 100 行（默认 1 行）。处理完当前页再保存 `cursor`，`done` 为真时结束。游标绑定数据集摘要和下一行偏移。不加 `--json` 时，标准输出为 JSONL，游标写到标准错误。最后两条命令从第零行开始，将有答案的样本映射为 `task_id`、`prompt` 和 `reference`。原有数学导入器仍会核对来源、许可证、验证器、跨划分泄漏，以及输入和输出各自的 16 MiB 限制。数学训练使用导出的 `tasks.jsonl`。文本索引不能代替原生任务清单。

<a id="configuration-wizard"></a>

## 用向导生成配置

向导生成配套的训练配置（schema 2）和部署配置（schema 1）。选择模型、任务提供方或智能体框架前，先查看已注册能力。数据集支持状态和本地是否有任务文件是两个独立字段。

```bash
harborrl options deployments --json
harborrl options fields --json
```

[检查并锁定](#portable-tasks)固定修订版的 Harbor 任务。在答案文件中将 `training.tasks.catalog` 设为生成的清单路径。保留检查报告，以便查看无效和不支持的任务。

在 GPU 端准备检查点和参考模型，加载实际使用的分词器，通过 `harborrl.rollout.runtime.tokenizer_fingerprint(tokenizer)` 获取分词器及模板摘要。准备固定版本的智能体配置，以及 Sandbox 所需的镜像绑定。替换[答案模板](../../examples/options)中的所有占位符。

缺少任一指纹、交互配置或指定 `--prepare-model` 时，`init` 会调用目标端 Python 加载本地分词器。请先授权访问目标端，包括配置的 SSH 连接。若需保持离线，可在答案中填好两个摘要，或先用 `--save-draft` 保存草稿，之后用 `--resume DRAFT_JSON` 继续。

```bash
site="$(mktemp -d)" || exit 1
NEW_SITE="$site/configuration"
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
```

预览仅解析计划，不安装后端。`bash scripts/launch_native.sh --config "$CONFIG" --dry-run` 同样离线运行。该脚本按默认规则查找部署配置，预览时若指定 `--backends`，该目录须已有 `harborrl-backend.env`。退出预览模式后，只要传入 `--backends`，即使用脚本的 `--doctor` 也可能安装缺失的后端。

`harborrl doctor --config "$CONFIG" --deployment "$DEPLOYMENT"` 的检查范围取决于部署模式。在嵌入或服务模式下，请先授权对控制端、GPU 端和执行器的在线检查。服务模式需公布各端可达的非回环地址，端口须与配置一致。SSH 目标使用自己的工作副本和解释器。

**Hub 模式的 doctor 仅做离线校验**，检查已固定的计划、部署和原生任务锁，不探测管理器、推理服务或 GPU。领取任务的 GPU 执行器负责在线预检。`--dry-run`（即使同时指定 `--submit-hub`）和 `--materialize-only` 均不提交作业。尚未在相应主机核实的检查项保持 `unknown`。

<a id="hub-training-with-remote-workers"></a>

## 用远程执行器进行 Hub 训练

[CPU 回放](#portable-tasks)使用 `--site hub` 时只在本机回环地址运行，产生合成证据。以下模式使用可信网络中的真实执行器。启动服务、执行任务和提交训练须分别取得授权。每个 rollout 执行器都须设置 `HARBORRL_HUB_ATTEMPT_MIRROR`，指向训练端可见的同一绝对共享路径。从任务环境内部验证网关可达性。默认使用 Docker，[Sandbox](sandbox-rollout.md) 遵循相同约束。

### 仅通过 Hub 派发 rollout

沿用已有的训练器启动方式及其 `RUN_ID` 和 `RUN_DIR`。保持 `HARBORRL_ROLLOUT_SERVICE_URL` 未设置。提供 `HARBORRL_HUB_URL`、`HARBORRL_HUB_TOKEN_FILE`、`HARBORRL_HUB_SERVING_ENDPOINT`（训练器使用的推理服务池）、`HARBORRL_HUB_HF_CKPT`（执行器可读）、`HARBORRL_HUB_TOKENIZER_DIGEST` 和 `HARBORRL_HUB_TEMPLATE_DIGEST`。本地启动及使用 Ray 时，导出 `HARBORRL_HUB_ENV_FILE`，指向含这些设置的共享 JSON 对象。训练进程的环境变量优先。

只有这种模式允许在训练端使用 `HARBORRL_HUB_TASK_PATH_MAP`（多个 `shared_path=worker_path` 用逗号分隔）。`HARBORRL_HUB_MAX_OUTPUT_TOKENS` 和 `HARBORRL_HUB_MAX_CONTEXT` 默认分别为 8192 和 32768。此方式只派发尝试，不提交整个训练计划。

### 提交完整的原生训练计划

管理器和客户端须可信且使用同一版本的 HarborRL。将 `CONFIG` 和 `DEPLOYMENT` 分别设为已审核的训练文件与部署文件。保留部署 schema 1 的各节，提交前核对以下设置。

- **训练**要求 `execution.backend: harbor_job` 和 `gateway.audited_raw_logprobs: true`。若在 GPU 节点本地探测 Harbor，请设置 `harbor.runner_transport: local`、`harbor.workers: []`，并提供有效的 `harbor.python`。
- 设置 `manager.mode: hub`。为 `manager.hub_url` 指定可达的非回环 HTTP(S) 源地址，端口与 `manager.hub_port` 匹配，且与控制端口、网关端口各不相同。通过 `manager.run_token_file` 和各拉取器的 `--token-file` 提供同一私密令牌（非空可打印 ASCII，文件 POSIX 权限 `0600`）。令牌内容不得写入命令行、YAML 或 JSON。使用受保护的直连网络，客户端不跟随重定向。
- **调度**要求 `rollout.provider: hub_pull`、`rollout.workers: []`、`gpu_target.transport: http_pull` 和 `gpu_target.ssh: null`。不配置 `gpu_target.provision`、`manager.gateway_shards` 或 `manager.gateway_hosts`。`manager.gpu_pool` 中对应成员的 `id`、`transport`、`source_dir`、`train_python`、`expected_gpus`、`environment_file` 须与目标一致。将该成员的 `pull_url` 设为 `manager.hub_url`。
- **存储**要求 `storage.mode: shared_fs`，且 `manager_writable`、`gpu_writable`、`worker_writable` 均为真。持久化的 `storage.run_root` 须与 `output.root` 相同。提交端和 GPU 节点须在 `gpu_target.source_dir` 挂载同一份可信检出。各读取端以相同绝对路径访问部署文件、清单、任务和智能体配置。GPU 解释器须与 `gpu_target.train_python` 一致。
- **推理服务**在四机时使用已核验的 Slime 路由。单机和双机要求在提交端和 GPU 执行器显式指定 `HARBORRL_HUB_SERVING_ENDPOINT`。两端使用同一可达的非回环推理池 HTTP(S) 源地址，不含路径或凭据。可用环境变量或 `gpu_target.environment_file` 指向的共享 JSON 对象设置，未指定该文件时使用 `HARBORRL_HUB_ENV_FILE`。受管启动器从计划确定 Hub URL、令牌路径、模型、摘要及采样上限。

将 `RUN_ID`、`RUN_NAME`、`RUN_DIR` 和 `HARBORRL_HUB_RUN_ID` 留给管理器设置。环境变量和 JSON 中均不得设置 `HARBORRL_ROLLOUT_SERVICE_URL`、`HARBORRL_HUB_TASK_PATH_MAP` 或明文 `HARBORRL_HUB_TOKEN`。若设置 `HARBORRL_ROLLOUT_MODE`，其值必须为 `hub`。设置冲突、锁变化或未指定提交参数时，受管训练会拒绝启动，不会隐式回退到本机训练。

授权后，用 `python -m harborrl.deployment.hub_server "$DEPLOYMENT"` 启动一个管理器，并按下文启动 rollout 拉取器。在 GPU 节点上，将 `HUB_URL`、`HUB_TOKEN_FILE` 和 `GPU_ID` 分别设为 `manager.hub_url`、`manager.run_token_file` 和 `gpu_target.id`。启动拉取器时还须用 **`--deployment FILE`** 指定同一份可信部署文件。

```bash
gpu_work="$(mktemp -d)" || exit 1
python -m harborrl.deployment.hub_client --node-type gpu --deployment "$DEPLOYMENT" \
  --hub-url "$HUB_URL" --token-file "$HUB_TOKEN_FILE" --node-id "$GPU_ID" --working-dir "$gpu_work"
```

**确已授权真实训练后**，在提交端执行一次以下命令。`--submit-hub` 只适用于 `train`，必须显式指定 Hub 的 `--deployment FILE`。`doctor`、默认部署文件和环境变量均不能代替提交授权。

```bash
harborrl train "$CONFIG" --deployment "$DEPLOYMENT" --submit-hub
```

客户端先用 `GET /hub/status` 核对管理器、协议、令牌要求和 GPU，再发送一次 `POST /hub/runs`。`submitted` 只表示已受理。请保存 `run_id` 和 `status_url`。回执丢失或结果不明时，先与管理器对账，切勿盲目重发。

### 执行已领取的 GPU 作业

GPU 拉取器在内部调用 `--hub-worker`，复核计划和部署，在预检前和启动前分别核实任务仍归自己执行，然后在本机 `storage.run_root/training/<run_id>` 下执行一次训练。若运行目录已存在则拒绝执行，也不会再次提交计划。不要手动调用执行器角色，也不要在任务中另行指定命令或环境。

### 调整 rollout 请求

三项都留空即可自动启用协商。rollout 执行器和训练端在首次需要时请求 `GET /hub/rollout_tasks/capabilities`，分别根据 `max_wait_s` 和 `max_batch_size` 确定等待和批量上限。缺少哪项能力就只关闭对应的自动功能，返回 HTTP 404、405、501 时两项都关闭。认证或网络错误会报错。提交结果不明时切勿重发。

| 控制项 | 自动行为 | 关闭方式 |
| --- | --- | --- |
| rollout 执行器 `--pull-wait-s` | 最多等待 3 秒，任务入队即唤醒。快速空响应仍会触发退避。 | `--pull-wait-s 0` |
| 训练端 `HARBORRL_HUB_STATUS_WAIT_S` | 最多等待 3 秒，任一待处理尝试结束即唤醒。响应不含 `long_poll` 时恢复普通轮询。 | `HARBORRL_HUB_STATUS_WAIT_S=0` |
| 训练端 `HARBORRL_HUB_SUBMIT_BATCH_SIZE` | 每次最多提交 8 个尝试，遵守服务端上限。尾批不足时立即提交。 | `HARBORRL_HUB_SUBMIT_BATCH_SIZE=1` |

三项可独立设置。训练进程的环境变量优先于共享 JSON 文件，文件中的数字 `0` 和 `1` 也是显式设置。手动指定的等待时间上限为 20 秒，同时受请求超时和剩余 rollout 时限约束。管理器等待名额耗尽时可立即响应。批量大小取值 1–64，受服务端声明的上限约束。三项都显式关闭时跳过协商。

### 取消和恢复受管运行

使用管理器返回的 `run_id`，由客户端从配置的令牌文件读取 `X-Api-Key` 进行认证。通过 `GET /hub/runs/{run_id}` 查询。获准后可用 `DELETE /hub/runs/{run_id}` 取消，再查询 `cancelled` 和 `unconfirmed_tasks`。取消会阻止新提交和排队任务继续派发。已领取的 GPU 资源仍被占用，直到所属执行器报告。迟到的报告不能将已取消任务改为成功。

如需协作中断在途尝试，在带 `--profile` 的 `--node-type rollout` 拉取器上添加 `--watch-cancel`。该功能默认关闭，支持单槽和多槽。只有匹配当前执行器、尚未上报的尝试被取消时才会发出中断信号。无法保证强制终止远程进程。即使已上报，复用资源前仍须在所属主机核实进程、容器、外部清理情况和标有 `cleanup_required` 的任务。

**每个运行根目录仅使用一个管理器**。同时保留 `hub-events.jsonl` 和 `hub-rollout-reports.jsonl`。用原目录重启可恢复身份、取消记录和已报告的结果。未完成工作会标为 `unknown`，不会自动重新排队。通过 `POST /hub/rollout_tasks/status` 发送 `{"task_ids":["..."]}` 查询原任务 ID，向原执行器核实未确认的报告。日志损坏时停止操作，保留证据，确认清理后另起新运行。

### 同一策略版本内的尝试调度

若要让首次导入 Transformers 与训练端模型启动重叠，请提前启动每个常驻的 `python -m harborrl.deployment.hub_client --node-type rollout` 进程，在原有参数（含 `--profile`）上加 `--prewarm-transformers`。预热默认关闭。每个进程在轮询前导入一次 `AutoTokenizer`，期间不领取任务、不加载模型。`prewarm_transformers` 日志记录进程号、状态和耗时（秒）。导入失败后仍会轮询。每次实时请求仍按原流程导入、加载并校验各自的分词器。

训练仍严格同步。先完成整批 rollout，再更新权重。`deployment.layout: split` 分开分配训练和推理 GPU。多槽执行器可以在同一权重版本内重叠执行推理、工具调用和验证。两者都不会开启跨版本并行训推。

训练端核验摘要、槽位身份、就绪状态和策略版本。Hub 固定使用 temperature 和 top-p 为 1、top-k 为 -1，并沿用请求的停止序列。即使 Slime 响应长度不同，采样摘要仍采用网关的输出上限。

使用多槽 Sandbox 执行器时，在训练 YAML 设置 `harbor.environment.runtime: sandbox` 和 `harbor.environment.config`。所有执行器使用同一份受信 Sandbox 配置。下面的命令在启动拉取进程前将配置解析为 JSON。部署路径使用绝对路径，包括受限凭据文件的路径。JSON 中不得写入凭据内容。

```bash
export HARBORRL_HUB_ATTEMPT_MIRROR="$SHARED_ATTEMPTS"
export HARBORRL_SANDBOX_ADMISSION_DIR="$LOCAL_POOL"
HARBORRL_NATIVE_SANDBOX=$(python -c 'import json, sys
from harborrl.rollout.harbor_job.sandbox_config import load_sandbox
print(json.dumps(load_sandbox(sys.argv[1])))' "$SANDBOX_CONFIG") || exit 1
export HARBORRL_NATIVE_SANDBOX
python -m harborrl.deployment.hub_client --node-type rollout \
  --hub-url "$HUB_URL" --token-file "$HUB_TOKEN_FILE" --node-id "$WORKER_ID" \
  --profile "$PROFILE_JSON" --runner-python "$RUNNER_PYTHON" \
  --gateway-host "$WORKER_HOST" --working-dir "$LOCAL_WORK" --log-dir "$LOCAL_LOGS" \
  --rollout-slots 4 --max-inflight-inference 2 --prewarm-transformers --watch-cancel
```

每个启动器使用唯一的执行器 ID。`--gateway-host` 填写沙箱可访问的执行器主机地址，须允许访问动态绑定的网关端口。每个槽位有独立进程、工作目录和日志。父进程为每个就绪槽位拉取一次尝试，回报后立即补位，无须等待其他槽位。若回执丢失，重发前先核对 Hub 状态。

| 配置项 | 范围与默认值 |
| --- | --- |
| `--rollout-slots` | `1`（默认，进程内执行）、`2`、`4` 或 `8`。两个并发参数均要求 `--node-type rollout` 和 `--profile`。 |
| `--max-inflight-inference` | `1` 至 `32767`，限制**同一启动器**内并发生成调用数。多槽默认等于槽数，单槽默认不额外限流。计数请求和工具调用不占用许可。多个启动器的上限需合并规划。 |
| `max_live_instances` | Sandbox 配置中的正整数，池内总上限默认 `2`。每个镜像还须设置正整数 `bindings[].max_live_instances`。两项上限同时生效。 |
| `startup_concurrency` | 正整数，默认 `1`。匹配租约的就绪记录释放启动名额。存活名额一直保留到回收核验完成。 |

**锁目录须位于本机。** 共享容量的所有拉取进程须在同一 Linux 主机上使用同一个规范绝对目录，归执行器账户所有，权限为 `0700`，支持本地 `flock` 且可访问 `/proc`。使用持久化本地存储，与共享 IR 镜像和各槽工作目录分开。该池无法跨主机协调。设置锁目录后，单槽执行器也会启用受信部署校验。多槽 Sandbox 请求必须配置该目录。请求携带的沙箱设置须与执行器 JSON 原文解析结果或规范化结果一致。任务字段无法选择目录或提高限额。普通 Docker 执行器不设置这两个 Sandbox 环境变量。

收到中断或槽位故障后，父进程停止补位，等待在途任务结束，超出等待时限后终止剩余进程。检查槽位日志、Hub 任务状态及[回收证据](sandbox-rollout.md#runtime-recovery)。持有租约的进程死亡或分配状态未核实，可能阻塞整个池。重启时保留尝试目录、租约和已锁定的运行时摘要，在所属主机核实回收后再恢复。仅有删除回执不足以释放名额。不得更换目录绕过未清租约。变更部署前须停止所有拉取进程并确认回收完成。

### Native Dynamic Sampling（原生动态采样）

原生中心化 GRPO 使用 Hub 派发时，可在训练 YAML 现有的 `sampling` 节加入 `dynamic_sampling_max_extra_groups: 3`。启动器通过 `HARBORRL_NATIVE_DYNAMIC_SAMPLING_MAX_EXTRA_GROUPS` 传递该非负整数。省略或设为 `0` 时保留原批次，包括组内奖励相同的组。正预算仅支持默认奖励配置（键 `reward`、缩放 `1`、偏移 `0`、范围 `[0, 1]`）。RolloutService、嵌入式派发和文本数学路径保持关闭。使用 Hub 时取消设置 `HARBORRL_ROLLOUT_SERVICE_URL`。

设 `B = groups_per_batch`、`S = group_size`、额外组预算为 `E`。训练端一次预取并消耗前 `min(B + E, floor(A / S))` 组候选，未派发的候选也计入消耗。`A` 是训练端 `HARBORRL_NATIVE_GENERATION_POLICY` JSON 中的 `max_attempts_per_rollout`，默认每代 `32` 次。Hub 每个样本槽位派发一次尝试。若 `A < B × S`，批次无法启动。提高 `sampling.max_attempts` 不会增加此预算。

首轮派发 `B` 组。逐条校验轨迹后，按候选顺序保留导出训练奖励至少有两个不同值的完整组。后续每轮只派缺额。例如 `B=2`、`S=2`、`E=3`、`A=9` 时预取消耗四组。首轮有一组奖励相同且补采组达标时，实际只执行三组。证据无效、执行器报错或策略版本变化都会使本轮失败。预算耗尽即终止，不导出残批，也不回填已过滤组。

写入代际日志的 Hub rollout 在派发前锁定服务池，入选前复核实时服务池与已发布版本。在 `RUN_DIR/rollout-generations/rollout-<id>/` 下检查 `inputs.json`、`generation-*/dynamic-sampling.json`（启用时）和 `selected.json`。只有完整入选的批次才能继续。恢复时保留失败记录，使用新运行。

## 服务关闭与恢复

GPU 端运行一个 Slime 作业。RolloutService 通过 HTTP 传递路径和摘要，轨迹保存在共享存储中。提交超时后轮询原组。重启后，已完成组返回持久化结果。状态未知的组会阻止继续接纳任务。核实资源清理，保留记录，并用新运行继续。关闭服务时，既要排空生成请求，也要等待执行器完成清理。参见[运行恢复](sandbox-rollout.md#runtime-recovery)。

## 提交和恢复检查点

对于普通的**未绑定**检查点，将 `training.resume` 指向上次保存的检查点根目录，其中包含 `latest_checkpointed_iteration.txt` 和 `iter_<step>` 目录。原生启动器保存到 `$CKPT_ROOT/$RUN_ID`。下次作业使用新的运行目录。`training.max_ckpt_keep` 默认为 2。

可信写端须记录计划写出的完整文件集合，并在写入时记录每个文件的实际字节数和 SHA-256。必须包括 `.metadata`、`common.pt`、`metadata.json`（后端为 `torch_dist`）以及所有顶层 `.distcp` 分片。下方 JSON 展示单分片格式，字节数和摘要均须替换为写端记录。`step` 是非负整数，`bytes` 为正整数，摘要为 64 位小写十六进制字符串。不得扫描落盘目录来推断文件集合是否完整。

```json
{
  "step": 7,
  "files": {
    ".metadata": {"bytes": 123, "sha256": "<writer digest>"},
    "common.pt": {"bytes": 456, "sha256": "<writer digest>"},
    "metadata.json": {"bytes": 78, "sha256": "<writer digest>"},
    "__0_0.distcp": {"bytes": 900, "sha256": "<writer digest>"}
  }
}
```

两种保存方式都须在**全部 rank 完成后、更新迭代指针之前**提交。仅在提交成功后更新指针。对于未绑定检查点，由写端用自己的清单文件执行一次提交。

```bash
python -m harborrl.platform.checkpoint_guard commit \
  --checkpoint-root "$CKPT_ROOT/$RUN_ID" --manifest "$WRITER_JSON"
```

Python 写端也可直接调用 `harborrl.platform.checkpoint_guard.commit_checkpoint(root, step, expected_files=manifest["files"])`。仅允许可信写端写入 `.harborrl-commits`。清单和标记可以检测损坏，无法认证写端身份。未接入该接口的 Slime 写端**不会自动生成证明**。

旧检查点可能出现在 `complete_checkpoints(root)` 中并标为 `verified=False`。它们受自动清理保护，不能用于受保护的恢复。指针所指的最新检查点若缺少有效证明，会阻止自动清理和恢复，不会回退到更早的迭代。请在 `retention.jsonl` 中查看 `retention_blocked`。只能用可信写端的原始记录为尚未提交的存档补交证明，或重新保存可验证的检查点。旧文件应保留至单独核实完毕。

### 将检查点绑定到已消费的数据

需要绑定时，只用下方 Python 接口提交。传入已建索引的数据集目录和已确认接收的真实批次包目录。绑定拒绝合成回放。接收回执不能证明训练已消费批次。

保存和恢复时，都须从可信训练后端独立持久化的提交记录取得 `BackendCommit` 全部九个字段，包括 `step`、`trainer_id`、`commit_id`、`consumption_id`、`status`（必须为 `committed`）、`bundle_id`、`consumer`、`dataset_digest` 和 `cursor`。后端确认的规范下一行游标（`DATASET_DIGEST:OFFSET`）必须与保存位置的 `reader.cursor` 精确一致。不得事后从回执、检查点或读取器补齐缺失字段。

```python
from harborrl.platform.checkpoint_binding import BackendCommit
from harborrl.platform.checkpoint_guard import commit_checkpoint, restore_checkpoint


def save_bound(root, manifest, dataset, reader, bundle, backend_record):
    return commit_checkpoint(
        root, manifest["step"], expected_files=manifest["files"],
        dataset=dataset, cursor=reader.cursor, bundle=bundle,
        backend_commit=BackendCommit(**backend_record),
    )


def resume_bound(root, dataset, bundle, backend_record):
    return restore_checkpoint(
        root, dataset=dataset, bundle=bundle, backend_commit=BackendCommit(**backend_record),
    )
```

调用 `save_bound` 时传入写端清单，以及定位到下一条未消费记录的 `ShardReader`。两次调用都会验证检查点文件、批次包、已有回执和后端记录，并**按顺序流式复验全部数据行**，包括已跳过的分片。游标在末尾时也做全量复验。

`restore_checkpoint` 只读核验迭代指针所指的检查点，返回含 `step`、`path` 和已定位的 `reader` 的字典。权重须由后端自行加载。普通 `training.resume` 和 `--resume-root` 无法恢复绑定检查点。`commit` 命令不能发布绑定，自动淘汰遇到绑定时会停止。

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
