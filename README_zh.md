<p align="center">
  <img src="assets/HarborRL-title.jpg" alt="HarborRL" width=800>
</p>

<p align="center">
  <strong>HarborRL：面向所有人的轻量级智能体强化学习框架</strong>
</p>

<p align="center">
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/version-0.1.0-blue.svg" alt="Version"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python 3.10+"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg" alt="PyTorch 2.4+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="MIT License"></a>
  <a href="https://datamllab.github.io/HarborRL/"><img src="https://img.shields.io/badge/Documentation-526CFE?logo=materialformkdocs&amp;logoColor=white" alt="在线文档"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · 简体中文
</p>

---

HarborRL 让你接入自己的任务，切换 rollout 的运行位置，并从独立的 Python 程序读取经过验证的轨迹批次。

## 在 CPU 上回放外部任务

完成[安装](#安装)后，在仓库根目录的 POSIX shell 中运行以下命令。它会把 [orders](examples/native/tasks/orders) 复制到仓库外，回放一次只读查表，再用新进程打开批次包。

```bash
work="$(mktemp -d)" || exit 1
cp -R examples/native/tasks/orders "$work/orders"
uv run harborrl run "$work/orders" --replay --output "$work/bundle"
uv run harborrl bundle verify "$work/bundle" --allow-synthetic
uv run python - "$work/bundle" <<'PY'
import sys
from harborrl.export.bundle import read_bundle
batch, _ = read_bundle(sys.argv[1], allow_synthetic=True)
print(batch.schema_version, [t.reward for t in batch.groups[0].trajectories])
PY
```

`CONTRACT_READY` 仅代表合成证据通过契约检查。回放不会执行任务脚本、调用模型或启动训练。下一步见[任务锁、部署选项和独立适配器](docs/zh/deployment.md#portable-tasks)。

## News

- **2026-12-31** 确定 V2 稳定基线：多机 GPU 拓扑校验、严格更新证据、受控同步 rollout 供给、详细 rollout 活动 profiling。
- **2026-12-10** 增加详细profiling定位等待时间。原生 claude rollout 不记录金额，避免查询超时。
- **2026-12-07** 新增[持续 profiling 能力](docs/profiling-completeness.md)：训练与 rollout 全链路结构化事件、实时 per-rollout 汇总、资源采样，以及可选的 PyTorch/SGLang trace 与内存快照，可通过训练配置直接开启。
- **2026-11-24** 打通 [Hub 训练闭环](docs/deployment.md#hub-training-with-remote-workers)，支持远程 Docker 与 OpenSandbox worker、轨迹完整性校验，并通过真实 GPU 训练链路验证。
- **2026-11-24** 完善 [rollout 异常恢复与资源清理](docs/sandbox-rollout.md)，新增 checkpoint 空间检查、保留策略及恢复后续训支持。
- **2026-11-12** 更新[在线文档](https://datamllab.github.io/HarborRL/)，涵盖安装、配置、训练与部署指南、教程及 API 参考。
- **2026-11-12** 新增网关弹性扩展：静态路由、弹性自动扩容（多机优先）与自动缩容。
- **2026-11-12** 新增 Hub 部署模式：适配单向网络集群，节点经 HTTP 拉取任务，无需跨机 SSH。
- **2026-11-12** 统一接入多种算法，使用数学任务训练验证。
- **2026-11-12** 优化配置向导、Web 控制台与 Sandbox 执行的审计清理。
- **2026-10-26** 新增[离线配置向导](docs/configuration-wizard.md)和[本地 Web 控制台](docs/web-console.md)，支持配置、校验、dry-run、训练启动和日志查看。
- **2026-10-26** 新增 [controller/GPU 部署配置](docs/deployment.md)、可选的 [OpenSandbox 执行能力](docs/sandbox-rollout.md)，以及按需启用的[训练与推理一致性检查](docs/train-inference-consistency.md)。
- **2026-10-12** 📣📣📣 HarborRL released

## 项目介绍

HarborRL 是一个轻量级框架，用于在可验证、可沙箱隔离的任务上训练会使用工具的智能体。它把模型服务、轨迹生成、工具执行、验证器奖励和策略更新组成一条可复现流水线。

HarborRL 按 **Models × Algorithms × Tasks × Harnesses (MATH)** 四个维度组织训练。Harbor 生态涵盖 **200+** 个任务和 **40+** 个 harness，这些数字不代表所有训练组合都已验证。

- [原生注册表](harborrl/math_registry.py)目前包含 Qwen（`qwen`）、GRPO（`grpo`）、任务提供方 `native_harbor` 和 `harbor_jsonl`，以及 Claude Code（`claude_code`）。
- 原生 GRPO 每个 rollout batch 更新一次，包含 `sampling.groups_per_batch × sampling.group_size` 条轨迹。同一轨迹的所有轮次共用一个 Slime rollout ID。损失先对每条轨迹的响应 token 求平均，再对组内轨迹求平均，最后对批内各组求平均。
- 数学任务使用独立的 [`text_math` 配置](examples/math/train.yaml)。示例默认使用 GRPO，切换到 DAPO 或 OPD 需补充对应的算法配置。

## 快速开始

[中文手册](docs/zh/README.md)按配置、运行与诊断组织。

默认 CPU 安装不需要 Sandbox SDK 或集群账号。
controller 与 GPU 的部署方式见[部署指南](docs/zh/deployment.md)，可选的标准 OpenSandbox 执行方式见[Sandbox rollout 指南](docs/zh/sandbox-rollout.md)。
独立安装的 [H-cluster 实践包](practices/h_cluster/README.md)提供 Brainbox 部署与受限网络中继示例。

### 安装

使用 Python 3.10 或更新版本。Python 依赖、开发依赖和 `harborrl` 命令由 [pyproject.toml](pyproject.toml) 与 [uv.lock](uv.lock) 锁定。CPU 开发环境不需要 CUDA、Docker、模型权重、Slime、Megatron-LM 或 SGLang。

安装 [uv](https://docs.astral.sh/uv/) 0.9 或更新版本，然后同步锁定的 CPU 开发环境：

```bash
uv sync --extra dev
```

预期结果：uv 读取 `uv.lock`，创建 `.venv/`，并安装 HarborRL、`pytest` 和 `ruff`。该命令不会安装 CUDA kernel、Docker、模型权重、Slime、Megatron-LM 或 SGLang。

通过锁定环境运行命令：

```bash
uv run harborrl --help
uv run pytest
```

`uv run` 可直接执行已安装的入口，无需手动激活虚拟环境。可选依赖 `prm` 与 `distill` 或 `sandbox` 需要分环境安装。

### 在 CPU 上体验数学任务

在 Linux 源码根目录运行以下命令，依次导入[两道题](examples/math/questions.jsonl)、检查[样例回答](examples/math/reward_trials.jsonl)的奖励、预览训练计划。全程无需模型权重或 GPU。

```bash
work="$(mktemp -d)" || exit 1
DATA="$work/data"
uv run harborrl data import examples/math/questions.jsonl --output "$DATA" \
  --source "HarborRL arithmetic demo" --license MIT --verifier exact_rational_v1
uv run harborrl reward test --dataset "$DATA" --samples examples/math/reward_trials.jsonl
uv run harborrl train examples/math/train.yaml --set "tasks.path=$DATA/tasks.jsonl" --dry-run
```

第一题 `2 + 6 = 8` 中，`7`、`6`、`5` 各得 −1 分，无法解析的 `?` 得 0 分。全组无人答对，但 `?` 的得分比组内平均分高 0.75，因而获得正优势并触发告警。可对照第二题 `9 − 4` 中一对一错的回答。`--dry-run` 仅检查配置并打印训练计划，不执行真实训练或权重更新。

- 导入时须指定尚不存在的输出目录、数据来源 `--source` 和许可证 `--license`，导入后生成 `tasks.jsonl` 和 `manifest.json`。自动识别题目列 `question` 或 `prompt`、答案列 `answer` 或 `reference`。列名不同或有歧义时，用 `--prompt-column` 和 `--answer-column` 指定。
- 默认支持 JSONL 和 JSON 数组。选装 `pyarrow` 后可读取本地 Hugging Face `save_to_disk` 目录和 Parquet 文件。输入总量和生成的 `tasks.jsonl` 各限 16 MiB，每道题的提示最多 8192 个字符。
- `reward test --reward-fn MODULE:FUNCTION` 会执行本地 Python 代码，只应使用受信任的函数。自定义奖励仅用于诊断，不改变训练奖励。

### 原生训练栈

如需原生训练，请把固定版本的 native 训练栈安装到可写位置：

```bash
bash scripts/bootstrap_backends.sh "$BACKEND_DIR"
. "$BACKEND_DIR/harborrl-backend.env"
```

### 训练

先准备原生训练 YAML，将 `CONFIG` 设为其路径。四维简写用于覆盖已有配置。省略 `--config` 时，当前目录必须有 `config.yaml`。

```bash
# 覆盖四个训练维度。锁定的任务目录中须有 terminal-bench 这个 ID。
uv run harborrl train --config "$CONFIG" -model qwen3-8B -harness claude-code -task terminal-bench -alg grpo

# 加载完整且可复现的训练配置。
uv run harborrl train "$CONFIG"
```

用下列命令离线预览。去掉 `--dry-run` 可能会安装缺失的后端并启动训练，请先取得授权。

```bash
bash scripts/launch_native.sh --config "$CONFIG" --backends "$BACKEND_DIR" --dry-run
```

YAML 文件还会固定 checkpoint、worker、serving 设置、GPU 拓扑、采样限制和输出位置。可以从[示例配置](examples/native/train_qwen_native.yaml)开始，并把站点专属文件保存在仓库外。

## 操作演示

下面两段 25 秒动画分别通过 CLI 和 Web 控制台展示同一个 CPU Hello World 示例：运行任务、查看验证器奖励，并找到导出的 GRPO batch。示例使用脚本化任务执行和预设 token，不执行模型推理或 GPU 训练。

### 命令行

完成[安装](#安装)后运行：

```bash
work="$(mktemp -d)" || exit 1
uv run harborrl hello --out-dir "$work/hello"
```

![HarborRL CLI 演示：运行 Hello World、查看奖励 0 和 1，并列出导出文件](assets/demos/harborrl-cli-zh.gif)

### Web 控制台

启动本地控制台，点击 **Run Hello World**，即可查看运行状态、日志和产物目录：

```bash
uv run harborrl web
```

![HarborRL Web 演示：运行 Hello World，查看成功状态、验证器奖励及产物目录](assets/demos/harborrl-web-zh.gif)

## AI 辅助配置

使用 `harborrl options` 离线浏览能力，`harborrl init` 交互式或答案文件配置，`harborrl web` 打开本地控制台。完整工作流（含 AI 代理部署）见[配置指南](docs/zh/deployment.md#configuration-wizard)。


## 任务配置

训练使用单个 YAML 文件。可参照[原生训练配置示例](examples/native/train_qwen_native.yaml)，并按[配置向导](docs/zh/deployment.md#configuration-wizard)准备任务目录与摘要。


## License

HarborRL 使用 MIT 许可证发布。

## Citation

如果你在研究中使用 HarborRL，请引用我们的技术报告：
```

```

## 致谢

感谢 [Slime](https://github.com/THUDM/slime) 和 [Harbor](https://github.com/harbor-framework/harbor) 为训练与任务执行构建的基础设施。
