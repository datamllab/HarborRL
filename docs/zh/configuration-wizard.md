# 生成训练配置

[English](../configuration-wizard.md) · [中文手册](README.md)

离线向导生成配套的训练配置（schema 2）和部署配置（schema 1）。选择模型、任务提供方或智能体框架前，先查看已注册能力。数据集支持状态和本地是否有任务文件是两个独立字段。

```bash
harborrl options deployments --json
harborrl options fields --json
```

## 准备输入

使用 `harborrl hub inspect --tasks-dir "$TASKS" --dataset "$DATASET" --revision "$REVISION" --run-dir "$INSPECTION"` 检查固定修订版的 Harbor 任务。从符合条件的 `NEEDS_PROBE` 记录构建[任务清单](../../examples/native/catalog.jsonl)，填写稳定的 `id`、`revision`、检查所得的 `path` 和 `task_digest`，以及验证器的 `reward_profile`。保留无效和不支持状态。

在 GPU 端准备检查点和参考模型，加载实际使用的分词器，通过 `harborrl.rollout.runtime.tokenizer_fingerprint(tokenizer)` 获取分词器及模板摘要。准备固定版本的智能体配置，以及 Sandbox 所需的镜像绑定。替换[答案模板](../../examples/options)中的所有占位符。

## 生成与校验

```bash
harborrl init --answers "$ANSWERS" --out-dir "$NEW_SITE"
harborrl validate "$NEW_SITE/config.yaml" --deployment "$NEW_SITE/deployment.yaml" --check-files --json
```

交互预览时可省略 `--answers`。非交互模式需要完整答案和新的输出目录。父目录必须已存在，训练覆盖项中的相对路径以最终配置所在目录为准。生成的配置包含 `config.yaml`、`deployment.yaml`，以及记录摘要和待查项的 `setup-manifest.json`。基本校验检查字段和跨文件一致性。加上 `--check-files` 会在控制端检查本地引用。远端路径、网络连通性及 GPU 容量仍须按[环境检查指南](agents/environment-check.md)核实。
