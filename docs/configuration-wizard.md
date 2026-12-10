# Build a training configuration

[简体中文](zh/configuration-wizard.md) · [Guide index](README.md)

The offline wizard pairs training schema 2 with deployment schema 1. Browse registered capabilities before choosing a model, task provider or harness. Dataset support and the presence of local task files are separate catalog fields.

```bash
harborrl options deployments --json
harborrl options fields --json
```

## Prepare inputs

Inspect pinned Harbor tasks with `harborrl hub inspect --tasks-dir "$TASKS" --dataset "$DATASET" --revision "$REVISION" --run-dir "$INSPECTION"`. Use eligible `NEEDS_PROBE` records to build a [catalog](../examples/native/catalog.jsonl) with a stable `id`, `revision`, computed `path` and `task_digest`, and the verifier's `reward_profile`. Preserve invalid and unsupported statuses.

Stage the checkpoint and reference on the GPU target. Load the actual tokenizer there and call `harborrl.rollout.runtime.tokenizer_fingerprint(tokenizer)` for the tokenizer and template digests. Prepare the pinned harness profile and any Sandbox image bindings. Replace all placeholder values in the [answer templates](../examples/options).

## Generate and validate

```bash
harborrl init --answers "$ANSWERS" --out-dir "$NEW_SITE"
harborrl validate "$NEW_SITE/config.yaml" --deployment "$NEW_SITE/deployment.yaml" --check-files --json
```

Omit `--answers` for an interactive preview. Noninteractive use requires complete answers and a fresh output directory. The parent directory must already exist. Paths in training overrides resolve beside the final config. The bundle includes `config.yaml`, `deployment.yaml` and `setup-manifest.json` with digests and deferred checks. Basic validation checks schema and cross-file consistency. `--check-files` inspects local references on the controller. Remote paths, connectivity and GPU capacity still require the [environment checks](agents/environment-check.md).
