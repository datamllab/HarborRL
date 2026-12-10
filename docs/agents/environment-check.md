# Check a deployment before launch

[简体中文](../zh/agents/environment-check.md) · [Guide index](../README.md)

Start by naming the intended acceptance level, the configuration, and the controller, runner and GPU roles. Begin with read-only checks. Ask before writing configuration, installing packages, downloading weights, pulling images, mounting storage or starting services. Never request or expose credentials. Rerun the affected check after each approved change.

## CPU development

Use a Git checkout, Python 3.10+ and uv 0.9+. Preview the locked install with `uv sync --extra dev --dry-run`. Once approved, run the following on the controller. Record `cpu_development` only after the CLI and tests pass.

```bash
uv sync --extra dev
uv run harborrl --help
uv run pytest
```

## Native deployment

Check each path on its owning machine. On the Linux runner verify Python 3.12+, Harbor 0.23.0, task visibility and Docker or the selected Sandbox adapter. On the GPU target check device visibility, model and tokenizer access and backend imports. Install the pinned stack there when required and source its environment in the launch shell.

```bash
bash scripts/bootstrap_backends.sh "$BACKEND_DIR"
. "$BACKEND_DIR/harborrl-backend.env"
```

Verify shared storage at identical paths, SSH access where selected, and name resolution and routing from each caller, including the task container. On the controller resolve the [deployment](../deployment.md) plan.

```bash
uv run harborrl doctor --config "$CONFIG"
uv run harborrl train "$CONFIG" --dry-run
```

Report each role as `ready`, `not_ready` or `unknown`, with the command, exit status, evidence, the reason for deferral and the smallest corrective action. `deployment_preflight` requires all static role checks, doctor and the resolved plan. Live gateway and image checks may remain pending. Start actual training only with consent and reserve `training` for evidence from an actual training run.
