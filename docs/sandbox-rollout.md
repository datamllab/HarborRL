# Run tasks in OpenSandbox

[简体中文](zh/sandbox-rollout.md) · [Guide index](README.md)

## Standard OpenSandbox

Docker is the default. To select OpenSandbox, install `pip install -e '.[sandbox]'` on a Linux runner with Python 3.12+ and Harbor 0.23.0. Start from the [Sandbox configuration](../examples/native/sandbox.yaml). Supply the service origin without `/v1`, a restricted credential file and exact image bindings. Keep inline secrets out of adapter options. Only trusted configuration may select an adapter.

Set `harbor.environment.runtime: sandbox` and `harbor.environment.config` in training YAML. For service placement set `rollout.provider: sandbox`. Local transport requires an empty worker list. SSH transport requires explicit workers, the adapter on each runner and identical shared paths. For Dockerfile tasks bind the original built image to `task_digests`. These digests cover task bytes and modes. A changed task cannot fall back to a name match.

## Agent installation and admission

Normal setup can require network access. To use a pinned Claude executable, configure `installation` with `mode: offline_binary`, `version`, `binary` and `sha256`. The target needs Linux x86_64 glibc and a writable HOME. Native Claude preserves token counts and leaves monetary cost unset. It skips step-price estimation and CLI total-cost parsing. An unset cost says nothing about billing.

Budget truncation for pinned Claude Code `2.1.141` requires matching session, logical turns, terminal tool use and `error_max_turns`, the original verifier reward and confirmed cleanup. Preserve sampled text, token IDs and logprobs. A zero reward alone never triggers a retry. Startup, agent installation and SDK create/request deadlines are distinct.

`max_live_instances` bounds live allocations alongside per-image limits. `startup_concurrency` separately bounds simultaneous creation. Cross-host lock directories require shared-filesystem flock support. Failed slots cancel and await their siblings before recovery.

## Independent cleanup and admission debt

On the original Linux runner, an independent observer checks process ownership, session and boot identity. For a known allocation require a GET 404, absence from a complete consistent paginated inventory, and process cleanup proof. A DELETE acknowledgement alone is insufficient. Unknown creation outcomes require ownership reconciliation. Preserve markers and the immutable reconciliation receipt. Live capacity remains reserved until debt is resolved.

## Whole rollout generation recovery

A retryable infrastructure failure discards the whole partial generation. Freeze task order, slots, sampling policy and serving version. A rerun uses fresh identities and admits only complete audited groups. Configure attempt, failed-group and seed rerun bounds before launch with `HARBORRL_NATIVE_GENERATION_POLICY`. Persisted budgets survive restarts. Protocol errors, cancellation, exhausted budgets and unresolved cleanup do not qualify for recovery.

For native checkpoint resume set `training.resume` to the Slime checkpoint root. `training.num_rollout` is the total target. A checkpoint at index `k` needs at least `k + 2` for another update. `training.max_ckpt_keep` controls retention. Reserve room for a complete successor before reclaiming older checkpoints. Optional `training.export_hf` publishes serving weights separately from optimizer state.
