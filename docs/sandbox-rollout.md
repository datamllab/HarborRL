# Run sandbox tasks and recover rollouts

[简体中文](zh/sandbox-rollout.md) · [Guide index](README.md)

## Standard OpenSandbox

Docker is the default. To select OpenSandbox, install `pip install -e '.[sandbox]'` on a Linux runner with Python 3.12+ and Harbor 0.23.0. Start from the [Sandbox configuration](../examples/native/sandbox.yaml). Supply the service origin without `/v1`, a restricted credential file and exact image bindings. Keep inline secrets out of adapter options. Only trusted configuration may select an adapter.

Set `harbor.environment.runtime: sandbox` and `harbor.environment.config` in training YAML. For service placement set `rollout.provider: sandbox`. Local transport requires an empty worker list. SSH transport requires explicit workers, the adapter on each runner and identical shared paths. For Dockerfile tasks bind the original built image to `task_digests`. These digests cover task bytes and modes. A changed task cannot fall back to a name match.

## Floo sandboxes

[Floo](https://getfloo.com) runs each task in an isolated micro-VM sandbox. To select it, install `pip install -e '.[sandbox]'` (which includes the `floo-sandbox` SDK) on a Linux runner with Python 3.12+ and Harbor 0.23.0, and start from the [Floo Sandbox configuration](../examples/native/floo-sandbox.yaml). The credential file (mode 600) holds a Floo API key; set `options.org_id` only when a personal key spans organizations. Each binding names a registry image Floo pulls for the task, and `options.app_name` names the Floo app the sandboxes belong to. Admission, startup slots, lifecycle records and cleanup debt work exactly as for OpenSandbox.

Floo sandbox sizes top out at 4 vCPUs and 4 GiB of memory, so tasks requesting more are rejected at start. The agent gateway URL is passed through unchanged and must be reachable from the public internet. Independent cleanup reconciliation still speaks the OpenSandbox inventory protocol, so an unresolved Floo cleanup keeps its admission debt until an operator terminates the sandbox in Floo and resolves the receipt; see the adapter module docstring.

Inspect the resolved command in a dry run. `deployment.layout: colocate` requires actor, rollout and total GPU counts to match. Only this layout passes `--colocate` to Slime. Split placement keeps training and serving allocations separate.

## Agent installation and admission

Normal setup can require network access. To use a pinned Claude executable, configure `installation` with `mode: offline_binary`, `version`, `binary` and `sha256`. The target needs Linux x86_64 glibc and a writable HOME. Native Claude preserves token counts and leaves monetary cost unset. It skips step-price estimation and CLI total-cost parsing. An unset cost says nothing about billing.

Budget truncation for pinned Claude Code `2.1.141` requires matching session, logical turns, terminal tool use and `error_max_turns`, the original verifier reward and confirmed cleanup. Preserve sampled text, token IDs and logprobs. A zero reward alone never triggers a retry. Startup, agent installation and SDK create/request deadlines are distinct.

Each Sandbox attempt leases capacity against `max_live_instances` and its image limit. `startup_concurrency` separately bounds simultaneous creation. Cross-host lock directories require shared-filesystem flock support. Failed slots cancel and await their siblings before recovery.

### Overlap lifecycle writes

Set `overlap_lifecycle_fsync: true` at the top level of the trusted Sandbox YAML to overlap the two writes for each state. The field accepts only a boolean and is independent of `overlap_binary_checksum`. Omission preserves the existing configuration and runtime digest. An explicit value participates in the digest. Omission and `false` both select serial writes.

The caller publishes the immutable event with the same conflict checks and file and directory syncs as before. One temporary thread writes, flushes, syncs and closes a separate snapshot file. The caller joins it even on cancellation and replaces the snapshot atomically only after both writes succeed. A failure leaves the previous snapshot in place and removes the temporary file. A published event may remain ahead of the snapshot. If both writes fail, the publication error takes priority. Each call finishes synchronously. Independent deletion evidence still gates capacity release.

With an active profiling writer in `metrics` or `detailed` mode, `sandbox.lifecycle_io` reports one `end` or `error` event per state. `duration_sec` measures persistence from after the state update through replacement or failure cleanup, including thread setup and join. Attributes identify the state (`status`) and switch (`overlap_lifecycle_fsync`). `publish_sec` covers the full event publication, `snapshot_sec` covers temporary file creation through close, and `replace_sec` covers atomic replacement. Failed calls report only attempted stages. `overlap_sec` measures the intersection of the publication and snapshot intervals when both ran. Use `duration_sec` for elapsed time. Subtract the intersection once when combining stage times, and keep this breakdown separate from the enclosing state duration.

### Overlap the local checksum with readiness

For `installation.mode: offline_binary`, set `overlap_binary_checksum: true` at the top level of the trusted Sandbox YAML. Omit it or set it to `false` for the original serial check. The runtime digest covers the setting. Agent and model inputs cannot enable it.

After recording creation, the runner starts one local SHA-256 read for that attempt while Harbor checks readiness. Installation waits for any remaining read and rejects a changed file, installation lock or sandbox owner. The uploaded checksum and CLI version checks still run. Cancellation signals the reader to stop between 1 MiB blocks. An in-flight file read may finish. Enable this only when local storage can handle the concurrent reads.

This can reduce time from readiness to installation. It leaves the readiness probe, authentication, retry cadence and deadlines intact. Each process owns its own attempt. No sandbox or checksum crosses attempts, and no model request starts early. Independent deletion evidence still gates capacity release.

## Synchronous rollout performance

### Hub workers

Upgrade the Hub, worker and Runner together. Add these flags to the existing rollout worker command (`python -m harborrl.deployment.hub_client`) with its usual profile and deployment settings.

```sh
--rollout-slots 4 --max-inflight-inference 2 --prepare-ahead 1 --adaptive-rollout
```

Both features default off. Either enables cancellation monitoring and the synchronous pull route. It requires at least two slots and a Hub that supports `/pull/rollout_task/sync`. The Hub matches run, rollout, batch and locked policy before assignment. Each worker process still holds one lease through reporting. There is no extra slot or environment reuse. Shared sandbox deployments still require the same worker-owned `HARBORRL_SANDBOX_ADMISSION_DIR` and matching `HARBORRL_NATIVE_SANDBOX` on every slot.

- `--prepare-ahead N` admits up to N extra preparations inside the slot budget, with `0 <= N < slots`. Without adaptation, the active agent limit is `min(slots - N, max_inflight)`. A fresh Trial waits at Harbor's `agent-start` hook. `agent-end` frees agent capacity while native verification and cleanup retain the slot and sandbox lease. The existing attempt timeout includes the wait.
- `--adaptive-rollout` starts at one agent. Once per second it can add one when agents fill the window and the backend has headroom. Saturation, permit contention, request errors or 30 seconds without request progress halve the target. Existing agents drain normally. The ceiling is `min(slots, max_inflight)` and the process-shared generation semaphore still applies. Empty pulls keep long polling and backoff.

### Sandbox installation

The existing `offline_binary` upload remains the default offline path. Add `batch_install: true` inside that installation to combine remote checks around one upload. For a trusted image use this alternative sandbox configuration fragment, substituting the pinned version and lowercase SHA-256.

```yaml
batch_log_types: true
installation:
  mode: image_binary
  binary: /opt/agents/claude
  version: "1.2.3"
  sha256: "<64 lowercase hex digits>"
```

The image path must be a regular, single-link file on a read-only mount under `/opt` (up to 512 MiB). Both optimized paths require Linux x86-64 glibc, Python 3 and a writable, symlink-free HOME path. Installation verifies the copy, sets mode 0755, atomically replaces the HOME-local executable and checks its version. Image checks run inside each sandbox, so the host probe reports a deferred check. Disable `overlap_binary_checksum` for this mode. Errors stop setup.

`batch_log_types` is independent. Use it with stable, unmounted Linux logs on the managed OpenSandbox adapter. It pre-reads the SDK listing for `/logs/agent` and `/logs/verifier` and probes 2–64 unknown simple top-level names together. Harbor retains transfers, filtering, permissions and reward parsing. Nested paths and explicit user checks stay native. The extra listing can cost more than it saves on small directories. Adapters overriding `download_dir` must delegate to the managed implementation. No SDK patch is required.

### Measure

```sh
python -m pytest -q -s tests/harborrl/test_rollout_supply.py::test_same_load_cli_pipeline
harborrl profile inspect RUN_DIR
```

The CPU comparison keeps six synthetic attempts, four slots and one generation permit fixed and varies the preparation lead. It prints elapsed seconds and pairwise overlaps. It uses in-memory transport and simulated phase durations. For a production comparison keep the task list, policy, reward, slot and sandbox limits fixed and compare repeated rounds.

In each rollout's JSON, `inference_activity` reports `union_sec`, `coverage` (0–1), `idle_sec`, `peak_concurrency` and seconds at each concurrency. `active_attempts` measures `rollout.attempt`, including admission and cleanup. The window is the union of `rollout.generation` spans, falling back to `rollout.total` then `iteration.rollout`. Cross-host timestamps need nearby synchronized clock references at both ends and remain estimates. Check `status` and `reasons` first. Partial figures describe observed intervals only. Missing or insufficient evidence leaves idle time null. Request coverage measures client request time, not GPU utilization.

`inference_activity.local_attempt_window` uses one Runner's monotonic clock from the first attempt start to the last attempt end, including gaps. It reports the same request metrics and `active_attempts` within that local window. Check its own `status` and `reasons`. An observed window requires one identified worker and run, consistent batch and policy, paired spans and uniquely identified requests contained in their matching attempts. Missing evidence leaves local idle time and coverage unknown. This window excludes time outside the attempts and never fills in global coverage or idle time when clocks cannot be aligned.

## Qwen tool JSON on native Hub workers

Set `HARBORRL_HUB_INVALID_TOOL_JSON=verbatim_text` in the environment of each live **rollout puller** before starting it. Keep the setting fixed across a run. The default is `strict`. Other values fail configuration. Actor settings and task or model payloads cannot enable this behavior. The switch applies to the worker's Qwen SGLang backend only.

With audited raw logprobs, a matching weight version, complete token evidence and exact decoded text, a normal `stop` may end the turn as a single literal text block. This requires a JSON syntax error inside one closed `<tool_call>` with only whitespace outside and a balanced object inside. An explicit stop match must be the final EOS token. Mixed actions, nested markers, thinking, truncation, nonfinite numbers, schema errors and inconsistent evidence remain errors. Valid calls still produce `tool_use`.

The worker preserves the entire output including whitespace, token IDs, logprobs, serving digest and sampling settings. It executes no tool for this text and adds no result or retry. The sealed turn records `verbatim_reason=qwen_tool_json_syntax` and the consumed content digest. With profiling enabled, `inference.invalid_tool_json.verbatim_text` reports only the reason in its attributes. The native session must confirm the exact final content. The verifier supplies the reward and export still requires a complete group.

<a id="runtime-recovery"></a>

## Seal attempts and recover the runtime

Closing an attempt revokes its credential. Sealing waits for pending requests, persists `trace.json`, then releases full turns and errors. Repeated sealing reads the immutable record. A failed write retains the payload for retry. Small identity records remain to enforce uniqueness and policy barriers. Drain requests and seal the current group before admitting samples under the next serving-weight version.

## Independent cleanup and admission debt

On the original Linux runner, an independent observer checks process ownership, session and boot identity. For a known allocation require a GET 404, absence from a complete consistent paginated inventory, and process cleanup proof. A DELETE acknowledgement alone is insufficient. Unknown creation outcomes require ownership reconciliation. Preserve markers and the immutable reconciliation receipt. Live capacity remains reserved until debt is resolved.

Unresolved `cleanup-required.json` blocks new Docker and Sandbox attempts, including after restart. Inspect the attempt and nested runner records, identify the owning host, and verify removal of the corresponding resources there. Retain other evidence. Resolve only confirmed markers. Leave admission closed while ownership is unknown.

## Whole rollout generation recovery

A retryable infrastructure failure discards the whole partial generation. Freeze task order, slots, sampling policy and serving version. A rerun uses fresh identities and admits only complete audited groups. Configure attempt, failed-group and seed rerun bounds before launch with `HARBORRL_NATIVE_GENERATION_POLICY`. Persisted budgets survive restarts. Protocol errors, cancellation, exhausted budgets and unresolved cleanup do not qualify for recovery.

For native checkpoint resume set `training.resume` to the Slime checkpoint root. `training.num_rollout` is the total target. A checkpoint at index `k` needs at least `k + 2` for another update. `training.max_ckpt_keep` controls retention. Reserve room for a complete successor before reclaiming older checkpoints. Optional `training.export_hf` publishes serving weights separately from optimizer state.

## Embedded event loop

Successive synchronous Slime calls share a cached runtime, event loop and semaphores. Between calls, outside an active loop, use `harborrl.rollout.runtime.close_runtime()` before changing configuration. It cancels and awaits tasks, closes the gateway and shuts down the executor and loop. Cross-loop reuse raises `RuntimeLifecycleError`. RolloutService owns a separate persistent loop.
