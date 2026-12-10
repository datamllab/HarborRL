# Place the controller, trainer and workers

[简体中文](zh/deployment.md) · [Guide index](README.md)

Keep task selection and sampling in the training YAML. Use the [deployment examples](../examples/native) for machine roles, interpreters, ports and shared paths. An explicit deployment takes priority over the working directory's `deployment.yaml`. With neither, the launcher uses embedded-local placement.

```bash
harborrl train "$CONFIG" --deployment "$DEPLOYMENT" --dry-run
harborrl doctor --config "$CONFIG" --deployment "$DEPLOYMENT"
```

The dry run resolves the plan. Doctor checks the controller, GPU target, workers and control-loop addresses. In service mode advertise reachable non-loopback origins with matching ports. Keep secrets outside YAML. SSH targets use their own checkout and interpreter. All roles must see shared records at the configured paths.

## Service shutdown and recovery

The GPU target runs one Slime job. RolloutService passes paths and digests over HTTP and stores trajectories on shared storage. After a submission times out, poll the original group. On restart, completed groups return the durable result. An unknown group blocks admission. Verify resource cleanup, preserve evidence and use a fresh run. Shutdown must await Runner cleanup as well as generation drain. See [runtime recovery](rollout-runtime-lifecycle.md).

## Hub training with remote workers

Set `manager.mode: hub`, `hub_port`, a reachable `hub_url`, a GPU pool and `rollout.provider: hub_pull`. Workers pull attempts and publish trajectory records. The trainer verifies digests, slot identities, readiness and policy versions before admission. Docker is the default. [Sandbox](sandbox-rollout.md) uses the same contract.

Set `HARBORRL_HUB_URL` and `HARBORRL_HUB_TOKEN_FILE` on the trainer. Ray can load these from `HARBORRL_HUB_ENV_FILE`. Every worker needs `HARBORRL_HUB_ATTEMPT_MIRROR` at the same absolute shared path visible to the trainer. Map differing task roots with `HARBORRL_HUB_TASK_PATH_MAP` (`shared_path=worker_path`, comma-separated). Test gateway reachability from inside the environment.
