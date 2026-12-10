# Recover a rollout runtime

[简体中文](zh/rollout-runtime-lifecycle.md) · [Guide index](README.md)

## GPU layout

Inspect the resolved command in a dry run. `deployment.layout: colocate` requires actor, rollout and total GPU counts to match. Only this layout passes `--colocate` to Slime. Split placement keeps training and serving allocations separate.

## Trace memory

Closing an attempt revokes its credential. Sealing waits for pending requests, persists `trace.json`, then releases full turns and errors. Repeated sealing reads the immutable record. A failed write retains the payload for retry. Small identity records remain to enforce uniqueness and policy barriers.

## Cleanup recovery

Unresolved `cleanup-required.json` blocks new Docker and Sandbox attempts, including after restart. Inspect the attempt and nested runner records, identify the owning host, and verify removal of the corresponding resources there. Retain other evidence. Resolve only confirmed markers. Sandbox debt requires [independent reconciliation](sandbox-rollout.md#independent-cleanup-and-admission-debt). Unknown ownership keeps admission closed.

## Embedded event loop

Successive synchronous Slime calls share a cached runtime, event loop and semaphores. Between calls, outside an active loop, use `harborrl.rollout.runtime.close_runtime()` before changing configuration. It cancels and awaits tasks, closes the gateway and shuts down the executor and loop. Cross-loop reuse raises `RuntimeLifecycleError`. RolloutService owns a separate persistent loop.
