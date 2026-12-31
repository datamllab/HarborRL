"""Slime v0.3.2 rollout function hook for complete Native Harbor groups.

This module is the training-side adapter: it maps Slime args and Sample
objects onto the framework-free rollout core. When the manager runs the
RolloutService (P3), groups are requested over HTTP instead of executing in
this process; conversion to Slime samples is identical either way.
"""
from __future__ import annotations

import asyncio
import math
import os
import time
from pathlib import Path
from typing import NamedTuple

from harborrl.backends.slime_v032 import dynamic_sampling
from harborrl.backends.slime_v032.scheduling import trajectory_ids, validate_native_schedule
from harborrl.backends.slime_v032.versions import lock_policy_version
from harborrl.export.native import export_training_batch
from harborrl.platform.ray_cluster import router_endpoint
from harborrl.rollout.runtime import (
    RolloutRuntimeConfig,
    cancel_and_wait,
    close_runtime,
    current_policy_version,
    digest,
    run_embedded,
    run_group,
    runtime,
    task_entry,
)
from harborrl.trajectories.native import Identity, canonical_sampling
from harborrl.profiling import Span, emit_event, profiled
from harborrl.profiling.inference import attach_sample


def sampling_params(args):
    max_new_tokens = getattr(args, "rollout_max_response_len", None)
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("native rollout requires a positive rollout_max_response_len")
    return canonical_sampling({
        "temperature": getattr(args, "rollout_temperature", 1.0),
        "top_p": getattr(args, "rollout_top_p", 1.0),
        "top_k": getattr(args, "rollout_top_k", -1),
        "max_new_tokens": max_new_tokens,
        "stop": list(getattr(args, "rollout_stop", None) or []),
    })


def runtime_config_from_args(args):
    """Map Slime runtime args onto the extracted rollout core config."""
    endpoint = router_endpoint(args)
    engine_count = int(args.rollout_num_gpus) // int(args.rollout_num_gpus_per_engine)
    limit = max(1, int(args.sglang_server_concurrency) * engine_count)
    return RolloutRuntimeConfig.from_environment(
        os.environ, endpoint=endpoint, concurrency_limit=limit,
        group_size=int(args.n_samples_per_prompt))


def slime_tokenizer_loader(args):
    """The single Slime dependency at the rollout boundary: the tokenizer."""
    from slime.utils.processing_utils import load_tokenizer

    return lambda: load_tokenizer(args.hf_checkpoint, trust_remote_code=True)


async def _embedded_runtime(config, args):
    instance = await runtime(config, tokenizer_loader=slime_tokenizer_loader(args))
    if getattr(args, 'harborrl_ray_hosts', None):
        instance.backend.engine_hosts = args.harborrl_ray_hosts
    return instance


def group_index_of(group):
    indexes = {getattr(sample, "group_index", None) for sample in group}
    if len(indexes) != 1 or type(next(iter(indexes), None)) is not int:
        raise ValueError("Slime must provide one group identity before native generation")
    return indexes.pop()


def assert_locked_policy_versions(ir_groups, policy_version):
    """Fail closed if any generation escaped the locked weight version."""
    for group in ir_groups:
        for ir in group:
            if not isinstance(ir, dict):
                raise TypeError("native rollout did not return trajectory evidence")
            version = ir.get("identity", {}).get("policy_version")
            if policy_version is not None and version != policy_version:
                raise ValueError("native rollout observed a stale policy version")


async def generate_group(args, group, sampling_params_, rollout_id, evaluation=False):
    """Run one complete native group; evaluation is intentionally unsupported."""
    from harborrl.math_registry import NATIVE_TASK_PROVIDER

    if evaluation:
        raise ValueError("native training rollout cannot be reused as evaluation")
    if len(group) != args.n_samples_per_prompt:
        raise ValueError("native rollout group is incomplete before launch")
    entries = [task_entry(sample) for sample in group]
    if any(entry != entries[0] for entry in entries[1:]):
        raise ValueError("native rollout group mixes task locks")
    entry = entries[0]
    report = NATIVE_TASK_PROVIDER.adapter.inspect(
        entry["path"], expected_digest=entry["task_digest"]
    )
    if report["status"] != "NEEDS_PROBE":
        raise ValueError(f"native task preflight failed: {report['reasons']}")
    stop = list(sampling_params_.get("stop") or [])
    sampling_digest = digest(canonical_sampling({
        "temperature": sampling_params_.get("temperature"),
        "top_p": sampling_params_.get("top_p"),
        "top_k": sampling_params_.get("top_k"),
        "max_new_tokens": sampling_params_.get("max_new_tokens"),
        "stop": stop,
    }))
    config = runtime_config_from_args(args)
    runtime_ = await _embedded_runtime(config, args)
    from harborrl.rollout.generations import ACTIVE_GENERATION
    context = ACTIVE_GENERATION.get()
    if context is None:
        policy_version = current_policy_version(runtime_)
    else:
        from harborrl.platform.policy_pool import validate_pool
        policy_version = validate_pool(runtime_.backend.pool_states())
        if policy_version != context['policy_version']:
            raise ValueError('serving pool changed during rollout generation recovery')
    trajectories = await run_group(
        config, runtime_, entry=entry, group_index=group_index_of(group),
        rollout_id=rollout_id, sampling_digest=sampling_digest,
        policy_version=policy_version,
    )
    return bind_group_samples(group, trajectories)


def bind_group_samples(group, trajectories):
    """Attach trajectory evidence to Slime samples; order defines the slots."""
    output = []
    for sample, ir in zip(group, trajectories):
        sample.metadata["native_ir"] = ir
        sample.response = "native Harbor trial"
        sample.reward = {"score": ir["evaluation"]["training_reward"]}
        sample.status = sample.Status.COMPLETED
        try:
            sample.policy_version = int(ir["identity"]["policy_version"])
        except ValueError as exc:
            raise ValueError("native policy version must be an integer in Slime") from exc
        output.append(sample)
    return output


async def prepare_service_policy(args):
    """Activate and lock the pool before reserving a rollout generation."""
    from harborrl.backends.slime_v032.rollout_service_client import (
        RolloutServiceClient,
        fetch_pool_states,
    )

    token_file = os.environ.get('HARBORRL_ROLLOUT_SERVICE_TOKEN_FILE')
    token = Path(token_file).read_text().strip() if token_file else os.environ.get('HARBORRL_ROLLOUT_SERVICE_TOKEN', '')
    client = RolloutServiceClient(
        os.environ["HARBORRL_ROLLOUT_SERVICE_URL"], os.environ["RUN_ID"],
        token)
    router = router_endpoint(args)
    # Policy lifecycle (§7): the GPU job publishes its serving endpoint, then
    # the manager admits the version the complete pool actually serves. The
    # manager never opens a version some engine has not reached yet.
    await asyncio.to_thread(client.announce_serving, router)
    states = await asyncio.to_thread(fetch_pool_states, router)
    from harborrl.consistency.config import environment
    from harborrl.consistency.sglang import admit_pool
    if environment()['mode'] != 'off':
        await asyncio.to_thread(admit_pool, states, os.environ["RUN_DIR"])
    await asyncio.to_thread(client.activate_policy, states, states[0]["weight_version"])
    # The manager's activation publishes the locked policy-pool record into
    # the shared run directory; lock the same version before requesting.
    policy_version = lock_policy_version(args)
    return client, policy_version


async def run_service_groups(args, groups, rollout_id):
    """Request complete groups from the manager-side RolloutService (P3)."""
    from harborrl.backends.slime_v032.rollout_service_client import (
        load_group_result,
        service_group_request,
    )
    from harborrl.rollout.generations import ACTIVE_GENERATION
    from harborrl.rollout.harbor_job.reliability import RetryableRolloutFailure

    client, policy_version = await prepare_service_policy(args)
    context = ACTIVE_GENERATION.get()
    if context is not None and context['policy_version'] != policy_version:
        raise ValueError('serving pool changed during rollout generation recovery')
    params = sampling_params(args)
    async def request_group(group):
        request = service_group_request(group, params, rollout_id, policy_version)
        payload = await asyncio.to_thread(client.submit_group, request)
        # The HTTP layer returns a status summary; completed work carries the
        # GroupResult itself.
        result = payload.get("result") if isinstance(payload, dict) else None
        if not isinstance(result, dict):
            if (isinstance(payload, dict) and payload.get('status') == 'failed'
                    and payload.get('failure_code') == 'retryable_infrastructure'):
                raise RetryableRolloutFailure('service group exhausted infrastructure attempts')
            from harborrl.backends.slime_v032.rollout_service_client import (
                ServiceRolloutError,
            )
            raise ServiceRolloutError(
                f"group {request['group_id']} is {payload.get('status')!r}: "
                f"{payload.get('error', '')}")
        irs = load_group_result(client.run_id, request, result, allow_synthetic=False)
        bind_group_samples(group, irs)
        return irs

    pending = [asyncio.create_task(request_group(group)) for group in groups]
    try:
        results = await asyncio.gather(*pending, return_exceptions=True)
        # Retain independent groups' evidence, but never export a partial batch.
        errors = [result for result in results if isinstance(result, BaseException)]
        if errors:
            raise next((exc for exc in errors if not isinstance(exc, RetryableRolloutFailure)), errors[0])
        return results
    except RetryableRolloutFailure:
        # Every group settled before retry; new generations use fresh keys.
        raise
    except BaseException:
        # HTTP workers keep running until the manager acknowledges cancellation.
        try:
            await asyncio.to_thread(client.cancel_run)
        finally:
            await asyncio.gather(*pending, return_exceptions=True)
        raise




def hub_rollout_enabled():
    """True when hub dispatch is configured via env or the shared JSON file.

    Ray workers inherit the raylet's startup environment on platform-boot
    strapped clusters, so the shared file is the reliable carrier."""
    import json as _json
    if os.environ.get("HARBORRL_HUB_URL"):
        return True
    env_file = os.environ.get(
        "HARBORRL_HUB_ENV_FILE",
        "")
    if env_file:
        try:
            return bool(_json.loads(Path(env_file).read_text(encoding="utf-8")).get("HARBORRL_HUB_URL"))
        except (OSError, ValueError):
            return False
    return False


async def hub_policy_version(args, expected=None):
    """Admit a fresh pool once, then verify it without replacing the lock."""
    from harborrl.backends.slime_v032.rollout_service_client import fetch_pool_states
    from harborrl.platform.policy_pool import publish_pool, validate_pool

    router = router_endpoint(args)
    members = getattr(args, 'harborrl_ray_hosts', None)
    states = await asyncio.to_thread(fetch_pool_states, router, **({'members': members} if members else {}))
    if expected is None:
        published = await asyncio.to_thread(publish_pool, states)
        locked = lock_policy_version(args)
        if published is not None and published != locked:
            raise ValueError('Hub policy changed while locking the serving pool')
        return locked
    validate_pool(states, expected)
    if lock_policy_version(args) != expected:
        raise ValueError('Hub policy lock changed during rollout')
    return expected


class HubDispatchConfig(NamedTuple):
    options: dict
    sandbox: dict | None
    timeout: float

    def sampling(self, args):
        # The Hub gateway enforces its own output limit and fixed profile.
        return dict(sampling_params(args), max_new_tokens=self.options['max_output_tokens'],
                    temperature=1.0, top_p=1.0, top_k=-1)


def hub_dispatch_config(args=None):
    """Resolve worker settings once for a journaled Hub rollout."""
    from harborrl.backends.slime_v032.hub_rollout_client import HubRolloutError

    import json as _json
    _extra = {}
    _env_file = os.environ.get(
        "HARBORRL_HUB_ENV_FILE",
        "")
    try:
        _extra = _json.loads(Path(_env_file).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        _extra = {}

    def _hub_setting(name, default=None):
        return os.environ.get(name) or _extra.get(name) or default

    if getattr(args, 'actor_num_nodes', 1) == 4 or getattr(args, 'harborrl_ray_hosts', None):
        try:
            serving_endpoint = router_endpoint(args)
        except (AttributeError, ValueError):
            raise HubRolloutError('invalid serving router for this allocation') from None
    else:
        serving_endpoint = _hub_setting("HARBORRL_HUB_SERVING_ENDPOINT")
    hf_ckpt = _hub_setting("HARBORRL_HUB_HF_CKPT")
    if not serving_endpoint or not hf_ckpt:
        raise HubRolloutError(
            "hub rollout requires HARBORRL_HUB_SERVING_ENDPOINT and HARBORRL_HUB_HF_CKPT")
    tokenizer_digest = _hub_setting("HARBORRL_HUB_TOKENIZER_DIGEST", "")
    template_digest = _hub_setting("HARBORRL_HUB_TEMPLATE_DIGEST", "")
    model_tag = _hub_setting("HARBORRL_HUB_MODEL_TAG", "qwen3-8B")
    max_output_tokens = int(_hub_setting("HARBORRL_HUB_MAX_OUTPUT_TOKENS", "8192"))
    max_context = int(_hub_setting("HARBORRL_HUB_MAX_CONTEXT", "32768"))
    sandbox = _json.loads(_hub_setting("HARBORRL_NATIVE_SANDBOX", "null"))
    if sandbox is not None and not isinstance(sandbox, dict):
        raise HubRolloutError("HARBORRL_NATIVE_SANDBOX must be an object or null")
    audited_raw_logprobs = _hub_setting("HARBORRL_NATIVE_AUDITED_LOGPROBS", "0") == "1"
    timeout = float(_hub_setting('HARBORRL_HUB_ROLLOUT_TIMEOUT_S', '3600'))
    options = dict(serving_endpoint=serving_endpoint, hf_ckpt=hf_ckpt,
                   tokenizer_digest=tokenizer_digest, template_digest=template_digest,
                   model_tag=model_tag, max_output_tokens=max_output_tokens,
                   max_context=max_context, audited_raw_logprobs=audited_raw_logprobs)
    return HubDispatchConfig(options, sandbox, timeout)


async def run_hub_groups(args, groups, rollout_id, *, expected_version=None, config=None):
    """Dispatch every (group, slot) to the hub; workers execute full trials."""
    from harborrl.backends.slime_v032.hub_rollout_client import (
        HubRolloutError, client_from_environment, hub_attempt_request,
        load_attempt_ir,
    )
    from harborrl.backends.slime_v032.rollout_service_client import service_group_request

    client = client_from_environment()
    config = config or hub_dispatch_config(args)
    options, sandbox, timeout = config
    if not math.isfinite(timeout) or timeout <= 0:
        raise HubRolloutError('HARBORRL_HUB_ROLLOUT_TIMEOUT_S must be finite and positive')
    deadline = time.monotonic() + timeout
    # Service mode has the manager announce/activate the serving pool and
    # publish the locked record; hub mode inlines it: read what the local
    # rollout engine actually serves and lock that version into the run dir.
    run_dir = os.environ.get("RUN_DIR")
    if not run_dir:
        raise HubRolloutError("hub rollout requires RUN_DIR")
    policy_version = await hub_policy_version(args, expected_version)

    params = config.sampling(args) if expected_version is not None else sampling_params(args)
    prepare = getattr(client, 'prepare_dispatch', None)
    batch_size = await asyncio.to_thread(prepare, deadline) if prepare and groups else 1
    submitted = []
    pending_ids = set()
    chunk = []

    async def submit_chunk():
        if time.monotonic() >= deadline:
            raise HubRolloutError('hub rollout deadline reached during submission')
        if batch_size == 1:
            ids = [await asyncio.to_thread(client.submit_attempt, chunk[0][1])]
        else:
            ids = await asyncio.to_thread(client.submit_batch, [request for _, request in chunk])
        for (group_tasks, request), task_id in zip(chunk, ids, strict=True):
            if task_id in pending_ids:
                raise HubRolloutError('duplicate task in Hub rollout')
            pending_ids.add(task_id)
            group_tasks.append((request['slot_id'], task_id, request))
        chunk.clear()

    for group in groups:
        base = service_group_request(group, params, rollout_id, policy_version)
        group_tasks = []
        submitted.append((group, group_tasks))
        for slot in base['slots']:
            request_ = hub_attempt_request(base, slot, task_path=base['task']['path'], **options)
            if sandbox is not None:
                request_['sandbox'] = sandbox
            chunk.append((group_tasks, request_))
            if len(chunk) == batch_size:
                await submit_chunk()
    if chunk:
        await submit_chunk()
    completed = {}
    while pending_ids:
        if time.monotonic() > deadline:
            raise HubRolloutError(
                f"hub rollout deadline reached with {len(pending_ids)} tasks pending")
        response = await asyncio.to_thread(client.task_status, list(pending_ids))
        statuses = response.get("tasks", {})
        if set(statuses) != pending_ids:
            raise HubRolloutError('Hub status response does not match pending tasks')
        for task_id, state in statuses.items():
            status = state.get("status")
            if status == "completed":
                completed[task_id] = state.get("result")
                pending_ids.discard(task_id)
            elif status in ("failed", "unknown", "cancelled"):
                raise HubRolloutError(
                    f"hub task {task_id} {status}: {state.get('error', '')}")
        if pending_ids and not response.get('long_poll'):
            await asyncio.sleep(min(client.poll_interval, max(0, deadline - time.monotonic())))

    ir_groups = []
    for group, group_tasks in submitted:
        group_tasks.sort(key=lambda item: int(item[0]))
        trajectories = []
        for slot_id, task_id, request_ in group_tasks:
            ir = load_attempt_ir(
                task_id, completed[task_id],
                expected_policy_version=policy_version,
                expected_task_digest=request_.get("task_digest") or None,
                expected_reward_digest=digest(request_['reward_profile']))
            if expected_version is not None:
                identity = ir['identity']
                if (identity['run_id'] != client.run_id
                        or identity['sampling_digest'] != digest(params)
                        or identity['trajectory_id'] != request_['trajectory_id']
                        or identity['attempt_id'] != f'{task_id}-{slot_id}'):
                    raise HubRolloutError('Hub result does not belong to the dispatched attempt')
            trajectories.append(ir)
        bind_group_samples(group, trajectories)
        ir_groups.append(trajectories)
    return ir_groups


async def run_native_groups(args, groups, policy_version, rollout_id):
    """Run every group concurrently and return only complete IR evidence."""
    params = sampling_params(args)
    if os.environ.get("HARBORRL_ROLLOUT_SERVICE_URL"):
        ir_groups = await run_service_groups(args, groups, rollout_id)
        assert_locked_policy_versions(ir_groups, policy_version)
        return ir_groups
    if hub_rollout_enabled():
        ir_groups = await run_hub_groups(args, groups, rollout_id)
        assert_locked_policy_versions(ir_groups, policy_version)
        return ir_groups
    pending = [asyncio.create_task(
        generate_group(args, group, params, rollout_id=rollout_id)) for group in groups]
    batch = asyncio.gather(*pending)
    try:
        # Keep parent cancellation from being forwarded twice during cleanup.
        results = await asyncio.shield(batch)
    except BaseException as exc:
        # Groups own their slot cleanup; finish it before shutting down the gateway.
        await cancel_and_wait(pending, batch)
        from harborrl.rollout import runtime as runtime_module
        from harborrl.rollout.generations import ACTIVE_GENERATION
        from harborrl.rollout.harbor_job.reliability import (
            CleanupUnresolved,
            RetryableRolloutFailure,
        )
        current = runtime_module._RUNTIME
        if (isinstance(exc, RetryableRolloutFailure) and current is not None
                and getattr(getattr(current, 'sandbox_admission', None), 'blocked', False)):
            close_runtime()
            raise CleanupUnresolved('sibling cleanup unresolved; rollout rerun forbidden') from exc
        if isinstance(exc, RetryableRolloutFailure):
            for task in pending:
                if not task.cancelled() and task.done() and task.exception() is not None:
                    other = task.exception()
                    if not isinstance(other, RetryableRolloutFailure):
                        close_runtime()
                        raise other
        loop = getattr(runtime_module, "_EMBEDDED_LOOP", None)
        if (not (loop is not None and loop.is_running())
                and (not isinstance(exc, RetryableRolloutFailure) or ACTIVE_GENERATION.get() is None)):
            close_runtime()
        raise
    ir_groups = []
    for group in results:
        trajectories = []
        for sample in group:
            metadata = getattr(sample, "metadata", None)
            ir = metadata.get("native_ir") if isinstance(metadata, dict) else None
            if not isinstance(ir, dict):
                raise TypeError("native rollout did not return trajectory evidence")
            trajectories.append(ir)
        ir_groups.append(trajectories)
    assert_locked_policy_versions(ir_groups, policy_version)
    return ir_groups


def to_slime_samples(batch, ir_groups=None, *, sample_factory=None):
    """Expand one Slime training sample per Native policy turn."""
    if sample_factory is None:
        from slime.utils.types import Sample

        def sample_factory(**fields):
            fields["status"] = Sample.Status.COMPLETED
            return Sample(**fields)

    output = []
    index = 0
    for group_index, (group, trajectories) in enumerate(zip(batch.groups, ir_groups or [None] * len(batch.groups), strict=True)):
        by_id = {
            ir["identity"]["trajectory_id"]: ir
            for ir in (trajectories or [])
        }
        if (len(by_id) != group.group_size or len(trajectories) != group.group_size
                or any(unit.trajectory_id not in by_id for unit in group.trajectories)
                or any(Identity(**ir["identity"]).group_key != group.group_key for ir in trajectories)):
            raise ValueError("Slime turn samples require native IR metadata")
        ids = trajectory_ids(group.trajectories[0].rollout_id, trajectories)
        group_samples = []
        for unit in sorted(group.trajectories, key=lambda unit: ids[unit.trajectory_id]):
            ir = by_id[unit.trajectory_id]
            turns = ir.get("policy_turns", ir.get("turns", []))
            for span in unit.turns:
                group_samples.append(sample_factory(
                    group_index=group_index,
                    index=index,
                    rollout_id=ids[unit.trajectory_id],
                    tokens=list(span.tokens),
                    response_length=span.response_length,
                    response="native Harbor trial",
                    reward={"score": unit.reward},
                    loss_mask=list(span.loss_mask[span.prompt_length:]),
                    rollout_log_probs=list(span.old_logprobs),
                    weight_versions=[span.policy_version],
                    metadata={
                        "native_ir": ir,
                        "native_group_rollout_id": unit.rollout_id,
                        "native_turn": span.turn_index,
                    },
                ))
                index += 1
                if span.turn_index < len(turns):
                    attach_sample(group_samples[-1], turns[span.turn_index].get("profile_metrics"))
        output.append(group_samples)
    return output


def collect_metrics(batch, *, policy_version=None):
    rewards = [
        unit.reward
        for group in batch.groups
        for unit in group.trajectories
    ]
    metrics = {
        "native_group_count": float(len(batch.groups)),
        "native_varying_group_count": float(sum(len({u.reward for u in g.trajectories}) > 1 for g in batch.groups)),
        "native_trajectory_count": float(len(rewards)),
        "native_response_tokens": float(sum(unit.token_count for group in batch.groups for unit in group.trajectories)),
        "native_turn_count": float(sum(
            len(unit.turns) for group in batch.groups for unit in group.trajectories
        )),
        "native_reward_mean": math.fsum(rewards) / len(rewards),
        "native_reward_std": math.sqrt(math.fsum(
            (reward - math.fsum(rewards) / len(rewards)) ** 2 for reward in rewards
        ) / len(rewards)),
    }
    if policy_version is not None:
        metrics["native_policy_version"] = policy_version
    return metrics


@profiled("rollout.total")
def generate_rollout(
    args,
    rollout_id,
    data_source,
    evaluation=False,
    *,
    runner=None,
    output_factory=None,
    sample_factory=None,
):
    """Slime ``--rollout-function-path`` hook; groups stay atomic."""
    if evaluation:
        raise NotImplementedError("Native evaluation rollout is not part of v1")
    if type(rollout_id) is not int or rollout_id < 0:
        raise ValueError("Slime must provide a nonnegative rollout id")
    batch_size = getattr(args, "rollout_batch_size", None)
    expected_size = getattr(args, "n_samples_per_prompt", None)
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("native rollout requires a positive rollout batch size")
    if type(expected_size) is not int or expected_size < 2:
        raise ValueError("native rollout requires a complete group size")
    validate_native_schedule(args, batch_size, expected_size)

    def finalize(irs, version, extra_metrics=None):
        with Span("rollout.export"):
            batch = export_training_batch(
                irs, group_size=expected_size, rollout_id_base=rollout_id * batch_size)
        from harborrl.backends.slime_v032.update_observer import record_batch
        record_batch(args, rollout_id, batch)
        metrics = collect_metrics(batch, policy_version=version)
        metrics.update(extra_metrics or {})
        emit_event("rollout.metrics", attributes=metrics)
        factory = output_factory
        if factory is None:
            from slime.rollout.base_types import RolloutFnTrainOutput
            factory = RolloutFnTrainOutput
        return factory(samples=to_slime_samples(batch, irs, sample_factory=sample_factory), metrics=metrics)

    budget = dynamic_sampling.extra_groups(args)
    if budget:
        async def dynamic_rollout():
            dispatch = runner
            if dispatch is None:
                if os.environ.get('HARBORRL_ROLLOUT_SERVICE_URL') or not hub_rollout_enabled():
                    raise ValueError('native dynamic sampling requires Hub dispatch')
                config = hub_dispatch_config(args)
                sampling = config.sampling(args)
                version = await hub_policy_version(args)

                async def dispatch(args_, wave, locked):
                    from harborrl.trajectories.native import RewardProfile

                    # Only dynamic selection requires the default Hub reward lock.
                    default_reward = RewardProfile().digest
                    if any(RewardProfile(**task_entry(group[0])['reward_profile']).digest != default_reward
                           for group in wave):
                        raise ValueError('dynamic Hub rollout only supports the native default reward profile')
                    return await run_hub_groups(args_, wave, rollout_id, expected_version=locked, config=config)
            else:
                sampling = sampling_params(args)
                version = lock_policy_version(args)

            async def confirm(locked):
                if runner is None:
                    await hub_policy_version(args, locked)

            return await dynamic_sampling.generate(
                args, rollout_id, data_source, budget, sampling, version,
                dispatch, confirm, finalize)

        with Span('rollout.generation'):
            return run_embedded(dynamic_rollout())

    with Span("rollout.data_fetch"):
        groups = [list(group) for group in data_source.get_samples(batch_size)]
    if len(groups) != batch_size:
        raise ValueError("native rollout batch is incomplete")
    if any(len(group) != expected_size for group in groups):
        raise ValueError("native rollout group is incomplete before launch")
    if runner is None:
        async def runner(args_, groups_, policy_version):
            return await run_native_groups(args_, groups_, policy_version, rollout_id)
        service = os.environ.get('HARBORRL_ROLLOUT_SERVICE_URL')
        hub = hub_dispatch_config(args) if not service and hub_rollout_enabled() else None
        sandbox_enabled = (hub.sandbox is not None if hub else
                           os.environ.get('HARBORRL_NATIVE_SANDBOX', 'null') != 'null')
        if sandbox_enabled:
            native_runner = runner

            async def runner(args_, groups_, policy_version):
                import json

                from harborrl.rollout.generations import (
                    GenerationJournal,
                    GenerationPolicy,
                )

                if service:
                    _, version = await prepare_service_policy(args_)
                elif hub:
                    version = await hub_policy_version(args_)
                else:
                    config = runtime_config_from_args(args_)
                    runtime_ = await _embedded_runtime(config, args_)
                    version = current_policy_version(runtime_)
                policy = GenerationPolicy(**json.loads(
                    os.environ.get('HARBORRL_NATIVE_GENERATION_POLICY', '{}')))
                journal = GenerationJournal(os.environ['RUN_DIR'], policy)
                sampling = hub.sampling(args_) if hub else sampling_params(args_)
                inputs = {'sampling': sampling, 'groups': [
                    {'group_index': group_index_of(group), 'tasks': [task_entry(sample) for sample in group],
                     'slots': [str(index) for index in range(len(group))]} for group in groups_]}

                def discard():
                    for group in groups_:
                        for sample in group:
                            sample.metadata.pop('native_ir', None)
                            sample.reward = None
                            sample.response = None

                async def run(generation):
                    if hub:
                        return await run_hub_groups(args_, groups_, rollout_id, expected_version=version, config=hub)
                    return await native_runner(args_, groups_, version)

                async def validate(irs):
                    export_training_batch(irs, group_size=expected_size,
                                          rollout_id_base=rollout_id * batch_size)
                    if hub:
                        await hub_policy_version(args_, version)

                return await journal.execute(rollout_id, inputs, version, run,
                                             discard=discard, validate=validate)
    with Span("rollout.generation"):
        ir_groups = run_embedded(runner(args, groups, None))
    with Span("rollout.policy_lock"):
        policy_version = lock_policy_version(args)
        assert_locked_policy_versions(ir_groups, policy_version)
    return finalize(ir_groups, policy_version)
