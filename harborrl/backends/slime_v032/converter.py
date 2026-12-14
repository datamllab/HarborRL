"""Convert Native IR samples into Slime v0.3.2 standard training fields."""
from __future__ import annotations

import math
from collections import defaultdict

from harborrl.backends.slime_v032.scheduling import trajectory_ids, validate_native_schedule
from harborrl.export.native import export_training_batch
from harborrl.trajectories.native import Identity, finite, read_json, require_ready
from harborrl.profiling import profiled

STANDARD_FIELDS = (
    "tokens",
    "response_lengths",
    "rewards",
    "raw_reward",
    "truncated",
    "sample_indices",
    "rollout_ids",
    "loss_masks",
    "rollout_log_probs",
    "rollout_mask_sums",
)


def _flatten(samples):
    result = []
    for sample in samples:
        result.extend(sample) if isinstance(sample, (list, tuple)) else result.append(sample)
    return result


def _load_ir(value):
    if isinstance(value, str):
        return read_json(value)
    if isinstance(value, dict):
        return value
    raise ValueError("Slime sample metadata must carry the native IR or its path")


def training_batch_from_samples(args, samples):
    """Revalidate complete sample evidence and rebuild the neutral batch."""
    samples = _flatten(samples)
    if not samples:
        raise ValueError("native training requires at least one trajectory turn")
    groups = defaultdict(dict)
    turn_samples = {}
    group_rollout_ids = {}
    scheduled = None
    batch_keys = set()
    for sample in samples:
        metadata = getattr(sample, "metadata", None)
        if (not isinstance(metadata, dict) or "native_ir" not in metadata
                or type(metadata.get("native_turn")) is not int):
            raise ValueError("Slime sample is missing native IR turn metadata")
        ir = _load_ir(metadata["native_ir"])
        metadata["native_ir"] = ir
        require_ready(ir)
        identity = ir["identity"]
        group_key = Identity(**identity).group_key
        batch_keys.add((identity["run_id"], identity["batch_id"]))
        rollout_id = getattr(sample, "rollout_id", None)
        if type(rollout_id) is not int or rollout_id < 0:
            raise ValueError("native turn samples require a Slime rollout id")
        # Old exports carry only a group ID. Never infer the format from ID values:
        # the first trajectory of group zero also has ID zero.
        has_group_id = "native_group_rollout_id" in metadata
        if scheduled is not None and scheduled != has_group_id:
            raise ValueError("mixed native group and trajectory rollout ids")
        scheduled = has_group_id
        group_id = metadata.get("native_group_rollout_id", rollout_id)
        if type(group_id) is not int or group_id < 0:
            raise ValueError("invalid native group rollout id")
        if group_rollout_ids.setdefault(identity["group_id"], group_id) != group_id:
            raise ValueError("one native group spans multiple Slime rollout ids")
        key = (group_key, identity["trajectory_id"], metadata["native_turn"])
        if key in turn_samples:
            raise ValueError("duplicate native turn")
        turn_samples[key] = sample
        group = groups[identity["group_id"]]
        if group.setdefault(identity["trajectory_id"], ir) != ir:
            raise ValueError("inconsistent native evidence across trajectory turns")
    if len(batch_keys) != 1:
        raise ValueError("mixed native rollout batches")
    ordered_groups = [list(groups[key].values()) for key in sorted(groups, key=group_rollout_ids.get)]
    rollout_ids = sorted(group_rollout_ids.values())
    if len(set(rollout_ids)) != len(rollout_ids):
        raise ValueError("distinct native groups must not share one Slime rollout id")
    expected_size = getattr(args, "n_samples_per_prompt", None)
    if expected_size is None:
        expected_size = len(ordered_groups[0])
    validate_native_schedule(args, len(groups), expected_size)
    batch = export_training_batch(
        ordered_groups,
        group_size=expected_size,
        rollout_ids=rollout_ids,
    )
    expected_turns = {
        (unit.group_key, unit.trajectory_id, span.turn_index)
        for group in batch.groups for unit in group.trajectories for span in unit.turns
    }
    if expected_turns != turn_samples.keys():
        raise ValueError("incomplete native turns or mixed policy batch")
    if scheduled:
        schedule = {group.group_key: trajectory_ids(group_id, trajectories)
                    for group, trajectories, group_id in zip(batch.groups, ordered_groups, rollout_ids, strict=True)}
        for (group_key, trajectory_id, _), sample in turn_samples.items():
            if sample.rollout_id != schedule[group_key][trajectory_id]:
                raise ValueError("Slime rollout id differs from native trajectory schedule")
    return batch, turn_samples


@profiled("rollout.convert")
def convert_samples_to_train_data(args, samples):
    """Slime ``--custom-convert-samples-to-train-data-path`` hook."""
    batch, turn_samples = training_batch_from_samples(args, samples)
    from harborrl.consistency.slime import record_turn

    data = {field: [] for field in STANDARD_FIELDS}
    for group in batch.groups:
        trajectories = [turn_samples[unit.group_key, unit.trajectory_id, 0].metadata["native_ir"]
                        for unit in group.trajectories]
        ids = trajectory_ids(group.trajectories[0].rollout_id, trajectories)
        for unit in sorted(group.trajectories, key=lambda unit: ids[unit.trajectory_id]):
            for span in unit.turns:
                turn_index = span.turn_index
                sample = turn_samples[unit.group_key, unit.trajectory_id, turn_index]
                ir = sample.metadata["native_ir"]
                response_mask = list(span.loss_mask[span.prompt_length:])
                if (list(getattr(sample, "tokens", [])) != list(span.tokens)
                        or getattr(sample, "response_length", span.response_length) != span.response_length
                        or list(getattr(sample, "rollout_log_probs", [])) != list(span.old_logprobs)
                        or list(getattr(sample, "loss_mask", [])) != response_mask):
                    raise ValueError("Slime sample differs from native evidence")
                sample_index = getattr(sample, "index", None)
                if sample_index is None:
                    sample_index = len(data["tokens"])
                data["tokens"].append(list(span.tokens))
                data["response_lengths"].append(span.response_length)
                data["rewards"].append(unit.advantage)
                data["raw_reward"].append(unit.reward)
                data["truncated"].append(int(ir.get("termination") == "budget_truncated"))
                data["sample_indices"].append(sample_index)
                data["rollout_ids"].append(ids[unit.trajectory_id])
                data["loss_masks"].append(response_mask)
                data["rollout_log_probs"].append(list(span.old_logprobs))
                data["rollout_mask_sums"].append(unit.token_count)
                record_turn(ir["turns"][turn_index], list(span.tokens), list(span.old_logprobs), response_mask)
        weight_sum = math.fsum(
            1.0 / (group.group_size * unit.token_count)
            for unit in group.trajectories
            for span in unit.turns
            for _ in range(span.response_length)
        )
        if not math.isclose(weight_sum, 1.0, rel_tol=1e-7, abs_tol=1e-9):
            raise ValueError(f"native trajectory weights must sum to one per group, got {weight_sum}")
    if any(not finite(data["rewards"][index]) for index in range(len(data["rewards"]))):
        raise ValueError("nonfinite native advantage")
    return data
