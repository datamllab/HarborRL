"""Check Slime turn samples without starting Slime or a trainer."""
from types import SimpleNamespace

from harborrl.backends.slime_v032.converter import convert_samples_to_train_data
from harborrl.backends.slime_v032.rollout import to_slime_samples
from harborrl.backends.slime_v032.scheduling import trajectory_ids, validate_native_schedule


def sample_summary(batch, groups, *, real):
    samples = to_slime_samples(batch, groups, sample_factory=SimpleNamespace)
    size = batch.groups[0].group_size
    args = SimpleNamespace(n_samples_per_prompt=size)
    validate_native_schedule(args, len(groups), size)
    rows = []
    for index, (group, trajectories, turns) in enumerate(zip(batch.groups, groups, samples, strict=True)):
        if group.group_size != size:
            raise ValueError("Slime requires a uniform group size")
        ids = trajectory_ids(group.trajectories[0].rollout_id, trajectories)
        units = sorted(group.trajectories, key=lambda unit: ids[unit.trajectory_id])
        expected = ((unit, span) for unit in units for span in unit.turns)
        for sample, (unit, span) in zip(turns, expected, strict=True):
            metadata = sample.metadata
            if (sample.index != len(rows) or sample.group_index != index
                    or sample.rollout_id != ids[unit.trajectory_id]
                    or metadata["native_group_rollout_id"] != unit.rollout_id
                    or metadata["native_ir"]["identity"]["trajectory_id"] != unit.trajectory_id
                    or metadata["native_turn"] != span.turn_index
                    or sample.response_length != span.response_length
                    or tuple(sample.tokens) != span.tokens
                    or tuple(sample.loss_mask) != span.loss_mask[span.prompt_length:]
                    or tuple(sample.rollout_log_probs) != span.old_logprobs
                    or sample.reward["score"] != unit.reward):
                raise ValueError("Slime turn differs from native evidence")
            rows.append({"index": sample.index, "group_index": index, "rollout_id": sample.rollout_id,
                         "trajectory_id": unit.trajectory_id, "turn": span.turn_index,
                         "tokens": len(sample.tokens), "response_length": sample.response_length,
                         "mask_sum": sum(sample.loss_mask), "reward": unit.reward})
    # The training converter deliberately rejects synthetic traces, including replay.
    if real:
        data = convert_samples_to_train_data(args, samples)
        if data["rollout_ids"] != [row["rollout_id"] for row in rows]:
            raise ValueError("Slime training rollout IDs differ from turn samples")
    return {"sample_count": len(rows), "samples": rows, "training_data_validated": real}
