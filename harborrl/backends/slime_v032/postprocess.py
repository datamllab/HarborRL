"""Defensive actor-side validation for the Slime v0.3.2 adapter."""
from __future__ import annotations

import math
import os
from collections.abc import Sequence

from harborrl.backends.slime_v032.scheduling import uses_math_groups
from harborrl.profiling import profiled

REQUIRED_FIELDS = (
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


def _finite_scalar(value):
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _integer_scalar(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return int(number) if math.isfinite(number) and number.is_integer() else None


def _validate_raw_rewards(data, count):
    # Slime retains the full vector for global statistics. Partition entries
    # are row positions in that vector, not sample IDs or trajectory IDs.
    raw = data['raw_reward']
    if any(not _finite_scalar(value) for value in raw):
        raise ValueError('nonfinite native reward')
    if 'partition' not in data and 'local_raw_reward' not in data:
        if len(raw) != count:
            raise ValueError('native rollout data fields have mismatched sample counts')
        return
    positions, local = data.get('partition'), data.get('local_raw_reward')
    if positions is None or local is None:
        raise ValueError('native shards require both partition and local_raw_reward')
    if getattr(positions, 'ndim', None) == 1 and hasattr(positions, 'tolist'):
        positions = positions.tolist()
    if not isinstance(positions, Sequence) or isinstance(positions, (str, bytes, bytearray)):
        raise ValueError('native partition must be a sequence of row indices')
    if (len(positions) != count or isinstance(local, (str, bytes, bytearray))
            or not hasattr(local, '__len__') or len(local) != count):
        raise ValueError('native rollout data fields have mismatched sample counts')
    seen = set()
    for row, position in enumerate(positions):
        if hasattr(position, 'item'):
            position = position.item()
        if type(position) is not int or not 0 <= position < len(raw) or position in seen:
            raise ValueError(f'invalid native partition index at row {row}')
        seen.add(position)
        if not _finite_scalar(local[row]) or float(local[row]) != float(raw[position]):
            raise ValueError(f'local_raw_reward is nonfinite or disagrees with partition at row {row}')


def _validate_rollout_data(args, rollout_id, rollout_data):
    """Slime ``--rollout-data-postprocess-path`` hook; fail closed on drift."""
    missing = [field for field in REQUIRED_FIELDS if rollout_data.get(field) is None]
    if missing:
        raise ValueError(f"native rollout data is missing standard fields: {missing}")
    count = len(rollout_data["tokens"])
    if any(len(rollout_data[field]) != count for field in REQUIRED_FIELDS if field != 'raw_reward'):
        raise ValueError("native rollout data fields have mismatched sample counts")
    if count < 1:
        raise ValueError("native rollout data is empty")
    _validate_raw_rewards(rollout_data, count)
    teacher = rollout_data.get('teacher_log_probs')
    algorithm = os.environ.get('HARBORRL_MATH_ALGORITHM', 'grpo')
    if algorithm == 'opd':
        if teacher is None or len(teacher) != count:
            raise ValueError('OPD requires teacher scores for every sample')
    elif teacher is not None:
        raise ValueError('GRPO must not consume teacher scores')
    group_size = int(getattr(args, "n_samples_per_prompt", 0))
    if group_size < 2:
        raise ValueError("native training requires a complete group")
    if os.environ.get('HARBORRL_PROCESS_REWARD'):
        import torch
        if algorithm != 'grpo' or teacher is not None:
            raise ValueError('PRM requires GRPO without teacher scores')
        for field in ('advantages', 'returns'):
            values = rollout_data.get(field)
            if values is None or len(values) != count:
                raise ValueError('PRM requires computed token advantages and returns')
            for index, value in enumerate(values):
                if (value.ndim != 1 or value.numel() != rollout_data['response_lengths'][index]
                        or not torch.isfinite(value).all() or value.requires_grad):
                    raise ValueError('PRM advantages and returns must be aligned finite detached token tensors')
    math_groups = uses_math_groups(args)
    trajectory_totals = {}
    rollout_weights = {}
    for index in range(count):
        rid = _integer_scalar(rollout_data["rollout_ids"][index])
        if rid is None or rid < 0:
            raise ValueError("invalid native rollout id")
        response_length = _integer_scalar(rollout_data["response_lengths"][index])
        mask = rollout_data["loss_masks"][index]
        logprobs = rollout_data["rollout_log_probs"][index]
        mask_sum = _integer_scalar(rollout_data["rollout_mask_sums"][index])
        truncated = _integer_scalar(rollout_data["truncated"][index])
        if response_length is None or response_length < 1:
            raise ValueError("invalid native response length")
        if len(mask) != response_length or len(logprobs) != response_length:
            raise ValueError("native response field lengths differ")
        if any(flag not in (0, 1) for flag in mask):
            raise ValueError('Native response masks must be binary')
        if algorithm == 'dapo' and (not all(mask) or mask_sum != response_length):
            raise ValueError('DAPO requires all response tokens and exact per-sample token counts')
        if teacher is not None and (len(teacher[index]) != response_length or any(
                not _finite_scalar(value) or value > 0 for value in teacher[index])):
            raise ValueError('OPD teacher token scores are invalid or misaligned')
        if any(not _finite_scalar(value) for value in logprobs):
            raise ValueError("nonfinite native rollout logprob")
        if not _finite_scalar(rollout_data["rewards"][index]):
            raise ValueError("nonfinite native reward")
        if mask_sum is None or mask_sum < 1 or mask_sum < sum(1 for flag in mask if flag):
            raise ValueError("invalid native rollout mask sum")
        if truncated is None or truncated not in (0, 1):
            raise ValueError("invalid native truncated flag")
        if not math_groups and trajectory_totals.setdefault(rid, mask_sum) != mask_sum:
            raise ValueError(f"inconsistent native rollout mask sum for trajectory {rid}")
        rollout_weights.setdefault(rid, []).append(
            sum(1 for flag in mask if flag) / (group_size * mask_sum)
        )
    # A shard may contain just one turn. Each native ID owns 1/group_size
    # of its group's budget, while text math still sends a whole group per ID.
    budget = 1.0 if math_groups else 1.0 / group_size
    for rid, weights in rollout_weights.items():
        local_weight_sum = math.fsum(weights)
        if not math.isfinite(local_weight_sum) or local_weight_sum > budget + 1e-9:
            raise ValueError(f"native local weights exceed budget for rollout id {rid}: {local_weight_sum}")


@profiled("training.postprocess")
def rollout_data_postprocess(args, rollout_id, rollout_data):
    from harborrl.consistency.config import environment
    if environment()["mode"] == "off":
        return _validate_rollout_data(args, rollout_id, rollout_data)
    from harborrl.consistency.slime import check_training_batch
    return check_training_batch(args, rollout_id, rollout_data, _validate_rollout_data)
