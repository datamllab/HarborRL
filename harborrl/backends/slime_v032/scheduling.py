"""Bridge native GRPO groups to Slime's trajectory-based step scheduler."""
import os


def uses_math_groups(args):
    """Text math retains group IDs and its original outer loss reduction."""
    converter = getattr(args, 'custom_convert_samples_to_train_data_path', None)
    if converter:
        return converter == 'harborrl.backends.slime_v032.math_rollout.convert_samples_to_train_data'
    backend = os.environ.get('HARBORRL_EXECUTION_BACKEND')
    return backend == 'text_math' if backend else bool(os.environ.get('HARBORRL_MATH_ALGORITHM'))


def slot_order(ir):
    slot = ir['identity']['slot_id']
    try:
        return (0, int(slot), slot)
    except ValueError:
        return (1, 0, slot)


def trajectory_ids(group_id, trajectories):
    """Assign a dense block per group. Slot names need only be unique within a group."""
    base = group_id * len(trajectories)
    return {ir['identity']['trajectory_id']: base + rank
            for rank, ir in enumerate(sorted(trajectories, key=slot_order))}


def validate_native_schedule(args, group_count, group_size):
    """Validate the complete batch before Slime can split a group or drop a tail."""
    expected = getattr(args, 'rollout_batch_size', None)
    if expected is not None and (type(expected) is not int or expected != group_count):
        raise ValueError('native rollout batch must contain exactly rollout_batch_size groups')
    if type(group_count) is not int or group_count < 1 or type(group_size) is not int or group_size < 2:
        raise ValueError('native scheduling requires complete groups of at least two trajectories')
    if getattr(args, 'calculate_per_token_loss', False):
        raise ValueError('native GRPO requires trajectory averaging')
    steps = getattr(args, 'num_steps_per_rollout', None)
    size = getattr(args, 'global_batch_size', None)
    total = group_count * group_size
    if steps is not None:
        if type(steps) is not int or steps < 1 or group_count % steps:
            raise ValueError('num_steps_per_rollout must divide the number of complete native groups')
        if size is None:
            size = total // steps
        elif size != total // steps:
            raise ValueError('global_batch_size conflicts with num_steps_per_rollout')
    if size is not None and (type(size) is not int or size < 1 or size % group_size or total % size):
        raise ValueError('global_batch_size must cover complete native groups without a dropped tail')
