"""Training GPU counts are job totals. Slime places actors and engines per host."""

TOPOLOGY_FIELDS = {'num_nodes', 'gpus_per_node'}
GPU_COUNTS = {'num_gpus', 'actor_gpus', 'rollout_gpus',
              'actor_tensor_parallel_size', 'rollout_gpus_per_engine'}
GPU_FIELDS = GPU_COUNTS | TOPOLOGY_FIELDS | {'layout'}


def local_gpus(deployment):
    return deployment.get('gpus_per_node', deployment['num_gpus'])


def validate_gpu_layout(d):
    """Validate both schema-2 backends and return Slime's per-node counts."""
    topology = TOPOLOGY_FIELDS.intersection(d)
    if topology and topology != TOPOLOGY_FIELDS:
        raise ValueError('deployment.num_nodes and deployment.gpus_per_node must be set together')
    for key in GPU_COUNTS | topology:
        if type(d.get(key)) is not int or d[key] <= 0:
            raise ValueError(f'deployment.{key} must be a positive integer')
    nodes, per_node = d.get('num_nodes', 1), local_gpus(d)
    total, actor, rollout = d['num_gpus'], d['actor_gpus'], d['rollout_gpus']
    if nodes not in (1, 2, 4):
        raise ValueError('deployment.num_nodes supports only 1, 2 or 4 homogeneous nodes')
    if nodes == 4 and (per_node, d['actor_tensor_parallel_size'], d['rollout_gpus_per_engine']) != (8, 4, 4):
        raise ValueError('four-node deployment requires 8 GPUs per node, actor TP4 and two 4-GPU engines per node')
    if nodes * per_node != total:
        raise ValueError('deployment.num_nodes * deployment.gpus_per_node must equal deployment.num_gpus')
    if d['layout'] == 'colocate':
        if not actor == rollout == total:
            raise ValueError('colocate GPU counts must match: actor_gpus = rollout_gpus = num_gpus')
        local_actor = local_rollout = per_node
    elif d['layout'] == 'split':
        if nodes > 1:
            raise ValueError('multi-node training requires deployment.layout=colocate')
        if actor + rollout > total:
            raise ValueError(f'GPU budget exceeded: split placement needs {actor + rollout} GPUs, configured '
                             f'NUM_GPUS budget is {total} (deployment.actor_gpus + deployment.rollout_gpus '
                             '> deployment.num_gpus)')
        local_actor, local_rollout = actor, rollout
    else:
        raise ValueError('layout must be split or colocate')
    if local_actor % d['actor_tensor_parallel_size']:
        raise ValueError('actor GPUs per node must be divisible by deployment.actor_tensor_parallel_size')
    if local_rollout % d['rollout_gpus_per_engine']:
        raise ValueError('rollout GPUs per node must be divisible by deployment.rollout_gpus_per_engine')
    return nodes, per_node, local_actor
