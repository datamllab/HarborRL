"""Attach the single training driver to an explicitly allocated Ray cluster."""
import ipaddress
import os
import re
from pathlib import Path, PurePosixPath


_AUTH_PREFIXES = ('RAY_AUTH_', 'RAY_TOKEN')
JOB_ROUTING = {'SLIME_HOST_IP', 'RAY_TMPDIR', 'NCCL_SOCKET_IFNAME', 'NCCL_SOCKET_FAMILY',
               'NCCL_NET', 'NCCL_IB_DISABLE', 'GLOO_SOCKET_IFNAME'}
_NODE_LOCAL = ('HARBORRL_JOB_NODE_', 'HARBORRL_RAY_', 'HARBORRL_NODE_LOCAL_')


def reject_auth_overrides(environment):
    """A plan cannot redirect Ray's default token lookup."""
    if any(name in JOB_ROUTING or name == 'RAY_ADDRESS' or name.startswith(_NODE_LOCAL)
           for name in map(str.upper, environment)):
        raise ValueError('RAY_ADDRESS and node routing are GPU job settings only')
    if any(name == 'HOME' or name.startswith(_AUTH_PREFIXES) for name in map(str.upper, environment)):
        raise ValueError('RAY_AUTH_MODE and HOME are GPU job settings only. Ray credential overrides are forbidden')


def validate_job_auth():
    # Check names before copying any environment. Only Ray may read the token.
    if any(key.upper().startswith(_AUTH_PREFIXES) and key != 'RAY_AUTH_MODE' for key in os.environ):
        raise ValueError('Ray authentication requires the default token file under HOME. '
                         'Remove token values and custom token paths from the environment')
    mode = os.environ.get('RAY_AUTH_MODE')
    if mode is None:
        return
    if mode != 'token':
        raise ValueError('RAY_AUTH_MODE must be unset or exactly token')
    home = os.environ.get('HOME', '')
    if not (Path(home).is_absolute() or PurePosixPath(home).is_absolute()):
        raise ValueError('RAY_AUTH_MODE=token requires an absolute GPU job HOME')


def _member_ip(host):
    try:
        address = ipaddress.IPv4Address(host)
    except ValueError:
        raise ValueError('invalid Ray member address') from None
    if (str(address) != host or address.is_global or address.is_loopback or address.is_link_local
            or address.is_unspecified or address.is_reserved or address.is_multicast):
        raise ValueError('expected a private, routable Ray member address')


def job_address(nodes=None):
    # Only native GCS addresses. Ray Client and discovery cannot establish that
    # this process runs on the allocated GPU head. Keep the value out of plans.
    address = os.environ.get('RAY_ADDRESS', '')
    match = re.fullmatch(r'([a-zA-Z0-9][a-zA-Z0-9.-]*):([0-9]{1,5})', address)
    if (not match or match[1].lower() in ('auto', 'local') or not 0 < int(match[2]) < 65536):
        raise ValueError('multi-node requires explicit job RAY_ADDRESS=host:port for the prebuilt Ray head')
    if nodes == 4:
        validate_job_auth()
        _member_ip(match[1])
        if (os.environ.get('RAY_AUTH_MODE') != 'token' or os.environ.get('SLIME_HOST_IP') != match[1]
                or not PurePosixPath(os.environ.get('RAY_TMPDIR', '')).is_absolute()):
            raise ValueError('four nodes require RAY_AUTH_MODE=token, absolute RAY_TMPDIR and SLIME_HOST_IP matching the Ray head')
    return address


def rollout_environment(environ, *, tensorboard=False):
    """Forward rollout inputs only. Ray authentication belongs to the job processes."""
    keys = {'RUN_DIR', 'RUN_ID', 'MODEL_TAG', 'MODEL_ARGS_FILE',
            'ROLLOUT_MAX_RESPONSE_LEN', 'ROLLOUT_MAX_CONTEXT_LEN', 'PYTHONPATH'}
    if environ.get('NUM_NODES') in ('2', '4'):
        keys.update({'HF_CKPT', 'SLIME_RAY_PLACEMENT_GPU_PROBE'})
    if tensorboard:
        keys.add('TENSORBOARD_DIR')
    return {key: environ[key] for key in environ
            if key in keys or (key.startswith('HARBORRL_') and not key.startswith(_NODE_LOCAL))}


def check_nodes(nodes, driver_id, num_nodes, gpus_per_node, *, driver_ip=None):
    """Check live physical GPU hosts, not aggregate or currently free resources."""
    if (type(num_nodes) is not int or num_nodes not in (2, 4) or type(gpus_per_node) is not int
            or gpus_per_node < 1 or (num_nodes == 4 and gpus_per_node != 8)):
        raise ValueError('invalid multi-node GPU topology')
    hosts, ids, accelerators, heads = set(), set(), set(), []
    for node in nodes:
        if not node['Alive']:
            continue
        resources = node['Resources']
        count = resources.get('GPU', 0)
        if count == 0 and num_nodes == 2:
            continue
        if type(count) not in (int, float) or count != gpus_per_node:
            raise ValueError('every active Ray GPU node must match deployment.gpus_per_node')
        host, node_id = node.get('NodeManagerAddress'), node.get('NodeID')
        if not host or host in hosts or not node_id or node_id in ids:
            raise ValueError('expected distinct Ray GPU hosts and node IDs')
        hosts.add(host)
        ids.add(node_id)
        types = frozenset(k for k in resources if k.startswith('accelerator_type:'))
        if num_nodes == 4:
            _member_ip(host)
            if len(types) != 1 or 'accelerator_type:' in types:
                raise ValueError('each Ray GPU node must advertise one accelerator type')
        accelerators.add(types)
        if resources.get('node:__internal_head__'):
            if driver_ip is not None and host != driver_ip:
                raise ValueError('Ray head must match the allocated driver address')
            heads.append(node_id)
    if len(hosts) != num_nodes or len(accelerators) != 1:
        raise ValueError(f'expected exactly {num_nodes} homogeneous active Ray GPU nodes')
    if not driver_id or heads != [driver_id]:
        raise ValueError('start one training driver on the allocated GPU Ray head')
    return tuple(sorted(hosts))


def initialize_ray(worker_env):
    """Check the very connection used for placement before Slime creates actors."""
    validate_job_auth()
    import ray

    reject_auth_overrides(worker_env)
    runtime_env = {'env_vars': worker_env}
    nodes = int(os.environ.get('NUM_NODES', '1'))
    if nodes == 1:
        if not ray.is_initialized():
            ray.init(runtime_env=runtime_env)
        return

    if nodes not in (2, 4):
        raise ValueError('expected two or four GPU nodes')
    address = job_address(nodes)
    driver_ip = os.environ['SLIME_HOST_IP'] if nodes == 4 else None
    if ray.is_initialized():
        raise RuntimeError('multi-node driver cannot reuse an unverified Ray connection')
    import torch

    per_node = int(os.environ['GPUS_PER_NODE'])
    if (nodes == 4 and per_node != 8) or torch.cuda.device_count() != per_node:
        raise ValueError('local CUDA device count must match deployment.gpus_per_node on the Ray head')
    try:
        options = {'_node_ip_address': driver_ip} if driver_ip else {}
        ray.init(address=address, runtime_env=runtime_env, logging_level='ERROR', **options)
        live = ray.nodes()
        driver_id = ray.get_runtime_context().get_node_id()
    except Exception:
        # Connection exceptions can include the private address.
        raise RuntimeError('cannot inspect the prebuilt cluster at job RAY_ADDRESS') from None
    hosts = check_nodes(live, driver_id, nodes, per_node, driver_ip=driver_ip)
    if nodes == 4:
        return hosts


def router_endpoint(args):
    """Use Slime's live router, restricted to the verified allocation on four nodes."""
    host, port = args.sglang_router_ip, args.sglang_router_port
    members = getattr(args, 'harborrl_ray_hosts', None)
    if members or getattr(args, 'actor_num_nodes', 1) == 4:
        if (not members or len(set(members)) != 4 or host not in members
                or type(port) is not int or not 1024 <= port <= 65535):
            raise ValueError('serving router is outside the verified Ray allocation')
    return f'http://{host}:{port}'


if __name__ == '__main__':
    # Standalone doctor runs in a short-lived process. Training checks in its
    # own driver instead, without a separate Ray job or a check/use race.
    if os.environ.get('NUM_NODES') not in ('2', '4'):
        raise SystemExit('Ray cluster probe requires an explicit two- or four-node topology')
    import ray
    try:
        initialize_ray({})
    finally:
        ray.shutdown()
