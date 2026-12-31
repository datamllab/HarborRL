"""Read the managed Slime engines once after the last synchronous update."""
import time

from harborrl.platform import policy_pool
from harborrl.trajectories.native import finite, read_json


def _version(value):
    if type(value) not in (int, str) or not str(value).isascii() or not str(value).isdecimal():
        raise ValueError('invalid engine version')
    version = int(value)
    if str(version) != str(value):
        raise ValueError('noncanonical engine version')
    return version


def _previous(root, count, members):
    try:
        record = read_json(root / 'policy-pool.json')
        states = record['engines']
        if (not isinstance(states, list) or not finite(record['timestamp']) or record['timestamp'] <= 0
                or type(record['weight_version']) is not str or any(s['healthy'] is not True for s in states)):
            raise ValueError
        urls = [s['endpoint'] for s in states]
        policy_pool.validate_engine_urls(urls, count, members)
        for state in states:
            _version(state['weight_version'])
        version = policy_pool.validate_pool(states, record['weight_version'])
        return set(urls), _version(version)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, OverflowError):
        raise RuntimeError('final pool invalid previous serving snapshot') from None


def publish_final_pool(args, manager, root, ray_get, *, expected=None, previous_version=None):
    total = getattr(args, 'rollout_num_gpus', None)
    width = getattr(args, 'rollout_num_gpus_per_engine', None)
    if type(total) is not int or type(width) is not int or min(total, width) < 1 or total % width:
        raise RuntimeError('final pool requires a whole number of equally sized engines')
    count = total // width
    members = getattr(args, 'harborrl_ray_hosts', None)
    if getattr(args, 'actor_num_nodes', 1) == 4 and (not members or (total, width) != (32, 4)):
        raise RuntimeError('final pool requires verified four-node membership')
    endpoints, previous = _previous(root, count, members)
    if previous_version is not None and previous != previous_version:
        raise RuntimeError('final pool previous version differs from the trained batch')

    # One wall-clock budget for the manager and all three batches of engine RPCs.
    deadline = time.monotonic() + 30

    def remaining():
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise TimeoutError
        return seconds

    def query(stage, submit):
        try:
            remaining()
            refs = submit()
            result = ray_get(refs, timeout=remaining())
            remaining()
        except TimeoutError:
            raise RuntimeError(f'final pool {stage} timed out') from None
        except Exception:
            # Remote exceptions can include private actor addresses.
            raise RuntimeError(f'final pool {stage} failed') from None
        return result

    snapshot = query('manager lookup', lambda: manager.get_updatable_engines_and_lock.remote())
    if not isinstance(snapshot, tuple) or len(snapshot) != 6:
        raise RuntimeError('final pool unsupported Slime manager snapshot')
    engines, _, _, allocations, _, configs = snapshot
    if not isinstance(engines, list) or len(engines) != count or len({id(e) for e in engines}) != count:
        raise RuntimeError('final pool missing, extra or duplicate engines')
    for values in (allocations, configs):
        if values is not None and (not isinstance(values, (tuple, list)) or len(values) not in (0, count)):
            raise RuntimeError('final pool invalid engine configuration')
    if allocations and any(type(n) is not int or n != width for n in allocations):
        raise RuntimeError('final pool inconsistent GPU allocation')
    if configs and any(config != configs[0] for config in configs):
        raise RuntimeError('final pool inconsistent parallel configuration')

    def batch(stage, request):
        results = query(stage, lambda: [request(engine) for engine in engines])
        if not isinstance(results, list) or len(results) != count:
            raise RuntimeError(f'final pool incomplete {stage} results')
        return results

    urls = batch('URL', lambda e: e.get_url.remote())
    if not all(isinstance(url, str) for url in urls) or set(urls) != endpoints:
        raise RuntimeError('final pool engine membership mismatch')
    health = batch('health', lambda e: e.health_generate.remote(timeout=remaining()))
    if any(ok is not True for ok in health):
        raise RuntimeError('final pool unhealthy engine')
    versions = batch('version', lambda e: e.get_weight_version.remote())
    states = [dict(endpoint=url, healthy=ok, weight_version=v)
              for url, ok, v in zip(urls, health, versions, strict=True)]
    try:
        for value in versions:
            _version(value)
        observed = _version(policy_pool.validate_pool(states, expected))
    except (ValueError, RuntimeError):
        raise RuntimeError('final pool missing, mixed or unexpected versions') from None
    if observed <= previous:
        raise RuntimeError('final pool version did not advance')
    try:
        return policy_pool.publish_pool(states, expected)
    except Exception:
        raise RuntimeError('final pool publication failed') from None
