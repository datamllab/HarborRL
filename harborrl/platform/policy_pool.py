"""Small, dependency-free contract for a synchronized inference pool."""
import json
import os
import time
from collections import Counter
from urllib.parse import urlsplit
from pathlib import Path


def validate_engine_urls(urls, count, members=None):
    """Validate managed HTTP origins before using the worker list as a route."""
    if len(urls) != count:
        raise ValueError('unexpected engine count')
    hosts = []
    for url in urls:
        if not isinstance(url, str) or not url.isprintable() or ' ' in url:
            raise ValueError('invalid engine URL')
        parts = urlsplit(url)
        if (not parts.hostname or not parts.port or parts.username is not None
                or url != f'http://{parts.hostname}:{parts.port}'):
            raise ValueError('invalid engine origin')
        hosts.append(parts.hostname)
    if len(set(urls)) != count:
        raise ValueError('duplicate engine URL')
    if members is not None and (len(set(members)) != 4 or Counter(hosts) != {host: 2 for host in members}):
        raise ValueError('expected two engines on each verified Ray member')


def validate_worker_routes(workers, members):
    try:
        urls = [worker['url'].rstrip('/') for worker in workers]
    except (KeyError, AttributeError, TypeError):
        raise ValueError('invalid worker URL') from None
    validate_engine_urls(urls, 8, members)


def validate_pool(states, expected=None):
    if not states or any(not s.get('healthy') or s.get('weight_version') in (None, '') for s in states):
        raise RuntimeError('policy pool contains an unhealthy or unversioned engine')
    endpoints = [s.get('endpoint') for s in states]
    if any(endpoints) and len(set(endpoints)) != len(endpoints):
        raise RuntimeError('policy pool contains duplicate endpoints')
    versions = {str(s['weight_version']) for s in states}
    if len(versions) != 1 or (expected is not None and versions != {str(expected)}):
        raise RuntimeError(f'policy pool version mismatch: {versions}, expected={expected}')
    return versions.pop()


def publish_pool(states, expected=None):
    version = validate_pool(states, expected)
    root = Path(os.environ['RUN_DIR'])
    from harborrl.consistency.sglang import admit_pool
    admit_pool(states, root)
    payload = {'weight_version': version, 'engines': states, 'timestamp': time.time()}
    temp = root / 'policy-pool.tmp'
    temp.write_text(json.dumps(payload) + '\n')
    temp.replace(root / 'policy-pool.json')
    with (root / 'policy-pool-history.jsonl').open('a') as f:
        f.write(json.dumps(payload) + '\n')
    return version
