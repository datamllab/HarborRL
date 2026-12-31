"""Admission and launch settings for a shared-filesystem Hub training run."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

from harborrl.config import ROOT
from harborrl.deployment import schema
from harborrl.deployment.hub_protocol import GPU_TASK_ID, MAX_BATCH_SIZE, RUN_ID, wait_seconds
from harborrl.trajectories.native import encode, read_json


@dataclass(frozen=True)
class HubAssignment:
    run_id: str
    task_id: str
    deployment_file: Path

    def __post_init__(self):
        if not isinstance(self.run_id, str) or not RUN_ID.fullmatch(self.run_id):
            raise ValueError('invalid Hub run_id')
        if not isinstance(self.task_id, str) or not GPU_TASK_ID.fullmatch(self.task_id):
            raise ValueError('invalid Hub GPU task_id')


def read_hub_token(manager):
    path = Path(manager['run_token_file'])
    try:
        if not path.is_file() or (os.name == 'posix' and path.stat().st_mode & 0o077):
            raise ValueError('Hub requires a private manager.run_token_file')
        token = path.read_text(encoding='ascii').strip()
    except (OSError, UnicodeError):
        raise ValueError('cannot read manager.run_token_file') from None
    if not token or not token.isprintable():
        raise ValueError('empty or invalid Hub token')
    return token


def checked_deployment(plan, deployment_file):
    """Resolve the deployment independently on each side of the queue."""
    if not deployment_file or deployment_file == 'embedded-local':
        raise ValueError('Hub runs require an explicit deployment file')
    deployment, source = schema.load_deployment(deployment_file)
    if encode(schema.summary(deployment, source)) != encode(plan.get('deployment')):
        raise ValueError('Hub deployment differs from the frozen plan')
    manager, gpu = deployment['manager'], deployment['gpu_target']
    storage, rollout = deployment['storage'], deployment['rollout']
    if (manager['mode'] != 'hub' or gpu['transport'] != 'http_pull'
            or rollout['provider'] != 'hub_pull' or rollout['workers']
            or manager.get('gateway_shards') or manager.get('gateway_hosts')):
        raise ValueError('Hub training requires http_pull and hub_pull without SSH workers or gateway shards')
    if (storage['mode'] != 'shared_fs' or not all(storage[key] for key in
            ('manager_writable', 'gpu_writable', 'worker_writable'))
            or storage['run_root'] != plan['config']['output']['root'] or gpu['source_dir'] != str(ROOT)):
        raise ValueError('Hub training requires shared_fs with matching run root and checkout paths')
    member = next((item for item in manager['gpu_pool'] if item['id'] == gpu['id']), None)
    if (not member or member.get('pull_url') != manager['hub_url']
            or any(member.get(key) != gpu.get(key) for key in
                ('transport', 'source_dir', 'train_python', 'expected_gpus', 'environment_file'))):
        raise ValueError('Hub GPU pool entry differs from gpu_target or manager.hub_url')
    for _, message in schema.training_conflicts(plan['config'], deployment):
        raise ValueError(message)
    return deployment


def checked_plan(plan, deployment_file):
    """Rebuild the complete launch, including the shell command and both task locks."""
    from harborrl.backends.slime_v032.config import _resolve
    from harborrl.tasks.plan import bind_deployment

    deployment = checked_deployment(plan, deployment_file)
    config = plan['config']
    if config['execution']['backend'] != 'harbor_job' or not config['gateway']['audited_raw_logprobs']:
        raise ValueError('Hub training requires harbor_job with audited raw logprobs')
    if not plan.get('native_tasks', {}).get('deployment_digest'):
        raise ValueError('missing Hub deployment or native task lock')
    # The submitter interpreter is evidence only. The GPU uses its own trusted interpreter.
    python = plan['command'][0]
    if not isinstance(python, str) or not Path(python).is_absolute():
        raise ValueError('invalid Hub plan interpreter')
    expected, _ = _resolve(config, plan['environment'], python)
    bind_deployment(expected, plan['deployment'])
    if encode(expected) != encode(plan):
        raise ValueError('Hub plan differs from its locked native launch')
    return expected, deployment


def rollout_environment(plan, deployment, *, run_id=None):
    """Pin only supported rollout settings. Never source an environment file as code."""
    manager, gpu = deployment['manager'], deployment['gpu_target']
    config = plan['config']
    settings = {
        'HARBORRL_HUB_URL': manager['hub_url'],
        'HARBORRL_HUB_TOKEN_FILE': manager['run_token_file'],
        'HARBORRL_HUB_HF_CKPT': config['model']['checkpoint'],
        'HARBORRL_HUB_MODEL_TAG': config['model']['args_file'],
        'HARBORRL_HUB_TOKENIZER_DIGEST': config['gateway']['tokenizer_digest'],
        'HARBORRL_HUB_TEMPLATE_DIGEST': config['gateway']['template_digest'],
        'HARBORRL_HUB_MAX_OUTPUT_TOKENS': str(config['sampling']['max_tokens']),
        'HARBORRL_HUB_MAX_CONTEXT': str(config['sampling']['max_context']),
    }
    filename = gpu.get('environment_file') or os.environ.get('HARBORRL_HUB_ENV_FILE')
    extra = read_json(filename) if filename else {}
    if not isinstance(extra, dict):
        raise ValueError('Hub environment file must be a JSON object')
    endpoint = 'HARBORRL_HUB_SERVING_ENDPOINT'
    # Four-node Slime chooses a live router after Ray placement. It is unknown to the submitter.
    if config['deployment'].get('num_nodes') != 4:
        settings[endpoint] = schema._plain_origin(os.environ.get(endpoint) or extra.get(endpoint), endpoint)
    identity = {'RUN_ID': run_id, 'RUN_NAME': run_id, 'HARBORRL_HUB_RUN_ID': run_id,
                'RUN_DIR': str(Path(deployment['storage']['run_root']) / 'training' / run_id) if run_id else None}
    for source in (extra, os.environ):
        for key, value in {**settings, **identity, 'HARBORRL_HUB_ENV_FILE': filename}.items():
            if source.get(key) and str(source[key]) != value:
                raise ValueError(f'{key} conflicts with the Hub run')
        if ((source.get('HARBORRL_ROLLOUT_MODE') or 'hub') != 'hub'
                or any(source.get(key) for key in ('HARBORRL_ROLLOUT_SERVICE_URL', 'HARBORRL_HUB_TASK_PATH_MAP',
                                                   'HARBORRL_HUB_TOKEN'))):
            raise ValueError('incompatible Hub rollout settings')
    for key in ('HARBORRL_HUB_ROLLOUT_TIMEOUT_S', 'HARBORRL_HUB_STATUS_WAIT_S', 'HARBORRL_HUB_SUBMIT_BATCH_SIZE'):
        value = os.environ.get(key, extra.get(key))
        if value is None:
            continue
        if key.endswith('BATCH_SIZE'):
            if not str(value).isdecimal() or not 1 <= int(value) <= MAX_BATCH_SIZE:
                raise ValueError('invalid Hub batch size')
        elif key.endswith('WAIT_S'):
            wait_seconds(value)
        elif not math.isfinite(float(value)) or float(value) <= 0:
            raise ValueError('invalid Hub rollout timeout')
        settings[key] = str(value)
    # Ray forwards HARBORRL_* and RUN_ID. Do not let a second file lookup or a
    # pre-existing service setting override the validated values on the raylet.
    return {**settings, 'TRAIN_PYTHON': gpu['train_python'], 'HARBORRL_HUB_ENV_FILE': '',
            'HARBORRL_ROLLOUT_SERVICE_URL': '', 'HARBORRL_HUB_TASK_PATH_MAP': ''}
