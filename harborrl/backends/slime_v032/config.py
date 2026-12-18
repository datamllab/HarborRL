"""Schema-2 to official Slime launch mapping; no live probes."""
import json
import os
import sys
from copy import deepcopy
from dataclasses import asdict

from harborrl.profiling.config import launch_environment

CONFIG_ENV = {
    "HF_CKPT": ("model", "checkpoint"),
    "REF_LOAD": ("model", "reference"),
    "MODEL_ARGS_FILE": ("model", "args_file"),
    "MODEL_TAG": ("model", "args_file"),
    "NUM_ROLLOUT": ("training", "num_rollout"),
    "SAVE_INTERVAL": ("training", "save_interval"),
    "MAX_TOKENS_PER_GPU": ("training", "max_tokens_per_gpu"),
    "MAX_CKPT_KEEP": ("training", "max_ckpt_keep"),
    "LR": ("training", "learning_rate"),
    "ROLLOUT_BATCH_SIZE": ("sampling", "groups_per_batch"),
    "N_SAMPLES": ("sampling", "group_size"),
    "ROLLOUT_MAX_RESPONSE_LEN": ("sampling", "max_tokens"),
    "ROLLOUT_MAX_CONTEXT_LEN": ("sampling", "max_context"),
    "NUM_GPUS": ("deployment", "num_gpus"),
    "ACTOR_GPUS": ("deployment", "actor_gpus"),
    "ROLLOUT_GPUS": ("deployment", "rollout_gpus"),
    "TP_SIZE": ("deployment", "actor_tensor_parallel_size"),
    "ROLLOUT_NUM_GPUS_PER_ENGINE": ("deployment", "rollout_gpus_per_engine"),
    "HARBORRL_GPU_LAYOUT": ("deployment", "layout"),
    "HARBORRL_NATIVE_RUNNER_PYTHON": ("harbor", "python"),
    "HARBORRL_NATIVE_PROFILE": ("harness", "profile"),
    "HARBORRL_NATIVE_CATALOG": ("tasks", "catalog"),
    "HARBORRL_NATIVE_GATEWAY_HOST": ("gateway", "host"),
    "HARBORRL_NATIVE_GATEWAY_PORT": ("gateway", "port"),
    "HARBORRL_NATIVE_GATEWAY_URL": ("gateway", "advertised_url"),
    "HARBORRL_NATIVE_TOKENIZER_DIGEST": ("gateway", "tokenizer_digest"),
    "HARBORRL_NATIVE_TEMPLATE_DIGEST": ("gateway", "template_digest"),
    "HARBORRL_NATIVE_MAX_ATTEMPTS": ("sampling", "max_attempts"),
    "RUNS_ROOT": ("output", "root"),
}


POLICY_ENV = 'HARBORRL_NATIVE_GENERATION_POLICY'
WORKER_ENV = 'HARBORRL_NATIVE_TASK_WORKER_OVERRIDES'


def _generation_policy(raw, sampling):
    from harborrl.rollout.generations import GenerationPolicy
    from harborrl.tasks.locks import strict_json

    try:
        policy = GenerationPolicy(**strict_json(raw))
    except (TypeError, ValueError) as exc:
        raise ValueError(f'invalid {POLICY_ENV}: {exc}') from exc
    if (sampling.get('dynamic_sampling_max_extra_groups', 0)
            and policy.max_attempts_per_rollout < sampling['groups_per_batch'] * sampling['group_size']):
        raise ValueError(f'{POLICY_ENV} attempt budget cannot cover one complete rollout batch')
    return asdict(policy)


def launch_plan(config):
    plan, _ = _resolve(config, os.environ, sys.executable)
    return plan


def _resolve(config, settings, python):
    from harborrl.backends.slime_v032.versions import runtime_contract_id
    from harborrl.config import ROOT
    from harborrl.config.native import load_profile, validate
    from harborrl.math_registry import select_math
    from harborrl.tasks.locks import strict_json
    from harborrl.tasks.plan import task_identity

    config = validate(deepcopy(dict(config)), ROOT / "config.yaml")
    profile = load_profile(config)
    selection = select_math(config)
    entries = selection.task.adapter.catalog(config)
    policy = _generation_policy(settings.get(POLICY_ENV, '{}'), config['sampling'])
    runtime = config['harbor'].get('environment', {'runtime': 'docker'})
    sandbox = None
    if runtime['runtime'] == 'sandbox':
        from harborrl.rollout.harbor_job.sandbox_config import (
            load_sandbox,
            task_binding,
        )
        sandbox = load_sandbox(runtime['config'])
        if sandbox['installation'] and sandbox['installation']['version'] != profile['cli_version']:
            raise ValueError('sandbox installation version differs from harness profile')
        budget = sum(profile[k] for k in ('agent_timeout_sec', 'setup_timeout_sec', 'verifier_timeout_sec'))
        if sandbox['lifecycle_minutes'] * 60 <= budget + sandbox['create_timeout_s'] + 2 * sandbox['cleanup_timeout_s']:
            raise ValueError('sandbox lifecycle must cover setup, agent, verifier and cleanup budgets')
        for entry in entries:
            task_binding(sandbox, entry['path'])
    c = config
    try:
        overrides = strict_json(settings.get(WORKER_ENV, '{}'))
        valid_workers = set(c['harbor']['workers'])
        if (not isinstance(overrides, dict) or any(not isinstance(key, str) or not isinstance(value, str) or value not in valid_workers
                                                   for key, value in overrides.items())):
            raise ValueError
    except (TypeError, ValueError) as exc:
        raise ValueError(f'invalid {WORKER_ENV}') from exc
    environment = {
        **launch_environment(config),
        **{name: c[section][field] for name, (section, field) in CONFIG_ENV.items()},
        'DATASET': selection.task.id, 'ALGO': selection.algorithm.id,
        'HARNESS_OPTION': f"native-{selection.harness.id.replace('_', '-')}",
        'TRAIN_PYTHON': python,
        'HARBORRL_STRUCTURED_LAUNCH': '1', 'HARBORRL_VERIFY_POLICY_POOL': '1',
        'HARBORRL_SKIP_GLOBAL_CLEANUP': '1', 'SLIME_RAY_PLACEMENT_GPU_PROBE': '1',
        'PYTORCH_CUDA_ALLOC_CONF': ('max_split_size_mb:2048' if c['deployment']['layout'] == 'colocate'
                                    else 'max_split_size_mb:2048,expandable_segments:True'),
        'HARBORRL_EXECUTION_BACKEND': 'harbor_job',
        'HARBORRL_NATIVE_ROLLOUT': '1',
        'HARBORRL_NATIVE_SLIME_CONTRACT': runtime_contract_id(c['training']['backend_contract']),
        'HARBORRL_NATIVE_RUNNER_WORKERS': json.dumps(c['harbor']['workers']),
        WORKER_ENV: json.dumps(overrides, sort_keys=True),
        POLICY_ENV: json.dumps(policy, sort_keys=True),
        'HARBORRL_NATIVE_AUDITED_LOGPROBS': str(int(c['gateway']['audited_raw_logprobs'])),
        'HARBORRL_NATIVE_DRAIN_TIMEOUT': '30',
        'WANDB_ENABLE': '0',
        'HARBORRL_CONSISTENCY': json.dumps(c['consistency'], sort_keys=True),
        'HARBORRL_CONSISTENCY_MODE': c['consistency']['mode'],
    }
    environment['HARBORRL_NATIVE_RUNNER_TRANSPORT'] = c['harbor'].get('runner_transport', 'ssh')
    if 'dynamic_sampling_max_extra_groups' in c['sampling']:
        environment['HARBORRL_NATIVE_DYNAMIC_SAMPLING_MAX_EXTRA_GROUPS'] = c['sampling']['dynamic_sampling_max_extra_groups']
    if c['training'].get('seed') is not None:
        environment['HARBORRL_TRAINING_SEED'] = c['training']['seed']
    if c['training'].get('resume') is not None:
        environment['RESUME_LOAD'] = c['training']['resume']
    if sandbox is not None:
        environment['HARBORRL_NATIVE_SANDBOX'] = json.dumps(sandbox, sort_keys=True)
    components = selection.asdict()
    plan = {'config': config, 'math': components,
            'native_tasks': task_identity(config, entries, components, profile, policy, overrides, sandbox),
            'command': [python, '-m', 'harborrl.platform.native_train'],
            'environment': {key: str(value) for key, value in environment.items()},
            'training_command': ['bash', str(ROOT / 'harborrl/platform/slime_train.sh')],
            'required_services': ['GPU Ray / SGLang / Messages Gateway',
                                  'Sandbox / Harbor runner' if sandbox else 'external CPU Harbor Docker workers'],
            'launcher': f"native {selection.harness.display_name} → Messages Gateway → "
                        f"{selection.task.display_name} verifier → "
                        f"{selection.algorithm.display_name}",
            'layout': {'mode': config['deployment']['layout'], 'offload': config['deployment']['layout']=='colocate'}}
    return plan, entries


def replay_catalog(plan):
    """Revalidate the lock before probing or materializing, using only frozen settings."""
    from harborrl.tasks.catalog import catalog
    from harborrl.tasks.plan import bind_deployment
    from harborrl.trajectories.native import encode

    config = plan['config']
    if 'native_tasks' not in plan:
        # Unversioned plans predate both the task identity and generation policy.
        if POLICY_ENV in plan.get('environment', {}):
            raise ValueError('missing native task identity')
        return catalog(config)
    identity = plan['native_tasks']
    if not isinstance(identity, dict) or identity.get('schema_version') != 1:
        raise ValueError('invalid native task identity')
    command = plan.get('command')
    if not isinstance(command, list) or not command or not isinstance(plan.get('environment'), dict):
        raise ValueError('invalid native launch plan')
    expected, entries = _resolve(config, plan['environment'], command[0])
    if 'deployment_digest' in identity:
        if not plan.get('deployment'):
            raise ValueError('missing frozen deployment')
        bind_deployment(expected, plan['deployment'])
    if encode(expected['native_tasks']) != encode(identity):
        raise ValueError('native task identity or site changed since plan creation')
    if any(expected[key] != plan.get(key) for key in ('config', 'math', 'command', 'environment')):
        raise ValueError('native plan configuration, components or environment changed since plan creation')
    return entries


def field_usage():
    """Account for every schema-2 field, including non-environment consumers."""
    usage = {}
    from harborrl.profiling.config import DEFAULTS as PROFILING_DEFAULTS
    usage.update({f'profiling.{key}': ['environment:HARBORRL_PROFILING'] for key in PROFILING_DEFAULTS})
    from harborrl.consistency.config import DEFAULTS
    usage.update({f'consistency.{key}': ['environment:HARBORRL_CONSISTENCY'] for key in DEFAULTS})
    for name, (section, field) in CONFIG_ENV.items():
        usage.setdefault(f"{section}.{field}", []).append(f"environment:{name}")
    usage.update({
        "execution.backend": ["schema:harbor_job"],
        "tasks.ids": ["preflight:catalog selection", "materialize:native tasks"],
        "sampling.dynamic_sampling_max_extra_groups": ["environment:HARBORRL_NATIVE_DYNAMIC_SAMPLING_MAX_EXTRA_GROUPS"],
        "harness.name": ["schema:claude_code", "runner:Claude Code"],
        "harbor.version": ["preflight:worker runtime version"],
        "training.backend_contract": ["environment:HARBORRL_NATIVE_SLIME_CONTRACT", "preflight:backend hooks"],
        "training.seed": ["environment:HARBORRL_TRAINING_SEED"],
        "training.export_hf": ["run_environment:SAVE_HF"],
        "training.resume": ["environment:RESUME_LOAD"],
        "harbor.workers": ["environment:HARBORRL_NATIVE_RUNNER_WORKERS", "preflight:worker probe"],
        "harbor.runner_transport": ["environment:HARBORRL_NATIVE_RUNNER_TRANSPORT"],
        "harbor.environment": ["environment:HARBORRL_NATIVE_SANDBOX", "runner:environment"],
        "gateway.audited_raw_logprobs": ["environment:HARBORRL_NATIVE_AUDITED_LOGPROBS"],
    })
    return usage
