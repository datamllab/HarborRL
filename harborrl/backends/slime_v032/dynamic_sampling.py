"""Bounded, same-generation selection for native centered GRPO."""
from __future__ import annotations

import json
import logging
import os
import re
from copy import deepcopy

from harborrl.backends.slime_v032.scheduling import uses_math_groups
from harborrl.backends.slime_v032.versions import lock_policy_version
from harborrl.export.native import export_training_batch
from harborrl.profiling import Span, emit_event
from harborrl.rollout.generations import GenerationJournal, GenerationPolicy
from harborrl.rollout.runtime import task_entry
from harborrl.trajectories.native import RewardProfile, digest, publish

BUDGET_ENV = 'HARBORRL_NATIVE_DYNAMIC_SAMPLING_MAX_EXTRA_GROUPS'
logger = logging.getLogger(__name__)


def extra_groups(args):
    value = os.environ.get(BUDGET_ENV, '0')
    if not re.fullmatch(r'0|[1-9][0-9]*', value):
        raise ValueError(f'{BUDGET_ENV} must be a nonnegative decimal integer')
    budget = int(value)
    if budget and (uses_math_groups(args) or getattr(args, 'advantage_estimator', 'grpo') != 'grpo'):
        raise ValueError('native dynamic sampling requires GRPO')
    return budget


def freeze_candidates(data_source, count, size):
    """Reserve the entire prefix once. Only dispatch enough to fill the deficit."""
    with Span('rollout.data_fetch'):
        groups = [list(group) for group in data_source.get_samples(count)]
    if len(groups) != count or any(len(group) != size for group in groups):
        raise ValueError('incomplete dynamic sampling candidate pool')
    seen, sample_ids = set(), set()
    candidates = []
    for group in groups:
        index = getattr(group[0], 'group_index', None)
        if (type(index) is not int or index < 0 or index in seen
                or any(type(getattr(s, 'group_index', None)) is not int or s.group_index != index for s in group)
                or len({id(sample) for sample in group}) != size):
            raise ValueError('invalid or duplicate candidate group identity')
        seen.add(index)
        tasks = [task_entry(sample) for sample in group]
        prompt = getattr(group[0], 'prompt', None)
        if (any(task != tasks[0] for task in tasks[1:])
                or any(getattr(sample, 'prompt', None) != prompt for sample in group)):
            raise ValueError('dynamic sampling group mixes prompts or task locks')
        if any(not isinstance(tasks[0][key], str) or not tasks[0][key].strip()
               for key in ('id', 'revision', 'path', 'task_digest')):
            raise ValueError('invalid native task lock')
        indexes = [getattr(sample, 'index', None) for sample in group]
        if any(i is not None for i in indexes):
            for i in indexes:
                if type(i) is not int or i < 0 or i in sample_ids:
                    raise ValueError('invalid or duplicate candidate sample index')
                sample_ids.add(i)
        candidates.append({'group_index': index, 'tasks': tasks, 'slots': [str(i) for i in range(size)],
                           'sample_indices': indexes, 'prompt_sha256': digest(prompt),
                           'reward_digest': RewardProfile(**tasks[0]['reward_profile']).digest})
    return deepcopy(groups), deepcopy(candidates)


def validate_wave(irs, candidates, rollout_id, generation, version, size, seen, run_id, sampling):
    """Audit even rejected groups, including identities from previous waves."""
    identities = GenerationJournal.validate_result(
        irs, {'groups': candidates}, rollout_id, generation, version)
    batch = export_training_batch(irs, group_size=size)
    for candidate, group, ids in zip(candidates, irs, identities, strict=True):
        for ir, identity in zip(group, ids, strict=True):
            if ir.get('readiness') != 'RL_READY' or ir.get('integrity_errors') != []:
                raise ValueError('invalid dynamic sampling trajectory')
            if (identity['run_id'] != run_id or identity['reward_digest'] != candidate['reward_digest']
                    or identity['sampling_digest'] != sampling):
                raise ValueError('trajectory escaped the frozen run, reward or sampling profile')
            for field in ('trajectory_id', 'attempt_id'):
                key = (field, identity[field])
                if key in seen:
                    raise ValueError(f'duplicate {field} across dynamic sampling groups')
                seen.add(key)
    return batch


async def generate(args, rollout_id, data_source, budget, sampling, version, runner, confirm, finalize):
    """The journal commits only after export and Slime output construction succeed."""
    target, size = args.rollout_batch_size, args.n_samples_per_prompt
    settings = json.loads(os.environ.get('HARBORRL_NATIVE_GENERATION_POLICY', '{}'))
    # Hub submits exactly one attempt per slot. A smaller configured infrastructure
    # budget must also bound the candidate prefix, without splitting a group.
    policy = GenerationPolicy(**settings)
    capacity = min(target + budget, policy.max_attempts_per_rollout // size)
    journal = GenerationJournal(os.environ['RUN_DIR'], policy)
    root = journal.root / f'rollout-{rollout_id}'
    if root.exists():
        raise ValueError('rollout generation already exists; use a fresh run protocol')
    run_id = os.environ.get('RUN_ID')
    if not run_id:
        raise ValueError('native dynamic sampling requires RUN_ID')
    if capacity < target:
        raise ValueError('generation attempt budget cannot cover one complete rollout batch')
    groups, candidates = freeze_candidates(data_source, capacity, size)
    inputs = {'sampling': sampling, 'run_id': run_id, 'target_groups': target,
              'max_extra_groups': budget, 'candidates': candidates}
    sampling_digest = digest(sampling)
    output = None

    async def run(generation):
        nonlocal output
        selected, decisions, seen = [], [], set()
        attempted = filtered = exhausted = 0
        try:
            while len(selected) < target:
                start = attempted
                attempted = min(start + target - len(selected), len(groups))
                if start == attempted:
                    exhausted = 1
                    raise RuntimeError(f'dynamic sampling budget exhausted after {attempted} groups, '
                                       f'kept {len(selected)} of {target}')
                # Native dispatch mutates samples. Never let retries see those bindings.
                wave = deepcopy(groups[start:attempted])
                irs = await runner(args, wave, version)
                batch = validate_wave(irs, candidates[start:attempted], rollout_id, generation,
                                      version, size, seen, run_id, sampling_digest)
                for group, units in zip(irs, batch.groups, strict=True):
                    # Use the exact float rewards emitted by the training exporter.
                    keep = len({unit.reward for unit in units.trajectories}) > 1
                    decisions.append({'group_id': group[0]['identity']['group_id'], 'kept': keep,
                                      'identities': [ir['identity'] for ir in group], 'sha256': digest(group)})
                    if keep:
                        selected.append(group)
                    else:
                        filtered += 1
        finally:
            metrics = {'dynamic_sampling_attempted': attempted, 'dynamic_sampling_filtered': filtered,
                       'dynamic_sampling_kept': len(selected), 'dynamic_sampling_exhausted': exhausted}
            logger.info('dynamic sampling rollout=%s generation=%s %s', rollout_id, generation, metrics)
            emit_event('rollout.dynamic_sampling', attributes=metrics)
            publish(root / f'generation-{generation}' / 'dynamic-sampling.json',
                    {'metrics': metrics, 'decisions': decisions})
        output = finalize(selected, version, metrics)
        await confirm(version)
        if lock_policy_version(args) != version:
            raise ValueError('policy lock changed before dynamic sampling selection')
        if [digest(group) for group in selected] != [item['sha256'] for item in decisions if item['kept']]:
            raise ValueError('selected trajectories changed before export')
        return selected

    await journal.execute(rollout_id, inputs, version, run)
    return output
