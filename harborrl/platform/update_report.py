"""Join synchronous actor evidence after Slime's existing weight-sync barrier."""
import logging
import os
from collections import Counter
from uuid import uuid4

from harborrl.profiling.aggregate import atomic_json
from harborrl.trajectories.native import finite, read_json


def _check_strict_backend(args):
    from harborrl.backends.slime_v032.launcher import hook_arguments

    hooks = hook_arguments()
    required = {flag[2:].replace('-', '_'): path for flag, path in zip(hooks[::2], hooks[1::2])}
    required.update(num_steps_per_rollout=1, context_parallel_size=1, pipeline_model_parallel_size=1,
                    update_weights_interval=1, advantage_estimator='grpo')
    if (any(getattr(args, key, None) != value for key, value in required.items())
            or args.release_train or args.use_critic or args.eval_interval is not None):
        raise ValueError('strict_update_check requires the synchronous native Slime GRPO hooks, PP=CP=1 and one step per rollout')


def _read(path, observation, rollout):
    try:
        record = read_json(path)
        if record['observation'] == observation and record['rollout'] == rollout:
            return record
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return {}


def _common_version(ranks, field):
    versions = {rank.get(field) for rank in ranks}
    if len(versions) == 1:
        value = versions.pop()
        if type(value) is int and value >= 0:
            return value
    return None


def _placement(ranks, world, tp, dp, four):
    if not world or len(ranks) != world or world != tp * dp:
        return False
    coordinates, hosts = set(), {}
    for rank in ranks:
        if (rank.get('world'), rank.get('tp'), rank.get('dp')) != (world, tp, dp):
            return False
        t, d = rank.get('tp_rank'), rank.get('dp_rank')
        if type(t) is not int or type(d) is not int or not 0 <= t < tp or not 0 <= d < dp:
            return False
        coordinates.add((t, d))
        if four:
            node = rank.get('node')
            if type(node) is not int or hosts.setdefault(d, node) != node:
                return False
    return len(coordinates) == world and (not four or Counter(hosts.values()) == {i: 2 for i in range(4)})


def _step(ranks, index, covered, strict):
    rows = [rank['steps'][index] for rank in ranks if len(rank['steps']) > index]
    norms = [row['grad_norm'] for row in rows if finite(row.get('grad_norm')) and row['grad_norm'] >= 0]
    samples = [row['sample'] for row in rows if row.get('sample')]
    result = {'optimizer_calls': len(rows), 'optimizer_successes': sum(row.get('success') is True for row in rows),
              'grad_norm_min': min(norms, default=None), 'grad_norm_max': max(norms, default=None),
              'tokens': None, 'nonzero_advantage_tokens': None,
              'sampled_ranks': len(samples), 'changed_ranks': sum(s['changed'] > 0 for s in samples),
              'active_changed_ranks': sum(s['active_changed'] > 0 for s in samples)}
    # TP peers see the same tokens. Require agreement, then sum each DP shard once.
    counts = {}
    if covered and len(rows) == len(ranks):
        for rank, row in zip(ranks, rows, strict=True):
            pair = row.get('tokens'), row.get('nonzero_advantage_tokens')
            if (any(type(n) is not int for n in pair) or not 0 <= pair[1] <= pair[0]
                    or counts.setdefault(rank['dp_rank'], pair) != pair):
                break
        else:
            result['tokens'] = sum(pair[0] for pair in counts.values())
            result['nonzero_advantage_tokens'] = sum(pair[1] for pair in counts.values())
    complete = (result['tokens'] is not None and len(norms) == len(ranks)
                and all(type(row.get('success')) is bool for row in rows))
    if not complete:
        status = 'incomplete'
    elif result['optimizer_successes'] != len(ranks):
        status = 'optimizer_failed'
    elif not result['nonzero_advantage_tokens'] or not result['grad_norm_max']:
        status = 'no_signal'
    elif strict and (result['active_changed_ranks'] != len(ranks) or not result['grad_norm_min']):
        status = 'incomplete'
    else:
        status = 'sampled_change' if strict else 'signal_observed'
    return dict(result, status=status)


class UpdateReport:
    def __init__(self, args, root, readback):
        self.args, self.root = args, root
        self.strict = os.environ.get('HARBORRL_STRICT_UPDATE_CHECK') == '1'
        self.readback = self.strict or readback is True
        if self.strict:
            _check_strict_backend(args)
        if self.readback and (args.use_critic or args.eval_interval is not None):
            raise ValueError('final pool readback requires synchronous actor-only training without evaluation')
        args.harborrl_update_id = uuid4().hex
        args.harborrl_strict_update_check = self.strict
        args.harborrl_final_pool_readback = self.readback
        self.streak = self.successes = self.calls = 0
        self.failures = set()
        self.verified = False

    def _summary(self, directory, rollout):
        args = self.args
        nodes = getattr(args, 'actor_num_nodes', 1)
        world = nodes * getattr(args, 'actor_num_gpus_per_node', 0)
        tp = getattr(args, 'tensor_model_parallel_size', 1)
        dp = world // tp
        batch = _read(directory / 'batch.json', args.harborrl_update_id, rollout)
        ranks, missing = [], []
        for index in range(world):
            record = _read(directory / f'rank-{index}.json', args.harborrl_update_id, rollout)
            if record.get('rank') == index and isinstance(record.get('steps'), list):
                ranks.append(record)
            else:
                missing.append(index)
        covered = _placement(ranks, world, tp, dp, nodes == 4)
        before = _common_version(ranks, 'before_version')
        after = _common_version(ranks, 'after_version')
        version_ok = (before is not None and str(before) == batch.get('version')
                      and after is not None and after > before)
        expected_steps = getattr(args, 'num_steps_per_rollout', None) or 1
        complete = (covered and version_ok and batch.get('groups') == getattr(args, 'rollout_batch_size', None)
                    and all(len(rank['steps']) == expected_steps for rank in ranks))
        steps = []
        for index in range(max([expected_steps] + [len(r['steps']) for r in ranks])):
            step = _step(ranks, index, covered, self.strict)
            self.calls += step['optimizer_calls']
            self.successes += step['optimizer_successes']
            self.streak = self.streak + 1 if step['status'] == 'no_signal' else 0
            step['no_signal_streak'] = self.streak
            steps.append(step)
        complete = complete and sum(s['tokens'] or 0 for s in steps) == batch.get('tokens')
        if not complete:
            self.failures.add('incomplete')
        self.failures.update(step['status'] for step in steps if step['status'] not in ('sampled_change', 'signal_observed'))
        if self.strict and not batch.get('varying_groups'):
            self.failures.add('no_signal' if batch else 'incomplete')
        return {'rollout': rollout, 'strict': self.strict, 'groups': batch.get('groups'),
                'varying_groups': batch.get('varying_groups'), 'batch_version': batch.get('version'),
                'before_version': before, 'after_version': after, 'version_advanced': version_ok,
                'coverage': dict(expected=world, observed=len(ranks), missing=missing, tp=tp, dp=dp, complete=covered),
                'steps': steps, 'optimizer_calls': self.calls, 'optimizer_successes': self.successes,
                'batch_complete': complete, 'final_pool': 'pending' if self.readback else 'disabled'}

    def finish_rollout(self, rollout, manager, ray_get):
        directory = self.root / 'updates' / f'{rollout:06d}'
        try:
            report = self._summary(directory, rollout)
        except (ValueError, TypeError, KeyError, AttributeError, ArithmeticError):
            self.failures.add('incomplete')
            report = {'rollout': rollout, 'batch_complete': False, 'final_pool': 'unavailable'}
        try:
            if self.readback and rollout == self.args.num_rollout - 1:
                from harborrl.platform.final_pool import publish_final_pool
                report['final_pool'] = 'failed'
                version = publish_final_pool(self.args, manager, self.root, ray_get,
                                             expected=report.get('after_version'),
                                             previous_version=report.get('before_version'))
                report.update(final_pool='observed', final_version=version)
                self.verified = self.strict and not self.failures and str(report.get('after_version')) == version
        finally:
            report.update(issues=sorted(self.failures), verified_update=self.verified)
            try:
                atomic_json(directory / 'summary.json', report)
            except (OSError, ValueError, TypeError):
                self.failures.add('incomplete')
                self.verified = False
                logging.getLogger(__name__).warning('Failed to publish update evidence for rollout %s', rollout)

    def require_verified(self):
        if self.strict and not self.verified:
            reasons = ', '.join(sorted(self.failures)) or 'no completed update'
            raise RuntimeError(f'strict update verification failed: {reasons}')
