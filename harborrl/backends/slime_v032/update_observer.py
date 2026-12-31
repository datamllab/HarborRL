"""Synchronous, rank-local evidence at the Slime loss and optimizer boundaries."""
import functools
import logging
import os
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from harborrl.profiling.aggregate import atomic_json
from harborrl.trajectories.native import finite


_ACTIVE = ContextVar('harborrl_update', default=None)


def _write(args, rollout, name, fields):
    if not getattr(args, 'harborrl_update_id', None):
        return
    try:
        root = Path(os.environ['RUN_DIR']) / 'updates' / f'{rollout:06d}'
        atomic_json(root / name, dict(fields, rollout=rollout, observation=args.harborrl_update_id))
    except (KeyError, TypeError, ValueError, OSError):
        # The driver treats missing evidence as incomplete. Do not strand peers in a collective.
        logging.getLogger(__name__).warning('Training update evidence unavailable for %s', name)


def record_batch(args, rollout, batch):
    if not getattr(args, 'harborrl_update_id', None):
        return
    # Count each accepted trajectory once, before turn expansion and DP splitting.
    _write(args, rollout, 'batch.json', {
        'groups': len(batch.groups),
        'varying_groups': sum(len({u.reward for u in g.trajectories}) > 1 for g in batch.groups),
        'tokens': sum(u.token_count for g in batch.groups for u in g.trajectories),
        'version': next(iter(batch.policy_versions)) if len(batch.policy_versions) == 1 else None,
    })


def observe_loss(advantages, mask):
    """Accumulate detached device scalars. Transfer once per optimizer step."""
    observer = _ACTIVE.get()
    if observer is None:
        return
    try:
        import torch
        valid = mask.detach().bool()
        values = advantages.detach()
        if values.shape != valid.shape:
            raise ValueError('unaligned advantages')
        observer.counts.append(torch.stack((valid.sum(), (valid & values.ne(0)).sum())))
    except Exception:
        observer.counts.append(None)


def _coordinates(actor):
    import torch.distributed as dist
    from megatron.core import mpu

    if dist.get_rank() != actor._rank:
        raise ValueError('actor rank mismatch')
    result = dict(world=dist.get_world_size(), tp=mpu.get_tensor_model_parallel_world_size(),
                  dp=mpu.get_data_parallel_world_size(), tp_rank=mpu.get_tensor_model_parallel_rank(),
                  dp_rank=mpu.get_data_parallel_rank())
    hosts = getattr(actor.args, 'harborrl_ray_hosts', None)
    if hosts:
        import ray
        result['node'] = hosts.index(ray.util.get_node_ip_address())
    return result


def _owned_ranges(actor, dp):
    # A deferred all-gather leaves the rest of a distributed model parameter stale.
    # Never fall back to the full parameter when the ownership API is unavailable.
    optimizer = actor.optimizer
    parts = getattr(optimizer, 'chained_optimizers', [optimizer])
    sharded = (any(hasattr(part, 'model_param_gbuf_map') for part in parts)
               or (dp > 1 and getattr(actor.args, 'use_distributed_optimizer', None) is not False))
    for module in actor.model:
        for _, param in module.named_parameters():
            if not param.requires_grad or not param.is_contiguous() or not param.numel():
                continue
            owner = next((part for part in parts if param in getattr(part, 'model_param_gbuf_map', {})), None)
            if owner is not None:
                span = owner._get_model_param_range_map(param)['param']
                if not 0 <= span.start < span.end <= param.numel():
                    raise ValueError('invalid optimizer shard')
                yield param, span.start, span.end
            elif not sharded:
                yield param, 0, param.numel()


def _weights(windows):
    import torch
    return torch.cat([p.detach().view(-1).narrow(0, offset, width) for p, offset, width in windows])


def _snapshot(actor, dp):
    import torch

    ranges = list(_owned_ranges(actor, dp))
    if not ranges:
        raise ValueError('no owned parameter ranges')
    # Sample at most 8 x 1024 model elements. No RNG, optimizer state or full copies.
    count = min(8, len(ranges))
    weights, gradients = [], []
    for index in range(count):
        param, start, end = ranges[(2 * index + 1) * len(ranges) // (2 * count)]
        grad = getattr(param, 'main_grad', None)
        if grad is None:
            grad = param.grad
        if grad is None or grad.shape != param.shape:
            raise ValueError('model gradient unavailable')
        width = min(1024, end - start)
        offset = (start + end - width) // 2
        weights.append((param, offset, width))
        gradients.append(grad.detach().view(-1).narrow(0, offset, width))
    # cat owns its storage even when the optimizer subsequently clears main_grad.
    return weights, _weights(weights), torch.cat(gradients)


def _changes(snapshot):
    import torch

    windows, before, gradients = snapshot
    after = _weights(windows)
    changed, active = after.ne(before), gradients.ne(0)
    counts = torch.stack((changed.sum(), active.sum(), (changed & active).sum(),
                          (~(torch.isfinite(before) & torch.isfinite(after) & torch.isfinite(gradients))).sum()))
    changed_count, active_count, intersection, invalid = counts.tolist()
    if invalid:
        raise ValueError('nonfinite sample')
    return dict(elements=before.numel(), changed=changed_count, nonzero_gradients=active_count,
                active_changed=intersection)


def _version(actor):
    try:
        value = getattr(getattr(actor, 'weight_updater', None), 'weight_version', None)
        if type(value) in (str, int) and str(value).isascii() and str(value).isdecimal():
            return int(value)
    except Exception:
        return None


class UpdateObserver:
    def __init__(self, actor, args):
        self.actor, self.args = actor, args
        self.rollout = None
        self.strict = getattr(args, 'harborrl_strict_update_check', False)

    def install(self):
        optimizer = getattr(self.actor, 'optimizer', None)
        original = getattr(optimizer, 'step', None)
        if original is None or getattr(original, '_harborrl_observed', False):
            return

        @functools.wraps(original)
        def step(*args, **kwargs):
            observer = _ACTIVE.get()
            if observer is None or observer.actor.optimizer is not optimizer:
                return original(*args, **kwargs)
            return observer._step(original, *args, **kwargs)

        step._harborrl_observed = True
        optimizer.step = step

    @contextmanager
    def training(self, rollout):
        self.rollout, self.counts = rollout, []
        self.record = {'rank': self.actor._rank, 'steps': []}
        token = _ACTIVE.set(self)
        try:
            yield
        finally:
            self.counts.clear()
            _ACTIVE.reset(token)

    def _step(self, original, *args, **kwargs):
        row = {'success': None, 'grad_norm': None, 'tokens': None, 'nonzero_advantage_tokens': None}
        snapshot = None
        try:
            if not self.record['steps']:
                self.record['before_version'] = _version(self.actor)
                self.record.update(_coordinates(self.actor))
            if self.strict:
                snapshot = _snapshot(self.actor, self.record['dp'])
        except Exception:
            row['unavailable'] = 'rank_or_owned_gradient'

        # Training exceptions propagate unchanged. No retries, extra steps or collectives.
        result = original(*args, **kwargs)
        if snapshot is not None:
            try:
                row['sample'] = _changes(snapshot)
            except Exception:
                row['unavailable'] = 'parameter_change'
        try:
            success, norm, _ = result
            row['success'] = success if type(success) is bool else None
            norm = norm.item() if hasattr(norm, 'item') else norm
            if finite(norm) and norm >= 0:
                row['grad_norm'] = norm
        except Exception:
            row['unavailable'] = 'optimizer_result'
        if self.counts:
            try:
                import torch
                row['tokens'], row['nonzero_advantage_tokens'] = torch.stack(self.counts).sum(0).tolist()
            except Exception:
                row['unavailable'] = 'masked_advantages'
        self.counts.clear()
        self.record['steps'].append(row)
        return result

    def synced(self):
        if self.rollout is None:
            return  # Initial sync has no optimizer step.
        self.record['after_version'] = _version(self.actor)
        _write(self.args, self.rollout, f'rank-{self.actor._rank}.json', self.record)
        self.rollout = None
