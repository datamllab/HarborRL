"""Portable native collection. Only explicitly supplied Python code can be a collector."""
from __future__ import annotations

from harborrl.export.native import export_training_batch
from harborrl.trajectories.native import digest, publish

from .task import LockedTask, local_path, lock_task

__all__ = ["LockedTask", "lock_task", "collect", "run"]


def collect(task, *, site="local", replay=False, collector=None, ir_groups=None, allow_synthetic=False):
    """Return (TrainingBatch, IR groups) from one locked native task or directory.

    A trusted collector takes a LockedTask and returns nested lists of Native IR v2.
    It runs synchronously in the caller and owns its own I/O deadlines. Imported IR
    and collector evidence must be real unless explicitly allowed by the caller.
    """
    if site not in ("local", "hub"):
        raise ValueError("expected local or hub")
    if type(allow_synthetic) is not bool:
        raise TypeError("allow_synthetic must be a boolean")
    if type(replay) is not bool or sum((replay, collector is not None, ir_groups is not None)) != 1:
        raise ValueError("select exactly one of replay, collector or ir_groups")
    if replay:
        from .replay import replay_orders

        collector = replay_orders
    if collector is not None and not callable(collector):
        raise TypeError("collector must be a trusted callable")
    if not isinstance(task, LockedTask):
        task = lock_task(task)
    request = {"task_digest": task.task_digest, "reward_digest": task.reward_profile.digest,
               "source": "replay" if replay else "collector" if collector is not None else "ir"}
    request["group_id"] = digest(request)

    def execute(assignment):
        if assignment != request:
            raise ValueError("unexpected rollout request")
        task.verify()
        groups = collector(task) if collector is not None else ir_groups
        task.verify()
        if not isinstance(groups, list) or not all(isinstance(g, list) for g in groups):
            raise ValueError("expected nested lists of Native IR")
        batch = export_training_batch(groups, allow_synthetic=replay or allow_synthetic)
        for group in groups:
            for ir in group:
                if any(ir["identity"][k] != assignment[k] for k in ("task_digest", "reward_digest")):
                    raise ValueError("evidence does not match the locked task and reward profile")
        return batch, groups

    if site == "hub":
        from .hub import via_hub

        return via_hub(request, execute)
    return execute(request)


def run(path, *, output, site="local", to="bundle", catalog=None, replay=False,
        collector=None, ir_groups=None, allow_synthetic=False):
    """Collect one native task and hand the verified groups to a single receiver."""
    if to not in ("bundle", "slime"):
        raise ValueError("expected bundle or slime")
    task = lock_task(path, catalog=catalog)
    output = local_path(output).resolve()
    if output.is_relative_to(task.path.resolve()):
        raise ValueError("output must be outside the task directory")
    batch, groups = collect(task, site=site, replay=replay, collector=collector,
                            ir_groups=ir_groups, allow_synthetic=allow_synthetic)
    real = all(ir["evaluation"].get("evidence_kind") == "harbor"
               and all(t.get("evidence_kind") == "serving" for t in ir["turns"])
               for group in groups for ir in group)
    summary = {"task_digest": task.task_digest, "ir_digest": digest(groups), "receiver": to,
               "group_sizes": [group.group_size for group in batch.groups],
               "evidence_kind": "serving" if real else "synthetic",
               "readiness": "RL_READY" if real else "CONTRACT_READY"}
    if to == "bundle":
        from harborrl.export.bundle import read_bundle, write_bundle

        manifest = write_bundle(output, groups, allow_synthetic=replay or allow_synthetic)
        received, restored = read_bundle(output, allow_synthetic=replay or allow_synthetic)
        if received != batch or digest(restored) != summary["ir_digest"]:
            raise ValueError("bundle readback differs from collected evidence")
        summary["bundle_id"] = manifest["bundle_id"]
    else:
        from .slime import sample_summary

        summary.update(sample_summary(batch, groups, real=real))
        publish(output / "slime-summary.json", summary)
    return summary
