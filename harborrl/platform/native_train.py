"""Schema-2 native training dispatch and preflight.

The dispatcher freezes a run directory and materializes the original-task lock
into Slime prompt rows before handing lifecycle control to the existing Slime
launcher. It never rewrites task tests or rewards. Hub submission and execution
of an assigned GPU task are separate, explicit operations.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from harborrl.deployment.training_target import local_target
from harborrl.platform.evidence import effective_config, new_run_root, run_environment
from harborrl.trajectories.native import publish, read_json
from harborrl.profiling import Span, emit_event, flush, scope


def _run_root(plan):
    return new_run_root(plan["config"]["output"]["root"])


def _hub_plan(plan):
    summary = plan.get('deployment') or {}
    return summary.get('mode') == 'hub' or (summary.get('config') or {}).get('manager', {}).get('mode') == 'hub'


def doctor(plan):
    """Compatibility entry point for deployment preflight."""
    if _hub_plan(plan):
        from harborrl.deployment.hub_dispatch import checked_plan

        try:
            checked_plan(plan, plan['deployment']['source'])
        except (ValueError, OSError, TypeError, KeyError, AttributeError, IndexError) as exc:
            return [{'service': 'Hub plan', 'ok': False, 'detail': str(exc)}]
    elif plan['config']['execution']['backend'] != 'text_math' or 'native_tasks' in plan:
        from harborrl.backends.slime_v032.config import replay_catalog

        try:
            replay_catalog(plan)
        except (ValueError, OSError, TypeError, KeyError) as exc:
            return [{'service': 'native catalog', 'ok': False, 'detail': str(exc)}]
    from harborrl.platform.preflight import doctor as check
    return check(plan)


def _materialize(plan, root):
    from harborrl.platform.evidence import _materialize as prepare
    return prepare(plan, root)


def _source_audit(root):
    from harborrl.platform.evidence import _source_audit as audit
    return audit(root)


def dispatch(plan, *, doctor_only=False, submit_hub=False, hub_assignment=None):
    deployment = (plan.get("deployment") or {}).get("config")
    hub = _hub_plan(plan)
    if doctor_only:
        checks = doctor(plan)
        topology = plan['config']['deployment']
        if not hub and topology.get('num_nodes', 1) > 1 and all(check['ok'] for check in checks):
            from harborrl.platform.preflight import ray_doctor
            checks.append(ray_doctor(topology))
        explicit = plan.get("deployment", {}).get("source", "embedded-local") != "embedded-local"
        print(json.dumps({"checks": checks,
                          "scope": "Hub plan and task locks only. Live checks run on the assigned GPU node." if hub
                          else ("deployment topology, " if explicit else "")
                          + ("math config, locked tasks, training " if
                             plan['config']['execution']['backend'] == 'text_math' else
                             "native config, original tasks, isolated Harbor, training ")
                          + "dependencies and GPU budget; protocol/token semantics "
                            "require the deferred live probe"},
                         indent=2))
        return int(any(not check["ok"] for check in checks))

    doctor_started = time.perf_counter()
    overlay = {}
    if hub or submit_hub or hub_assignment is not None:
        from harborrl.deployment import controller
        from harborrl.deployment.hub_dispatch import HubAssignment, checked_plan, rollout_environment
        from harborrl.platform import preflight

        try:
            if not hub or (submit_hub and hub_assignment is not None):
                raise ValueError('conflicting Hub role or deployment')
            if submit_hub:
                return controller.dispatch_hub(plan, deployment)
            if hub_assignment is None:
                raise ValueError('Hub training requires --deployment FILE --submit-hub')
            if not isinstance(hub_assignment, HubAssignment):
                raise ValueError('invalid Hub worker assignment')
            plan, deployment = checked_plan(plan, hub_assignment.deployment_file)
            if deployment['gpu_target']['train_python'] != sys.executable:
                raise ValueError('Hub worker interpreter differs from gpu_target.train_python')
            overlay = rollout_environment(plan, deployment, run_id=hub_assignment.run_id)
            controller.check_hub_assignment(plan, deployment, hub_assignment)
            checks = preflight.doctor(plan, hub_worker=True)
        except (ValueError, RuntimeError, OSError, TypeError, KeyError, AttributeError, IndexError) as exc:
            print(f'Hub dispatch refused: {exc}', file=sys.stderr)
            return 1
    else:
        checks = doctor(plan)
    doctor_duration = time.perf_counter() - doctor_started
    failed = [check for check in checks if not check["ok"]]
    if failed:
        print(json.dumps({"failed_checks": failed}, indent=2), file=sys.stderr)
        return 1

    if deployment is not None and deployment["manager"]["mode"] == "service":
        from harborrl.deployment.controller import dispatch_service
        return dispatch_service(plan, deployment, checks=checks)

    if hub_assignment is None:
        root = _run_root(plan)
    else:
        root = Path(deployment['storage']['run_root']) / 'training' / hub_assignment.run_id
        if root.exists():
            print('Hub run directory already exists. Refusing to replay the assignment.', file=sys.stderr)
            return 1
    root.mkdir(parents=True)
    catalog_path, prompt_path = _materialize(plan, root)
    with scope(root=root, settings=plan['config'].get('profiling'), role='controller'):
        emit_event('startup.doctor', 'end', duration_sec=doctor_duration)
        with Span('startup.source_audit'):
            source = _source_audit(root)
    environment = run_environment(plan, root, catalog_path, prompt_path)
    environment.update(overlay)
    target = local_target(plan, environment=environment)
    launch = {"plan": plan, "run_dir": str(root), "source": source,
              "materialized_catalog": str(catalog_path), "prompt_data": str(prompt_path)}
    publish(root / "launch.json", launch)
    publish(root / "effective-config.json", effective_config(plan, environment, target.env, source, checks))
    if hub_assignment is not None:
        # Preflight and materialization can take time. Recheck cancellation at launch.
        try:
            controller.check_hub_assignment(plan, deployment, hub_assignment)
        except (ValueError, RuntimeError, OSError) as exc:
            print(f'Hub dispatch refused: {exc}', file=sys.stderr)
            return 1
    with scope(root=root, settings=plan['config'].get('profiling'), role='controller'):
        with Span('startup.launch'):
            target.launch()
        flush()
        return target.wait()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('plan', type=Path, metavar='PLAN_JSON')
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument('--materialize-only', type=Path, metavar='DIR',
                         help='verify native task locks and write inputs offline without probes or training')
    actions.add_argument('--hub-worker', nargs=3, metavar=('RUN_ID', 'TASK_ID', 'DEPLOYMENT'),
                         help='execute an assigned Hub GPU task using the worker deployment')
    args = parser.parse_args(argv)
    try:
        plan = read_json(args.plan)
        if args.materialize_only is not None:
            if plan['config']['execution']['backend'] != 'harbor_job':
                parser.error('--materialize-only requires a native Harbor plan')
            catalog, prompts = _materialize(plan, args.materialize_only.resolve())
            print(json.dumps({'materialized_catalog': str(catalog), 'prompt_data': str(prompts)}))
            return 0
        assignment = None
        if args.hub_worker:
            from harborrl.deployment.hub_dispatch import HubAssignment

            run_id, task_id, deployment_file = args.hub_worker
            assignment = HubAssignment(run_id, task_id, Path(deployment_file))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    return dispatch(plan, hub_assignment=assignment)


if __name__ == "__main__":
    raise SystemExit(main())
