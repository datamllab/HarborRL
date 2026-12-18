"""Schema-2 native training dispatch and preflight.

The dispatcher freezes a run directory and materializes the original-task lock
into Slime prompt rows before handing lifecycle control to the existing Slime
launcher. It never rewrites task tests or rewards. A service-mode deployment
routes through the manager-side controller instead of a local child process.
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


def doctor(plan):
    """Compatibility entry point for deployment preflight."""
    if plan['config']['execution']['backend'] != 'text_math' or 'native_tasks' in plan:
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


def dispatch(plan, *, doctor_only=False):
    deployment = (plan.get("deployment") or {}).get("config")
    if doctor_only:
        checks = doctor(plan)
        explicit = plan.get("deployment", {}).get("source", "embedded-local") != "embedded-local"
        print(json.dumps({"checks": checks,
                          "scope": ("deployment topology, " if explicit else "")
                          + ("math config, locked tasks, training " if
                             plan['config']['execution']['backend'] == 'text_math' else
                             "native config, original tasks, isolated Harbor, training ")
                          + "dependencies and GPU budget; protocol/token semantics "
                            "require the deferred live probe"},
                         indent=2))
        return int(any(not check["ok"] for check in checks))

    doctor_started = time.perf_counter()
    checks = doctor(plan)
    doctor_duration = time.perf_counter() - doctor_started
    failed = [check for check in checks if not check["ok"]]
    if failed:
        print(json.dumps({"failed_checks": failed}, indent=2), file=sys.stderr)
        return 1

    if deployment is not None and deployment["manager"]["mode"] == "service":
        from harborrl.deployment.controller import dispatch_service
        return dispatch_service(plan, deployment, checks=checks)

    root = _run_root(plan)
    root.mkdir(parents=True)
    catalog_path, prompt_path = _materialize(plan, root)
    with scope(root=root, settings=plan['config'].get('profiling'), role='controller'):
        emit_event('startup.doctor', 'end', duration_sec=doctor_duration)
        with Span('startup.source_audit'):
            source = _source_audit(root)
    environment = run_environment(plan, root, catalog_path, prompt_path)
    launch = {"plan": plan, "run_dir": str(root), "source": source,
              "materialized_catalog": str(catalog_path), "prompt_data": str(prompt_path)}
    publish(root / "launch.json", launch)

    target = local_target(plan, environment=environment)
    publish(root / "effective-config.json", effective_config(plan, environment, target.env, source, checks))
    with scope(root=root, settings=plan['config'].get('profiling'), role='controller'):
        with Span('startup.launch'):
            target.launch()
        flush()
        return target.wait()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('plan', type=Path, metavar='PLAN_JSON')
    parser.add_argument('--materialize-only', type=Path, metavar='DIR',
                        help='verify native task locks and write inputs offline without probes or training')
    args = parser.parse_args(argv)
    try:
        plan = read_json(args.plan)
        if args.materialize_only is not None:
            if plan['config']['execution']['backend'] != 'harbor_job':
                parser.error('--materialize-only requires a native Harbor plan')
            catalog, prompts = _materialize(plan, args.materialize_only.resolve())
            print(json.dumps({'materialized_catalog': str(catalog), 'prompt_data': str(prompts)}))
            return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    return dispatch(plan)


if __name__ == "__main__":
    raise SystemExit(main())
