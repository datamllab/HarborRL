"""Plan, check and launch HarborRL native and text math training."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "run":
        from harborrl.portable.cli import main as run_main

        return run_main(argv[1:])
    if argv and argv[0] == "bundle":
        from harborrl.export.bundle import main as bundle_main

        return bundle_main(argv[1:])
    if argv and argv[0] == "profile":
        from harborrl.profiling.cli import main as profile_main

        return profile_main(argv[1:])
    if argv and argv[0] == "hello":
        from harborrl.hello import main as hello_main

        return hello_main(argv[1:])
    if argv and argv[0] == "data":
        from harborrl.data.cli import main as data_main

        return data_main(argv[1:])
    if argv and argv[0] == "reward":
        from harborrl.reward_cli import main as reward_main

        return reward_main(argv[1:])
    if argv and argv[0] == "web":
        from harborrl.webui.cli import main as web_main

        return web_main(argv[1:])
    if argv and argv[0] == "distill":
        from harborrl.distill.cli import main as distill_main

        return distill_main(argv[1:])
    if argv and argv[0] in {"options", "validate", "init"}:
        from harborrl.options.cli import main as options_main

        return options_main(argv)
    if argv and argv[0] == "list":
        from harborrl.math_registry import list_components

        choices = {"models", "algorithms", "tasks", "harnesses"}
        if len(argv) != 2 or argv[1] not in choices:
            parser = argparse.ArgumentParser(prog="harborrl list")
            parser.error("choose one of: " + ", ".join(sorted(choices)))
        print(json.dumps(list_components()[argv[1]], indent=2))
        return 0
    if argv and argv[0] == "hub":
        from harborrl.tasks.cli import main as hub_main

        return hub_main(argv[1:])
    parser = argparse.ArgumentParser(
        prog="harborrl", description=__doc__, allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=("Other commands\n"
                "  run        Replay a native order lookup on CPU without training\n"
                "  bundle     Inspect and receive native trajectory bundles\n"
                "  hello      Run the first-use walkthrough\n"
                "  data       Work with local data\n"
                "    data import  Import local math tasks (16 MiB)\n"
                "    data index   Index a UTF-8 JSONL or CSV file in input order\n"
                "    data sample  Read or resume a contiguous sample of indexed rows\n"
                "  reward     Diagnose sample rewards with reward test\n"
                "  list       List models, harnesses, tasks or algorithms\n"
                "  options    Browse configuration options\n"
                "  init       Create a configuration bundle\n"
                "  validate   Check a configuration offline\n"
                "  web        Start the local console\n"
                "  hub        Inspect local native tasks and write a JSON or JSONL catalog\n"
                "  profile    Inspect profiling data\n"
                "  distill    Plan and run distillation"),
    )
    parser.add_argument("-model", help="Slime model preset to select")
    parser.add_argument("-harness", help="agent harness to select")
    parser.add_argument("-task", help="task ID to select from the locked catalog")
    parser.add_argument("-alg", help="training algorithm to select")
    parser.add_argument("command", choices=["train", "doctor"])
    parser.add_argument("config_path", nargs="?", help="YAML configuration file")
    parser.add_argument("--config", dest="config_option", help="YAML configuration file")
    parser.add_argument("--deployment", help="deployment YAML describing the manager, GPU target and rollout workers")
    parser.add_argument("--submit-hub", action="store_true",
                        help="submit one native training run to the Hub named by --deployment")
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    from harborrl.config import launch_plan, load_config
    from harborrl.deployment import schema

    if args.submit_hub and (args.command != "train" or not args.deployment):
        parser.error("--submit-hub requires train and an explicit --deployment FILE")
    if args.config_path and args.config_option:
        parser.error(
            "specify the configuration file either positionally or with --config, not both"
        )
    dimensions = (args.model, args.harness, args.task, args.alg)
    config_path = args.config_option or args.config_path
    if config_path is None and any(value is not None for value in dimensions):
        config_path = "config.yaml"
        if not Path(config_path).is_file():
            parser.error("dimension flags require config.yaml in the current directory. "
                         "Pass --config PATH or run 'harborrl init --out-dir site' and use "
                         "--config site/config.yaml --deployment site/deployment.yaml")
    if config_path is None:
        parser.error("a configuration file is required")

    overrides = list(args.set)
    if args.model is not None:
        overrides.append(f"model.args_file={args.model}")
    if args.harness is not None:
        overrides.append(f"harness.name={args.harness.replace('-', '_')}")

    try:
        config = load_config(
            config_path,
            overrides,
            task_ids=None if args.task is None else [args.task],
        )
        if args.alg is not None:
            if config["execution"]["backend"] == "text_math":
                algorithm = config["algorithm"]["name"]
                if args.alg != algorithm:
                    parser.error(f"-alg {args.alg} conflicts with text_math algorithm.name={algorithm}. "
                                 "Use a matching configuration or omit -alg")
            else:
                from harborrl.math_registry import select_math

                algorithm = select_math(config).algorithm.id
                if args.alg != algorithm:
                    parser.error(f"unsupported algorithm: {args.alg}. This backend requires -alg {algorithm}")
        deployment, deployment_source = schema.load_deployment(args.deployment)
        if args.submit_hub and deployment["manager"]["mode"] != "hub":
            parser.error("--submit-hub requires manager.mode=hub")
        if deployment_source == "embedded-local":
            deployment = schema.embedded_for_training(config)
        conflicts = [message for _, message in schema.training_conflicts(config, deployment)]
        if conflicts:
            parser.error("; ".join(conflicts))
        from harborrl.tasks.plan import bind_deployment

        plan = launch_plan(config)
        bind_deployment(plan, schema.summary(deployment, deployment_source))
    except (TypeError, ValueError, OSError, AttributeError, KeyError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    from harborrl.platform.native_train import dispatch

    return dispatch(plan, doctor_only=args.command == "doctor", submit_hub=args.submit_hub)


if __name__ == "__main__":
    raise SystemExit(main())
