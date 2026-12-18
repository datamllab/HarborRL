"""Check the expanded Slime argv against the single-node deployment contract."""
import argparse
import os
import sys

from harborrl.backends.slime_v032.launcher import runtime_hook_arguments
from harborrl.backends.slime_v032.scheduling import validate_native_schedule


def validate(argv, env):
    parser = argparse.ArgumentParser(prog="Slime placement preflight", add_help=False)
    if "HARBORRL_NATIVE_SLIME_CONTRACT" in env:
        try:
            hooks = runtime_hook_arguments(env)
        except ValueError as exc:
            parser.error(str(exc))
        # A preset may repeat a flag (including --flag=value). Parsing only the
        # last occurrence would hide conflicts with the launcher's assignment.
        flags = set(hooks[::2])
        observed = []
        for index, arg in enumerate(argv):
            if arg.partition("=")[0] in flags:
                observed.extend(argv[index:index + 2])
        if observed != hooks:
            parser.error("Slime hook arguments must match the contract exactly once and in order")

    expected = {
        "--actor-num-nodes": 1,
        "--actor-num-gpus-per-node": int(env["ACTOR_GPUS"]),
        "--rollout-num-gpus": int(env["ROLLOUT_GPUS"]),
        "--num-gpus-per-node": int(env["NUM_GPUS"]),
        "--tensor-model-parallel-size": int(env["TP_SIZE"]),
        "--rollout-num-gpus-per-engine": int(env["ROLLOUT_NUM_GPUS_PER_ENGINE"]),
    }
    for flag in expected:
        parser.add_argument(flag, type=int, required=True)
    native = env.get("HARBORRL_EXECUTION_BACKEND", "harbor_job") != "text_math"
    if native:
        parser.add_argument("--rollout-batch-size", type=int, required=True)
        parser.add_argument("--n-samples-per-prompt", type=int, required=True)
        parser.add_argument("--num-steps-per-rollout", type=int, required=True)
        parser.add_argument("--global-batch-size", type=int)
        parser.add_argument("--calculate-per-token-loss", action="store_true")
    parser.add_argument("--colocate", action="count", default=0)
    parser.add_argument("--debug-train-only", "--debug-rollout-only", action="store_true", dest="debug")
    parser.add_argument("--rollout-external-engine-addrs", nargs="*")
    args, _ = parser.parse_known_args(argv)
    if native:
        if args.num_steps_per_rollout != 1:
            parser.error("native training requires one update per rollout batch")
        try:
            validate_native_schedule(args, args.rollout_batch_size, args.n_samples_per_prompt)
        except ValueError as exc:
            parser.error(str(exc))
    if args.debug or args.rollout_external_engine_addrs is not None:
        parser.error("remove debug-only or external rollout options from the model preset for native training")
    for flag, value in expected.items():
        effective = getattr(args, flag[2:].replace("-", "_"))
        if effective != value:
            parser.error(f"final {flag}={effective} conflicts with deployment value {value}")

    layout = env.get("HARBORRL_GPU_LAYOUT") or "split"
    actor = args.actor_num_nodes * args.actor_num_gpus_per_node
    rollout = args.rollout_num_gpus
    required = max(actor, rollout) if args.colocate else actor + rollout
    budget = int(env["NUM_GPUS"])
    if layout not in ("split", "colocate") or args.colocate != int(layout == "colocate"):
        parser.error(f"layout={layout} conflicts with {args.colocate} final --colocate flags "
                     f"(placement needs {required} GPUs, configured budget {budget}); check launcher and model preset")
    if layout == "colocate" and not actor == rollout == budget:
        parser.error("colocate requires equal actor, rollout and configured GPU counts")
    if required > budget:
        parser.error(f"{layout} placement needs {required} GPUs, configured NUM_GPUS budget is {budget}; "
                     "adjust deployment.layout or the deployment GPU counts")


if __name__ == "__main__":
    validate(sys.argv[1:], os.environ)
