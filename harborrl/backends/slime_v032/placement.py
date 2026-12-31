"""Check expanded Slime argv against the training topology and hook contract."""
import argparse
import os
import sys

from harborrl.backends.slime_v032.config import GPU_ENV
from harborrl.backends.slime_v032.launcher import runtime_hook_arguments
from harborrl.backends.slime_v032.scheduling import validate_native_schedule
from harborrl.config.gpu import validate_gpu_layout


def validate_four_node_args(args):
    """Catch parser/config overrides after validation of the expanded command."""
    expected = dict(actor_num_nodes=4, actor_num_gpus_per_node=8, num_gpus_per_node=8,
                    tensor_model_parallel_size=4, pipeline_model_parallel_size=1, context_parallel_size=1,
                    rollout_num_gpus=32, rollout_num_gpus_per_engine=4, colocate=True, update_weights_interval=1)
    for key, value in expected.items():
        actual = getattr(args, key, None)
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f'four-node placement requires {key}={value}')
    if any(getattr(args, name, False) for name in ('use_critic', 'rollout_external', 'debug_train_only', 'debug_rollout_only')):
        raise ValueError('four-node placement requires synchronous managed actors and engines')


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

    try:
        counts = {field: int(env[name]) for name, field in GPU_ENV.items() if field != "layout" and name in env}
        counts["layout"] = env.get("HARBORRL_GPU_LAYOUT") or "split"
        nodes, per_node, actor_per_node = validate_gpu_layout(counts)
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    expected = {
        "--actor-num-nodes": nodes,
        "--actor-num-gpus-per-node": actor_per_node,
        "--rollout-num-gpus": counts["rollout_gpus"],
        "--num-gpus-per-node": per_node,
        "--tensor-model-parallel-size": counts["actor_tensor_parallel_size"],
        "--rollout-num-gpus-per-engine": counts["rollout_gpus_per_engine"],
    }
    if nodes == 4:
        # TP4 across 32 ranks implies DP8 only when PP and CP are both one.
        expected.update({'--pipeline-model-parallel-size': 1, '--context-parallel-size': 1})
    for flag in expected:
        parser.add_argument(flag, type=int, required=True, action="append")
    if nodes > 1:
        parser.add_argument("--update-weights-interval", type=int, action="append")
        parser.add_argument("--use-critic", "--rollout-external", action="store_true", dest="extra_workers")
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
    if nodes > 1 and (args.extra_workers or args.update_weights_interval not in (None, [1])):
        parser.error("multi-node training requires synchronous colocated actor and rollout updates every batch")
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
        values = getattr(args, flag[2:].replace("-", "_"))
        if values[-1] != value:
            parser.error(f"final {flag}={values[-1]} conflicts with deployment value {value}")
        if len(values) != 1:
            parser.error(f"{flag} must appear exactly once; remove it from the model preset")

    layout = counts["layout"]
    if args.colocate != int(layout == "colocate"):
        actor, rollout = counts["actor_gpus"], counts["rollout_gpus"]
        required = max(actor, rollout) if args.colocate else actor + rollout
        parser.error(f"layout={layout} conflicts with {args.colocate} final --colocate flags "
                     f"(placement needs {required} GPUs, configured budget {counts['num_gpus']}); check launcher and model preset")
    return nodes


if __name__ == "__main__":
    nodes = validate(sys.argv[1:], os.environ)
    if os.environ.get('DRY_RUN') != '1':
        from harborrl.platform.ray_cluster import job_address, validate_job_auth
        try:
            validate_job_auth()
            if nodes > 1:
                job_address(nodes)
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
