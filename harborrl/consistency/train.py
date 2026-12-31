"""Run the locked upstream training loop with its supported actor-class factory."""
import functools
import importlib.util
import json
import os
from pathlib import Path

from .config import environment


class CheckedActorGroup:
    """Check every sync, including the final one, before returning to upstream."""
    def __init__(self, actor, manager, args):
        self.actor, self.manager, self.args = actor, manager, args

    def __getattr__(self, name):
        return getattr(self.actor, name)

    def update_weights(self):
        import ray

        from harborrl.backends.slime_v032.rollout_service_client import (
            fetch_pool_states,
        )

        from .sglang import admit_pool
        result = self.actor.update_weights()
        if self.args.offload_rollout:
            ray.get(self.manager.onload_kv.remote())
        from harborrl.platform.ray_cluster import router_endpoint
        endpoint = router_endpoint(self.args)
        members = getattr(self.args, 'harborrl_ray_hosts', None)
        admit_pool(fetch_pool_states(endpoint, members=members), os.environ['RUN_DIR'])
        return result


def main():
    from harborrl.platform.ray_cluster import initialize_ray, rollout_environment
    from harborrl.profiling.config import environment as profile_environment
    from slime.ray.placement_group import create_training_models
    from slime.utils.arguments import parse_args

    from .actor import ConsistencyActor

    args = parse_args()
    for name, expected in (("pipeline_model_parallel_size", 1), ("context_parallel_size", 1),
                           ("update_weights_interval", 1)):
        if getattr(args, name) != expected:
            raise ValueError(f"Consistency v1 requires {name}={expected}")
    if any(getattr(args, key, False) for key in ('use_critic', 'keep_old_actor', 'use_tis', 'release_train', 'use_rollout_routing_replay', 'num_experts')):
        raise ValueError("Consistency v1 supports synchronous Native actor training without routing replay")
    if args.update_weight_mode != "full" or args.update_weight_transport != "nccl":
        raise ValueError("Consistency v1 requires full tensor/NCCL weight synchronization")
    settings = environment()
    args.get_mismatch_metrics = True
    args.custom_tis_function_path = "harborrl.consistency.slime.identity_tis"
    args.train_env_vars = dict(args.train_env_vars or {})
    args.train_env_vars.update({"HARBORRL_CONSISTENCY": json.dumps(settings), "RUN_DIR": os.environ["RUN_DIR"],
        "HARBORRL_NATIVE_TOKENIZER_DIGEST": os.environ["HARBORRL_NATIVE_TOKENIZER_DIGEST"],
        "HARBORRL_NATIVE_TEMPLATE_DIGEST": os.environ["HARBORRL_NATIVE_TEMPLATE_DIGEST"]})
    if (profile_environment()['mode'] != 'off' or os.environ.get('NUM_NODES') == '4'
            or os.environ.get('HARBORRL_FINAL_POOL_READBACK') == '1'
            or os.environ.get('HARBORRL_STRICT_UPDATE_CHECK') == '1'):
        from harborrl.platform.profile_train import prepare_driver, train
        profile = prepare_driver(args)
        from harborrl.backends.slime_v032.profile_actor import ProfileActorMixin

        class ProfiledConsistencyActor(ProfileActorMixin, ConsistencyActor):
            pass

        return train(args, actor_cls=ProfiledConsistencyActor, checked=True, settings=profile)
    initialize_ray(rollout_environment(os.environ, tensorboard=True))
    spec = importlib.util.spec_from_file_location("harborrl_upstream_train", Path(os.environ["SLIME_DIR"]) / "train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Only the factory in this private entrypoint module is replaced; upstream files are untouched.
    factory = functools.partial(create_training_models, actor_cls=ConsistencyActor)
    def checked_factory(args, pgs, manager):
        actor, critic = factory(args, pgs, manager)
        return CheckedActorGroup(actor, manager, args), critic
    module.create_training_models = checked_factory
    module.train(args)


if __name__ == "__main__":
    main()
