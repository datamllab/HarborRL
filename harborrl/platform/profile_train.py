"""Version-locked Slime loop with explicit iteration completion boundaries."""
import os
import sys
from contextlib import nullcontext
from pathlib import Path

from harborrl.profiling import Span, emit_event, flush, scope
from harborrl.profiling.aggregate import LiveAggregator, atomic_json
from harborrl.profiling.config import environment
from harborrl.profiling.resources import ResourceSampler
from harborrl.profiling.detailed import sglang_capture


def configure(args):
    settings = environment()
    if settings["mode"] != "off":
        args.sglang_enable_metrics = True
    args.use_wandb = settings["emit"]["wandb"]
    args.use_tensorboard = settings["emit"]["tensorboard"]
    args.tb_project_name = "harborrl"
    args.tb_experiment_name = os.environ.get("RUN_ID", "run")
    os.environ["TENSORBOARD_DIR"] = str(Path(os.environ["RUN_DIR"]) / "profile/tensorboard")
    args.use_pytorch_profiler = False
    args.record_memory_history = False
    args.custom_rollout_log_function_path = "harborrl.profiling.sinks.rollout_log"
    args.custom_eval_rollout_log_function_path = "harborrl.profiling.sinks.eval_log"
    args.train_env_vars = dict(args.train_env_vars or {})
    args.train_env_vars.update({key: value for key, value in os.environ.items()
                               if key.startswith("HARBORRL_") or key in ("RUN_DIR", "RUN_ID", "TENSORBOARD_DIR")})
    return settings


def train(args, *, actor_cls=None, checked=False):
    import ray
    from slime.observability.logging_utils import configure_logger, finish_tracking, init_tracking
    from slime.ray.placement_group import create_placement_groups, create_rollout_manager, create_training_models
    from slime.utils.misc import should_run_periodic_action

    from harborrl.profiling.sinks import install_slime_logging

    settings = configure(args)
    if actor_cls is None:
        from harborrl.backends.slime_v032.profile_actor import ProfiledActor
        actor_cls = ProfiledActor
    install_slime_logging()
    configure_logger()
    root = Path(os.environ["RUN_DIR"])
    try:
        atomic_json(root / "profile/config.json", settings)
    except OSError:
        pass
    manager = None
    with scope(root=root, settings=settings, role="driver"), LiveAggregator(root), ResourceSampler():
        try:
            with Span("startup.models"):
                stage = Span if settings["mode"] != "off" else nullcontext
                with stage("startup.models.placement"):
                    pgs = create_placement_groups(args)
                with stage("startup.models.tracking"):
                    init_tracking(args)
                with stage("startup.models.rollout_manager"):
                    manager, per_epoch = create_rollout_manager(args, pgs["rollout"])
                with stage("startup.models.training_models"):
                    actor, critic = create_training_models(args, pgs, manager, actor_cls=actor_cls)
                    if checked:
                        from harborrl.consistency.train import CheckedActorGroup
                        actor = CheckedActorGroup(actor, manager, args)
                if args.offload_rollout and not args.release_train:
                    with stage("startup.models.onload_weights"):
                        ray.get(manager.onload_weights.remote())
                # Driver wall time includes the actor's existing training.weight_sync.
                with stage("startup.models.initial_weight_sync"):
                    actor.update_weights()
                if args.check_weight_update_equal:
                    with stage("startup.models.compare_weights"):
                        ray.get(manager.check_weights.remote(action="compare"))
                if args.offload_rollout:
                    with stage("startup.models.onload_kv"):
                        ray.get(manager.onload_kv.remote())
            if args.num_rollout == 0 and args.eval_interval is not None:
                with Span("evaluation"):
                    ray.get(manager.eval.remote(rollout_id=0))
            for rollout_id in range(args.start_rollout_id, args.num_rollout):
                with scope(rollout_id=rollout_id), Span("iteration"):
                    if args.eval_interval is not None and rollout_id == 0 and not args.skip_eval_before_train:
                        with Span("iteration.eval"):
                            ray.get(manager.eval.remote(rollout_id))
                    with Span("iteration.rollout"), sglang_capture(manager, rollout_id):
                        data = ray.get(manager.generate.remote(rollout_id))
                    with Span("iteration.offload_rollout"):
                        if args.offload_rollout:
                            ray.get(manager.offload.remote())
                    with Span("iteration.train"):
                        if args.release_train:
                            actor.create()
                        actor_trains = not args.use_critic or rollout_id >= args.num_critic_only_steps
                        if args.use_critic:
                            values = critic.async_train(rollout_id, data)
                            ray.get(actor.async_train(rollout_id, data, external_data=values) if actor_trains else values)
                        else:
                            ray.get(actor.async_train(rollout_id, data))
                    if args.release_train or should_run_periodic_action(rollout_id, args.save_interval, per_epoch, args.num_rollout):
                        with Span("iteration.checkpoint", status="scheduled",
                                  reason="release_train" if args.release_train else "periodic_action"):
                            force_sync = args.release_train or rollout_id == args.num_rollout - 1
                            if actor_trains:
                                actor.save_model(rollout_id, force_sync=force_sync)
                            if args.use_critic:
                                critic.save_model(rollout_id, force_sync=force_sync)
                            if args.rollout_global_dataset:
                                ray.get(manager.save.remote(rollout_id))
                    else:
                        emit_event("iteration.checkpoint", attributes={"status": "not_scheduled",
                                   "reason": "save_disabled" if not args.save_interval else "interval_not_due"})
                    with Span("iteration.offload_train"):
                        if not args.offload_train:
                            (actor if actor_trains else critic).clear_memory()
                        if args.offload_rollout and not args.release_train:
                            ray.get(manager.onload_weights.remote())
                    with Span("iteration.weight_sync"):
                        actor.update_weights()
                        if args.offload_rollout:
                            ray.get(manager.onload_kv.remote())
                    if should_run_periodic_action(rollout_id, args.eval_interval, per_epoch):
                        with Span("iteration.eval"):
                            ray.get(manager.eval.remote(rollout_id))
                flush()
        finally:
            active_error = sys.exc_info()[0]
            try:
                if manager is not None:
                    with Span("shutdown.rollout"):
                        ray.get(manager.dispose.remote())
            except Exception:
                if active_error is None:
                    raise
            finally:
                finish_tracking(args)
                emit_event("run.finished", attributes={'status': 'failed' if active_error else 'completed'})
                flush()


def main():
    if os.environ.get("HARBORRL_CONSISTENCY_MODE", "off") != "off":
        from harborrl.consistency.train import main as checked_main
        return checked_main()
    import ray
    from slime.utils.arguments import parse_args
    from harborrl.platform.hub_train import rollout_environment

    args = parse_args()
    configure(args)
    if not ray.is_initialized():
        ray.init(runtime_env={"env_vars": {**rollout_environment(os.environ),
                                          'TENSORBOARD_DIR': os.environ['TENSORBOARD_DIR']}})
    train(args)


if __name__ == "__main__":
    main()
