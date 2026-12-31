"""Profiling installed inside each Ray training actor, including restored actors."""
import functools

from slime.backends.megatron_utils.actor import MegatronTrainRayActor

from harborrl.backends.slime_v032.update_observer import UpdateObserver
from harborrl.profiling import Span, emit_event, flush, profiled, scope
from harborrl.profiling.config import environment
from harborrl.profiling.detailed import device_capture
from harborrl.profiling.resources import start_process_sampler
from harborrl.profiling.sinks import install_slime_logging, install_slime_timers


def install_training_boundaries(optimizer):
    from slime.backends.megatron_utils import model

    if not getattr(model.train_one_step, "_harborrl_profile", False):
        model.train_one_step = profiled("training.optimizer_step")(model.train_one_step)
        model.train_one_step._harborrl_profile = True
        original_factory = model.get_forward_backward_func

        @functools.wraps(original_factory)
        def factory(*args, **kwargs):
            original = original_factory(*args, **kwargs)

            @functools.wraps(original)
            def schedule(*call_args, **call_kwargs):
                call_kwargs["forward_step_func"] = profiled("training.forward")(
                    call_kwargs["forward_step_func"])
                with Span("training.forward_backward", clock="host_enqueue_and_wait"):
                    return original(*call_args, **call_kwargs)
            return schedule
        model.get_forward_backward_func = factory
    if not getattr(optimizer.step, "_harborrl_profile", False):
        optimizer.step = profiled("training.optimizer")(optimizer.step)
        optimizer.step._harborrl_profile = True
    from megatron.core.pipeline_parallel import schedules
    if hasattr(schedules, 'backward_step') and not getattr(schedules.backward_step, '_harborrl_profile', False):
        schedules.backward_step = profiled('training.backward')(schedules.backward_step)
        schedules.backward_step._harborrl_profile = True


class ProfileActorMixin:
    def init(self, args, *positional, **kwargs):
        self._profile_rollout = None
        self._profile_settings = environment()
        self._profile_disabled = (self._profile_settings['mode'] == 'off' or
                                  (self._profile_settings['rank_scope'] == 'representative' and self._rank != 0))
        if self._profile_settings['mode'] != 'off':
            install_slime_logging()
            install_slime_timers()
        with scope(role="actor", rank=self._rank, disabled=self._profile_disabled), Span("startup.actor"):
            with scope(disabled=False):
                start_process_sampler()
            result = super().init(args, *positional, **kwargs)
            if not self._profile_disabled and getattr(self, "optimizer", None) is not None:
                install_training_boundaries(self.optimizer)
            # Rank coverage is independent of representative-only timeline profiling.
            self._updates = UpdateObserver(self, args)
            self._updates.install()
            return result

    def train(self, rollout_id, *args, **kwargs):
        self._profile_rollout = rollout_id
        selected = (self._profile_settings['trace']['pytorch']
                    and rollout_id in self._profile_settings['trace']['rollouts'])
        with scope(role="actor", rank=self._rank, rollout_id=rollout_id, disabled=self._profile_disabled,
                   record_functions=selected):
            try:
                with self._updates.training(rollout_id), device_capture(rollout_id), Span("training.total"):
                    return super().train(rollout_id, *args, **kwargs)
            finally:
                try:
                    import torch
                    if not self._profile_disabled and torch.cuda.is_available():
                        emit_event("resource.actor", attributes={
                            "allocated_bytes": torch.cuda.memory_allocated(),
                            "reserved_bytes": torch.cuda.memory_reserved(),
                            "peak_allocated_bytes": torch.cuda.max_memory_allocated()})
                except Exception:
                    pass
                flush()

    @profiled("training.data_preprocess")
    def _get_rollout_data(self, *args, **kwargs):
        return super()._get_rollout_data(*args, **kwargs)

    @profiled("training.log_probs")
    def compute_log_prob(self, *args, **kwargs):
        return super().compute_log_prob(*args, **kwargs)

    def update_weights(self):
        with scope(role="actor", rank=self._rank, rollout_id=self._profile_rollout,
                   disabled=self._profile_disabled), Span("training.weight_sync"):
            try:
                result = super().update_weights()
                self._updates.synced()
                return result
            finally:
                flush()

    def save_model(self, rollout_id, *args, **kwargs):
        with scope(role="actor", rank=self._rank, rollout_id=rollout_id, disabled=self._profile_disabled), Span("training.checkpoint"):
            try:
                return super().save_model(rollout_id, *args, **kwargs)
            finally:
                flush()

    @profiled("training.offload")
    def sleep(self):
        return super().sleep()

    @profiled("training.onload")
    def wake_up(self):
        return super().wake_up()


class ProfiledActor(ProfileActorMixin, MegatronTrainRayActor):
    pass
