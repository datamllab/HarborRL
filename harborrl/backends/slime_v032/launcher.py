"""Hook assembly and dry-run support for the Slime v0.3.2 adapter."""
from __future__ import annotations

import os
import sys

from harborrl.backends.slime_v032.versions import BACKEND_CONTRACT, runtime_contract_id
from harborrl.math_registry import MATH_REGISTRY


def _hooks(contract, *, backend="harbor_job", algorithm="grpo", process_reward=False):
    if str(contract) != BACKEND_CONTRACT:
        raise ValueError(f"unsupported backend contract: {contract!r}")
    native = MATH_REGISTRY.algorithm_for_contract(str(contract)).backend_hooks
    if backend == "harbor_job":
        return native
    if backend != "text_math":
        raise ValueError(f"unsupported execution backend: {backend!r}")
    if algorithm not in ("grpo", "dapo", "opd"):
        raise ValueError(f"Unsupported math algorithm: {algorithm}")
    if process_reward and algorithm != "grpo":
        raise ValueError("PRM currently requires GRPO")

    # Override only the text-specific hooks, never the registered native mapping.
    hooks = {
        **native,
        "rollout": "harborrl.backends.slime_v032.math_rollout.generate_rollout",
        "converter": "harborrl.backends.slime_v032.math_rollout.convert_samples_to_train_data",
    }
    if algorithm == "opd":
        hooks["advantage"] = "harborrl.backends.slime_v032.opd.compute_advantages_and_returns"
        hooks["loss"] = "harborrl.backends.slime_v032.opd.loss_function"
    elif algorithm == "dapo":
        hooks["loss"] = "harborrl.backends.slime_v032.dapo.loss_function"
    elif process_reward:
        hooks["advantage"] = "harborrl.backends.slime_v032.prm.compute_advantages_and_returns"
    return hooks


def hook_arguments(contract=BACKEND_CONTRACT, **selection):
    hooks = _hooks(contract, **selection)
    return [
        "--rollout-function-path", hooks["rollout"],
        "--custom-convert-samples-to-train-data-path", hooks["converter"],
        "--custom-advantage-function-path", hooks["advantage"],
        "--loss-type", "custom_loss",
        "--custom-loss-function-path", hooks["loss"],
        "--rollout-data-postprocess-path", hooks["postprocess"],
    ]


def runtime_hook_arguments(env):
    """Resolve the runtime selector exported by the launch plan."""
    expected = runtime_contract_id(BACKEND_CONTRACT)
    selector = env.get("HARBORRL_NATIVE_SLIME_CONTRACT")
    if selector != expected:
        raise ValueError(
            f"unsupported backend contract: HARBORRL_NATIVE_SLIME_CONTRACT must be {expected}, got {selector!r}"
        )
    return hook_arguments(
        backend=env.get("HARBORRL_EXECUTION_BACKEND") or "harbor_job",
        algorithm=env.get("HARBORRL_MATH_ALGORITHM") or "grpo",
        process_reward=bool(env.get("HARBORRL_PROCESS_REWARD")),
    )


def validate_hook_assignment(assignment, *, contract=BACKEND_CONTRACT):
    hooks = _hooks(contract)
    observed = {key: value for key, value in assignment.items() if key in hooks}
    if observed != hooks:
        raise ValueError(f"Slime hook assignment must exactly match {BACKEND_CONTRACT}")
    return observed


def hook_modules(contract=BACKEND_CONTRACT, **selection):
    hooks = _hooks(contract, **selection)
    return {name: path.rsplit(".", 1)[0] for name, path in hooks.items()}


def dry_run_command(entrypoint, base_args=(), *, contract=BACKEND_CONTRACT, python=sys.executable):
    return [
        str(python), "-u", str(entrypoint),
        *[str(arg) for arg in base_args],
        *hook_arguments(contract),
    ]


if __name__ == "__main__":
    try:
        arguments = runtime_hook_arguments(os.environ)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    # Bash reads one literal argv element per NUL, without shell evaluation.
    sys.stdout.buffer.write(b"".join(os.fsencode(arg) + b"\0" for arg in arguments))
