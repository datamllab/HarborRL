"""Validated, reproducible profiling settings."""
import json
import math
import os
from copy import deepcopy
from functools import lru_cache

DEFAULTS = {
    "mode": "metrics", "rank_scope": "representative",
    "emit": {"jsonl": True, "wandb": True, "tensorboard": False},
    "trace": {"rollouts": [], "pytorch": False, "sglang": False},
    "memory": {"snapshot_rollouts": [], "recorder": "torch"},
    "engine_sampler": {"interval_sec": 1},
    "resource_sampler": {"interval_sec": 1},
}


def validate(value=None):
    if value is None:
        value = {}
    if not isinstance(value, dict) or set(value) - set(DEFAULTS):
        raise ValueError("unknown profiling configuration fields")
    result = deepcopy(DEFAULTS)
    for key, supplied in value.items():
        if isinstance(result[key], dict):
            if not isinstance(supplied, dict) or set(supplied) - set(result[key]):
                raise ValueError(f"unknown profiling.{key} fields")
            result[key].update(supplied)
        else:
            result[key] = supplied
    if result["mode"] not in ("off", "metrics", "detailed"):
        raise ValueError("profiling.mode must be off, metrics or detailed")
    if result["rank_scope"] not in ("representative", "all"):
        raise ValueError("profiling.rank_scope must be representative or all")
    for group, keys in (("emit", ("jsonl", "wandb", "tensorboard")),
                        ("trace", ("pytorch", "sglang"))):
        if any(type(result[group][key]) is not bool for key in keys):
            raise ValueError(f"profiling.{group} switches must be booleans")
    for group, key in (("trace", "rollouts"), ("memory", "snapshot_rollouts")):
        values = result[group][key]
        if (not isinstance(values, list) or any(type(item) is not int or item < 0 for item in values)
                or len(set(values)) != len(values)):
            raise ValueError(f"profiling.{group}.{key} requires distinct nonnegative rollout IDs")
        result[group][key] = sorted(values)
    if result["memory"]["recorder"] not in ("torch", "memray"):
        raise ValueError("profiling.memory.recorder must be torch or memray")
    for group in ("resource_sampler", "engine_sampler"):
        interval = result[group]["interval_sec"]
        if type(interval) not in (int, float) or not math.isfinite(interval) or interval < 0:
            raise ValueError(f"profiling.{group}.interval_sec must be finite and nonnegative")
    if result["mode"] != "off" and not result["emit"]["jsonl"]:
        raise ValueError("profiling.emit.jsonl is required for live summaries")
    if result["mode"] != "detailed" and (result["trace"]["pytorch"] or result["trace"]["sglang"]
                                         or result["memory"]["snapshot_rollouts"]):
        raise ValueError("profiling traces and memory snapshots require detailed mode")
    if (result["trace"]["pytorch"] or result["trace"]["sglang"]) and not result["trace"]["rollouts"]:
        raise ValueError("profiling.trace.rollouts must select at least one rollout")
    return result


def environment():
    return _environment(os.environ.get("HARBORRL_PROFILING", '{"mode":"off"}'))


@lru_cache(maxsize=32)
def _environment(encoded):
    return validate(json.loads(encoded))


def override(config, key, value):
    parts = key.split(".")
    if parts[0] != "profiling" or len(parts) not in (2, 3):
        raise ValueError(f"unknown profiling override: {key}")
    node = config.setdefault("profiling", validate())
    for part in parts[1:-1]:
        if part not in node or not isinstance(node[part], dict):
            raise ValueError(f"unknown profiling override: {key}")
        node = node[part]
    if parts[-1] not in node:
        raise ValueError(f"unknown profiling override: {key}")
    node[parts[-1]] = value


def launch_environment(config):
    settings = validate(config.get("profiling"))
    return {"HARBORRL_PROFILING": json.dumps(settings, sort_keys=True),
            "HARBORRL_PROFILING_MODE": settings["mode"]}
