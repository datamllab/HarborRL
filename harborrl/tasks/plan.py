"""Path-independent native task identities and separate deployment evidence."""
from __future__ import annotations

from harborrl.trajectories.native import RewardProfile, digest


def task_identity(config, entries, components, profile, policy, overrides, sandbox):
    """Bind catalog order and behavior without embedding prompts or site files."""
    selected = [{key: entry[key] for key in ("id", "revision", "task_digest", "reward_profile")}
                for entry in entries]
    gateway = config["gateway"]
    training = config["training"]
    harbor = config["harbor"]
    runtime = harbor.get("environment", {"runtime": "docker"})
    logic = {
        "tasks": selected,
        "reward_digests": [RewardProfile(**entry["reward_profile"]).digest for entry in selected],
        "components": {name: (components[name]["id"], components[name]["version"])
                       for name in ("model", "algorithm", "harness")},
        "model_preset": config["model"]["args_file"],
        "execution": config["execution"],
        "harbor_version": harbor["version"],
        "runtime": runtime["runtime"],
        "harness_digest": digest(profile),
        "gateway": {key: gateway[key] for key in ("tokenizer_digest", "template_digest", "audited_raw_logprobs")},
        "training": {key: value for key, value in training.items() if key != "resume"},
        "resume": training["resume"] is not None,
        "sampling": config["sampling"],
        "generation_policy": policy,
        "consistency": config["consistency"],
    }
    site = {
        "catalog": config["tasks"]["catalog"],
        "paths": [entry["path"] for entry in entries],
        "profile": config["harness"]["profile"],
        "model": {key: config["model"][key] for key in ("checkpoint", "reference")},
        "resume": training["resume"],
        "output": config["output"],
        "deployment": config["deployment"],
        "harbor": {key: value for key, value in harbor.items() if key != "version"},
        "sandbox": sandbox,
        "worker_overrides": overrides,
        "gateway": {key: gateway[key] for key in ("host", "port", "advertised_url")},
        "profiling": config["profiling"],
    }
    return {"schema_version": 1, "entries": selected, "generation_policy": policy,
            "logical_digest": digest(logic), "site_digest": digest(site)}


def bind_deployment(plan, deployment):
    """Bind the CLI's deployment summary after the training plan is resolved."""
    plan["deployment"] = deployment
    if "native_tasks" in plan:
        identity = plan["native_tasks"]
        if deployment["digest"] != digest(deployment["config"]):
            raise ValueError("deployment config differs from its digest")
        identity["deployment_digest"] = deployment["digest"]
        identity["site_digest"] = digest({"site": identity["site_digest"],
                                          "deployment": deployment["digest"],
                                          "source": deployment["source"]})
