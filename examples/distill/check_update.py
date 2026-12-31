"""Recompute one local step's verdict from JSON, without loading a model or checkpoint."""
import argparse
import json
import math
import re
from pathlib import Path


def check_update(root):
    def read(name):
        return json.loads((root / name).read_bytes())

    run = read("runtime.json")
    summary = read("summary.json")
    step = summary["completed_steps"]
    if (summary["status"] != "completed" or summary["world_size"] != 1
            or step != summary["resumed_step"] + 1 or (root / "failure-rank0.json").exists()):
        raise ValueError("Expected a completed single-rank run with exactly one new step")
    metric = read(f"metrics/{step:06d}-rank0.json")
    if (metric["rank"] != 0 or metric["step"] != step or metric["teacher_unchanged"] is not True
            or run["initial_parameter_digest"] != metric["student_behavior_version"]
            or summary["initial_parameter_digest"] != metric["student_behavior_version"]
            or summary["final_parameter_digest"] != metric["updated_version"]
            or not (root / f"checkpoint-{step:06d}.pt").is_file()):
        raise ValueError("Inconsistent step, teacher, model version or missing checkpoint")
    return assess(run, summary, metric)


def assess(run, summary, metric):
    step = metric["step"]
    norm = metric["gradient_norm"]
    if type(norm) not in (float, int) or not math.isfinite(norm) or norm < 0:
        raise ValueError("Invalid gradient norm")
    before, after = metric["trainable_digest_before"], metric["trainable_digest_after"]
    if not all(re.fullmatch(r"[0-9a-f]{64}", value) for value in (before, after)):
        raise ValueError("Invalid trainable parameter digest")
    changed = before != after
    if changed and metric["student_behavior_version"] == metric["updated_version"]:
        raise ValueError("Changed parameters but unchanged model version")
    succeeded = metric["optimizer_step_succeeded"] is True
    effective = norm > 0 and succeeded and changed
    if (metric["parameter_changed"] is not changed or metric["effective_update"] is not effective
            or summary["parameter_changed"] is not changed or summary["optimizer_steps"] != int(succeeded)
            or summary["nonzero_gradient_steps"] != int(norm > 0)
            or summary["effective_update_steps"] != int(effective)
            or summary["first_effective_step"] != (step if effective else None)):
        raise ValueError("Update evidence disagrees with the recorded verdict")
    return {"student_kind": run["student_kind"], "teacher_kind": run["teacher_kind"], "device": run["device"],
            "step": step, "gradient_norm": norm, "optimizer_step_succeeded": succeeded,
            "parameter_changed": changed, "effective_update": effective}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    try:
        result = check_update(args.run)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result))
    return 0 if result["effective_update"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
