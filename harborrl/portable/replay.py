"""Synthetic two-turn Messages replay. The only action is reading one table row."""
from __future__ import annotations

import re
from copy import deepcopy

from harborrl.gateway.messages import convert, parse_qwen_output
from harborrl.trajectories.native import Identity, assemble, digest, encode, read_json

from .task import _check_file

_TOOL = {
    "name": "lookup", "description": "Read the target order from table.json.",
    "input_schema": {"type": "object", "properties": {"key": {"const": "target"}},
                     "required": ["key"], "additionalProperties": False},
}
_LOOKUP = '<tool_call>{"name":"lookup","arguments":{"key":"target"}}</tool_call>'
_POLICY = "synthetic-orders-v1"


def _target(task):
    table = task.path / "table.json"
    if _check_file(table) > 65536:
        raise ValueError("table.json exceeds 64 KiB")
    rows = read_json(table)
    if (not isinstance(rows, dict) or "target" not in rows or any(
            not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", key)
            or not isinstance(value, str) or not re.fullmatch(r"\w[\w .-]{0,127}", value)
            or value != value.strip() for key, value in rows.items())):
        raise ValueError("expected a bounded order table with a target string")
    return rows["target"]


def _lookup(task, call):
    if (call.get("type") != "tool_use" or call.get("name") != "lookup"
            or call.get("input") != {"key": "target"} or not call.get("id")):
        raise ValueError("only lookup of the target row is allowed")
    return {"type": "tool_result", "tool_use_id": call["id"], "content": _target(task)}


def _context(messages):
    request = {"model": _POLICY, "max_tokens": 1024, "tools": [deepcopy(_TOOL)], "messages": messages}
    return request, convert(request, model=_POLICY)


def _turn(identity, trial, index, context, text):
    request, converted = context
    response_id = f"{trial}-response-{index}"
    blocks = parse_qwen_output(text, response_id=response_id, tools=converted["tools"])
    reason = "tool_use" if index == 0 else "end_turn"
    # UTF-8 bytes and point-mass scores keep this fixture independent of a model.
    output = list(text.encode())
    turn = {
        "identity": identity.to_dict(), "harbor_trial_id": trial,
        "request_id": f"{trial}-request-{index}", "response_id": response_id,
        "engine_id": _POLICY, "role": "policy", "policy_version": identity.policy_version,
        "evidence_kind": "synthetic", "sampling": converted["sampling"],
        "tokenizer_digest": digest("utf8-bytes"), "template_digest": digest("canonical-json-v1"),
        "input_ids": list(encode(converted)), "output_ids": output,
        "logprobs": [0.0] * len(output), "logprob_semantics": "raw_model",
        "client_request": request, "serving_input": converted, "model_output_text": text,
        "response": {"id": response_id, "role": "assistant", "content": blocks, "stop_reason": reason},
        "finish_reason": reason,
    }
    for field in ("client_request", "serving_input", "response"):
        turn[field + "_digest"] = digest(turn[field])
    return turn


def _attempt(task, instruction, expected, slot):
    messages = [{"role": "user", "content": instruction}]
    first = _context(messages)
    profile = task.reward_profile
    key = digest([task.task_digest, profile.digest, _POLICY])
    identity = Identity(
        run_id=f"run-{key}", batch_id=f"batch-{key}", group_id=f"orders-{key}", slot_id=str(slot),
        attempt_id=f"attempt-{key}-{slot}", trajectory_id=f"trajectory-{key}-{slot}",
        task_digest=task.task_digest, policy_version=_POLICY, harness_digest=digest(_TOOL),
        reward_digest=profile.digest, sampling_digest=digest(first[1]["sampling"]),
    )
    trial = f"trial-{key}-{slot}"
    start = _turn(identity, trial, 0, first, _LOOKUP)
    calls = start["response"]["content"]
    if len(calls) != 1:
        raise ValueError("expected exactly one tool call")
    result = _lookup(task, calls[0])
    second = _context(messages + [{"role": "assistant", "content": calls},
                                  {"role": "user", "content": [result]}])
    observed = second[1]["messages"][-1]
    if (result != {"type": "tool_result", "tool_use_id": calls[0]["id"], "content": expected}
            or observed != {"role": "tool", "tool_call_id": calls[0]["id"], "content": expected}):
        raise ValueError("lookup result differs from the locked row or was not consumed")
    # The negative control consumes the same observation but adds an incorrect prefix.
    answer = ("wrong-" if slot == 0 else "") + observed["content"]
    end = _turn(identity, trial, 1, second, answer)
    if end["response"]["content"] != [{"type": "text", "text": answer}]:
        raise ValueError("expected one final text answer")
    event = {"name": "lookup", "key": "target", "tool_use_id": result["tool_use_id"],
             "result_digest": digest(result["content"]), "consumed_id": observed["tool_call_id"],
             "consumed_digest": digest(observed["content"]), "answer_digest": digest(answer)}
    rewards = {profile.key: int(answer == expected)}
    start.update(delivery="consumed_confirmed", consumption_ref="lookup#sha256=" + digest(event))
    end.update(delivery="consumed_confirmed", consumption_ref="verifier#sha256=" + digest(rewards))
    turns = [start, end]
    common = {"identity": identity.to_dict(), "harbor_trial_id": trial}
    receipt = {**common, **profile.resolve(rewards), "evaluation_status": "valid",
               "evidence_kind": "synthetic", "tool_events": [event],
               "source_result_digest": digest([trial, event, rewards]),
               "source_artifact_digest": digest(rewards)}
    seal = {**common, "pending_requests": 0, "errors": [], "status": "sealed",
            "request_ids": [t["request_id"] for t in turns], "turns_digest": digest(turns)}
    return assemble(identity, trial, turns, seal, receipt)


def replay_orders(task):
    """Run two attempts using the user's instruction and read-only table."""
    path = task.path / "instruction.md"
    if _check_file(path) > 16384:
        raise ValueError("instruction.md exceeds 16 KiB")
    instruction = path.read_text(encoding="utf-8")
    expected = _target(task)
    return [[_attempt(task, instruction, expected, slot) for slot in range(2)]]
