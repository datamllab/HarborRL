"""Direct /generate adapter with explicit tokenizer and generation-time evidence.

The live engine must return weight_version in meta_info and be exclusively
updated through the caller's drained pool barrier. Before/after probes alone
are deliberately insufficient. This adapter does not load models on import.
"""
import json
import logging
from pathlib import Path
from urllib import request
from urllib.error import HTTPError, URLError

from harborrl.models.qwen import QwenModelAdapter
from harborrl.profiling import Span, emit_event, profiled
from harborrl.profiling.events import current
from harborrl.profiling.inference import request_metrics, turn_tokens

from harborrl.trajectories.native import digest, finite, publish

from .messages import ProtocolError


def rejection(error, code):
    # Preserve the public exception class and message (also used by the trace seal).
    error.reason_code = code
    return error


class SGLangBackend:
    def __init__(self, endpoint, tokenizer, model_adapter, *, tokenizer_digest,
                 template_digest, timeout=120, max_context=32768,
                 audited_raw_logprobs=False, sampling_seed=None, rejected_root=None,
                 invalid_tool_json="strict"):
        if invalid_tool_json not in ("strict", "verbatim_text"):
            raise ValueError("invalid_tool_json must be strict or verbatim_text")
        self.invalid_tool_json = invalid_tool_json
        if sampling_seed is not None and (type(sampling_seed) is not int or not 0 <= sampling_seed < 2**31):
            raise ValueError('sampling_seed must be null or an integer in 0..2147483647')
        self.endpoint = endpoint.rstrip("/")
        self.engine_hosts = None
        self.tokenizer = tokenizer
        self.model_adapter = model_adapter
        self.tokenizer_digest, self.template_digest = tokenizer_digest, template_digest
        self.timeout, self.max_context = timeout, max_context
        self.audited_raw_logprobs = audited_raw_logprobs
        self.sampling_seed = sampling_seed
        self.rejected_root = Path(rejected_root) if rejected_root is not None else None
        self.opener = request.build_opener(request.ProxyHandler({}))

    @profiled("inference.tokenize")
    def prepare(self, converted):
        ids = self.model_adapter.render_chat(self.tokenizer, converted)
        if len(ids) + converted["sampling"]["max_new_tokens"] > self.max_context:
            raise rejection(ProtocolError("context budget exceeded; implicit truncation is forbidden"),
                            "token_validation.input_ids")
        return ids

    def count_tokens(self, converted):
        return len(self.prepare(converted))

    def weight_version(self, endpoint=None):
        target = endpoint or self.endpoint
        req = request.Request(target + "/get_weight_version")
        with self.opener.open(req, timeout=self.timeout) as response:
            payload = json.load(response)
        version = payload.get("weight_version")
        if not isinstance(version, str) or not version.strip():
            raise ValueError("missing serving weight version")
        return version

    def pool_states(self):
        req = request.Request(self.endpoint + "/workers")
        with self.opener.open(req, timeout=self.timeout) as response:
            payload = json.load(response)
        workers = payload.get("workers") if isinstance(payload, dict) else None
        if not isinstance(workers, list) or not workers:
            raise ValueError("serving router returned no workers")
        if self.engine_hosts is not None:
            from harborrl.platform.policy_pool import validate_worker_routes
            validate_worker_routes(workers, self.engine_hosts)
        states = []
        for worker in workers:
            endpoint = worker.get("url") if isinstance(worker, dict) else None
            if not isinstance(endpoint, str) or not endpoint.strip():
                raise ValueError("serving router returned an invalid worker URL")
            endpoint = endpoint.rstrip("/")
            states.append({
                "endpoint": endpoint,
                "healthy": True,
                "weight_version": self.weight_version(endpoint),
            })
        return states

    def generate(self, converted, identity, response_id):
        output = None
        payload = None
        try:
            ids = self.prepare(converted)
            payload = self._payload(ids, converted, identity)
            req = request.Request(self.endpoint + "/generate", data=json.dumps(payload).encode(),
                                  headers={"Content-Type": "application/json"})
            with Span("inference.request") as timing:
                with self.opener.open(req, timeout=self.timeout) as response:
                    try:
                        output = json.load(response)
                    except ValueError as exc:
                        raise rejection(exc, 'output_format.response_body')
            result = self.decode(output, payload, converted, identity, response_id)
            if current()['settings']['mode'] != 'off':
                turn_tokens(ids, result['output_ids'])
                result['profile_metrics'] = request_metrics(output.get('meta_info', {}), timing.duration,
                                                            len(ids), len(result.get('output_ids', [])))
            return result
        except (TimeoutError, URLError) as exc:
            if (isinstance(exc, TimeoutError) or isinstance(getattr(exc, 'reason', None), TimeoutError)
                    or isinstance(exc, HTTPError) and exc.code in (408, 504)):
                rejection(exc, 'timeout.generate')
                emit_event('inference.rejection', attributes={'error_type': exc.reason_code})
                if self.rejected_root is not None:
                    path = self.rejected_root / digest(identity.to_dict()) / (digest(response_id) + '.json')
                    try:
                        publish(path, {'identity': identity.to_dict(), 'response_id': response_id,
                                       'training_use': False, 'error_type': type(exc).__name__,
                                       'reason_code': exc.reason_code})
                    except (OSError, ValueError) as storage_error:
                        logging.getLogger(__name__).warning('Timeout evidence unavailable (%s)',
                                                            type(storage_error).__name__)
            raise
        except (ValueError, TypeError, KeyError) as exc:
            code = getattr(exc, 'reason_code', 'protocol_field.generate')
            rejection(exc, code)
            emit_event('inference.rejection', attributes={'error_type': code})
            from harborrl.rollout.harbor_job.coordinator import notify_rejection
            try:
                notify_rejection(identity, response_id, code, current()['root'])
                if self.rejected_root is not None:
                    evidence = {"identity": identity.to_dict(), "response_id": response_id,
                        "error_type": type(exc).__name__, "reason_code": code, "training_use": False,
                        "serving_input": payload, "converted_request": converted,
                        "serving_output": output, "serving_output_digest": digest(output)}
                    path = self.rejected_root / digest(identity.to_dict()) / (digest(response_id) + '.json')
                    publish(path, evidence)
            except (OSError, ValueError, TypeError) as storage_error:
                # Diagnostic I/O must never turn a confirmed rejection into a transport retry.
                raise ValueError('rejected generation evidence could not be persisted') from storage_error
            raise

    def _payload(self, ids, converted, identity):
        sampling = dict(converted['sampling'])
        if self.sampling_seed is not None:
            sampling['sampling_seed'] = int(digest({
                'seed': self.sampling_seed, 'batch': identity.batch_id,
                'group': identity.group_id, 'slot': identity.slot_id,
                'task': identity.task_digest, 'input_ids': ids,
            }), 16) % 2**31
        return {"input_ids": ids, "sampling_params": sampling,
                "return_logprob": True, "stream": False}

    def _verbatim_allowed(self, output, output_ids, decoded, sampling):
        # The ordinary decoder permits a trimmed stop string and unverified
        # logprobs. Neither is sufficient evidence for this terminal action.
        meta = output["meta_info"]
        finish = meta["finish_reason"]
        matched = finish.get("matched")
        count = meta.get("completion_tokens", len(output_ids))
        reported = output.get("output_ids", output_ids)
        return (self.invalid_tool_json == "verbatim_text"
                and type(self.model_adapter) is QwenModelAdapter
                and self.audited_raw_logprobs is True
                and isinstance(meta["weight_version"], str)
                and isinstance(reported, list) and all(type(i) is int for i in reported)
                and type(count) is int and count == len(output_ids) <= sampling["max_new_tokens"]
                and decoded == output["text"] and finish["type"] == "stop"
                and (matched is None or (type(matched) is int
                     and matched == output_ids[-1] == getattr(self.tokenizer, "eos_token_id", None))))

    @profiled("inference.decode_validate")
    def decode(self, output, payload, converted, identity, response_id):
        if not isinstance(output, dict):
            raise rejection(TypeError('generation response must be an object'), 'output_format.response_body')
        meta = output.get("meta_info", {})
        if not isinstance(meta, dict):
            raise rejection(TypeError('generation metadata must be an object'), 'protocol_field.meta_info')
        if str(meta.get("weight_version", "")) != identity.policy_version:
            raise rejection(ValueError("missing or mismatched generation-time weight version"),
                            "protocol_field.meta_info.weight_version")
        rows = meta.get("output_token_logprobs")
        if not isinstance(rows, list) or not rows or any(
            not isinstance(r, (list, tuple)) or len(r) < 2 or not finite(r[0]) or r[0] > 0
            or type(r[1]) is not int or r[1] < 0 for r in rows
        ):
            raise rejection(ValueError("missing or malformed generation logprobs"),
                            "token_validation.meta_info.output_token_logprobs")
        text = output.get("text")
        if not isinstance(text, str):
            raise rejection(TypeError("missing generation text"),
                            "output_format.text")
        output_ids = [row[1] for row in rows]
        reported_ids = output.get("output_ids")
        if reported_ids is not None and reported_ids != output_ids:
            raise rejection(ValueError("serving output token IDs disagree with logprob evidence"),
                            "token_validation.output_ids")
        try:
            decoded = self.tokenizer.decode(output_ids, skip_special_tokens=True)
        except (ValueError, TypeError, KeyError) as exc:
            raise rejection(exc, 'token_validation.output_ids')
        finish = meta.get("finish_reason", {})
        if not isinstance(finish, dict) or finish.get("type") not in ("stop", "length"):
            raise rejection(ValueError("unsupported serving finish reason"),
                            "protocol_field.meta_info.finish_reason")
        # SGLang may omit the explicitly matched terminal stop string from text.
        # Nothing else may be dropped, appended, or whitespace-normalized.
        matched = finish.get("matched")
        stop_sequence = matched if (finish["type"] == "stop" and isinstance(matched, str)
                                    and matched in converted["sampling"]["stop"]) else None
        if decoded != text and not (stop_sequence and decoded == text + stop_sequence):
            raise rejection(ValueError("serving text disagrees with output token IDs"),
                            "token_validation.text")
        format_evidence = {}
        try:
            blocks = self.model_adapter.parse_output(text, response_id=response_id, tools=converted["tools"])
        except ProtocolError as exc:
            if not exc.verbatim_reason or not self._verbatim_allowed(output, output_ids, decoded, converted["sampling"]):
                raise rejection(exc, 'output_format.text')
            blocks = [{"type": "text", "text": text}]
            format_evidence["verbatim_reason"] = exc.verbatim_reason
        except (ValueError, TypeError, KeyError) as exc:
            raise rejection(exc, 'output_format.text')
        has_tools = any(b["type"] == "tool_use" for b in blocks)
        declared = {tool['function']['name'] for tool in converted['tools']}
        unavailable = [{'id': b['id'], 'name': b['name']} for b in blocks
                       if b['type'] == 'tool_use' and b['name'] not in declared]
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        eos = finish["type"] == "stop" and finish.get("matched") == eos_id
        reason = "max_tokens" if finish["type"] == "length" else (
            "tool_use" if has_tools else "stop_sequence" if stop_sequence else "end_turn")
        result = {"input_ids": payload["input_ids"], "output_ids": output_ids,
                "logprobs": [r[0] for r in rows], "logprob_semantics": "raw_model" if self.audited_raw_logprobs else "unverified",
                "engine_id": self.endpoint, "policy_version": str(meta["weight_version"]),
                "tokenizer_digest": self.tokenizer_digest, "template_digest": self.template_digest,
                "serving_input": payload, "evidence_kind": "serving", "content": blocks,
                "finish_reason": reason, "stop_sequence": stop_sequence, "eos": eos,
                "sampling": converted["sampling"],
                "model_output_text": text, "unavailable_tool_calls": unavailable,
                "serving_output_digest": digest(output), **format_evidence}
        if format_evidence:
            emit_event("inference.invalid_tool_json.verbatim_text",
                       attributes={"reason": format_evidence["verbatim_reason"]})
        return result
