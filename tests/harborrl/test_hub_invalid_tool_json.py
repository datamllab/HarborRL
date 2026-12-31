"""CPU contract tests only. SGLang, tokenizer, sessions and verifier evidence are synthetic."""
import io
import json
import sys
from copy import deepcopy
from types import SimpleNamespace

import pytest
from test_native_contracts import SAMPLING, identity, receipt
from test_native_gateway import payload

from harborrl.deployment import hub_rollout_executor
from harborrl.gateway.messages import ProtocolError, sse_events
from harborrl.gateway.server import Gateway
from harborrl.gateway.sglang_backend import SGLangBackend
from harborrl.gateway.trace import TraceRegistry
from harborrl.models.qwen import QwenModelAdapter
from harborrl.profiling.events import scope, writer
from harborrl.rollout.exporters.native import export_group
from harborrl.rollout.harbor_job.audit import audit_session
from harborrl.rollout.harbor_job.coordinator import GroupSlots
from harborrl.trajectories.native import assemble, digest, read_json, require_ready, validate_v2

MODE = 'HARBORRL_HUB_INVALID_TOOL_JSON'
EVENT = 'inference.invalid_tool_json.verbatim_text'
BAD = ' \n<tool_call>\n{"name":"Edit","arguments":oops}\n</tool_call>\t'
VALID = '<tool_call>{"name":"Edit","arguments":{"value":1}}</tool_call>'
TOOLS = [{'name': 'Edit', 'input_schema': {'type': 'object'}}]


class FakeEngine:
    """Test-only fixed token mapping independent of the HTTP response after construction."""
    eos_token_id = 14

    def __init__(self, text):
        self.text = text
        self.calls = []
        self.output = {'text': text, 'output_ids': [13, 14], 'meta_info': {
            'weight_version': '1', 'output_token_logprobs': [[-.2, 13], [-.3, 14]],
            'completion_tokens': 2, 'finish_reason': {'type': 'stop', 'matched': 14}}}

    def get_vocab(self):
        return {'test': 11}

    def apply_chat_template(self, *args, **kwargs):
        return [11, 12]

    def decode(self, ids, skip_special_tokens):
        assert ids == [13, 14] and skip_special_tokens
        return self.text

    def open(self, request, timeout):
        self.calls.append(json.loads(request.data))
        return io.BytesIO(json.dumps(self.output).encode())


def make_gateway(tmp_path, text=BAD, *, audited=True, mode='verbatim_text'):
    engine = FakeEngine(text)
    backend = SGLangBackend('http://test-engine', engine, QwenModelAdapter(),
        tokenizer_digest='tok', template_digest='tpl', audited_raw_logprobs=audited,
        invalid_tool_json=mode)
    backend.opener = engine
    return Gateway(TraceRegistry(tmp_path / 'traces'), backend, model='policy'), engine


def write_test_session(tmp_path, message):
    path = tmp_path / 'test-only-session.jsonl'
    path.write_text(json.dumps({'type': 'assistant', 'sessionId': 'test-only',
                                'version': '2.1.141', 'message': message}), encoding='utf8')
    return path


def test_four_slots_verbatim_session_audit_and_export(tmp_path):
    trajectories = []
    rewards = [0, 1, 0, .75]
    for slot, text in enumerate(['first', 'second', 'third', BAD]):
        ident = identity(str(slot))
        evaluation = receipt(tmp_path, ident, rewards[slot])
        trial = evaluation['harbor_trial_id']
        gateway, engine = make_gateway(tmp_path, text)
        registry = gateway.registry
        token = registry.register(ident, trial)
        gateway.profiling, gateway.profile_root = {'mode': 'metrics'}, tmp_path
        aid, message = gateway.generate(token, payload(tools=TOOLS, stream=True))
        assert message['content'] == [{'type': 'text', 'text': text}]
        assert message['stop_reason'] == 'end_turn' and message['stop_sequence'] is None
        assert [event['delta'] for name, event in sse_events(message) if name == 'content_block_delta'] == [
            {'type': 'text_delta', 'text': text}]
        registry.delivery(aid, message['id'], 'sent')
        registry.close(aid)
        session = write_test_session(tmp_path / aid, message)
        audit = audit_session(session, registry, aid, cli_version='2.1.141')
        turns, seal = registry.seal(aid)
        turn, = turns
        assert audit['consumed_response_ids'] == [message['id']]
        assert turn['consumption_ref'] == audit['evidence_ref'] and turn['delivery'] == 'consumed_confirmed'
        assert turn['response'] == message and turn['model_output_text'] == text
        assert turn['unavailable_tool_calls'] == [] and 'tool_rejection_ref' not in turn
        assert turn.get('verbatim_reason') == ('qwen_tool_json_syntax' if slot == 3 else None)
        assert turn['serving_output_digest'] == digest(engine.output)
        assert turn['policy_version'] == ident.policy_version and turn['sampling'] == SAMPLING
        assert engine.calls == [turn['serving_input']] and engine.calls[0]['sampling_params'] == SAMPLING
        ir = assemble(ident, trial, turns, seal, evaluation)
        assert not validate_v2(ir) and ir['readiness'] == 'CONTRACT_READY'
        trajectories.append(ir)

    with scope(root=tmp_path, role='gateway', settings={'mode': 'metrics'}):
        target = writer()
        target.close()
    events = [json.loads(line) for line in target.path.read_text(encoding='utf8').splitlines()]
    event, = [item for item in events if item['stage'] == EVENT]
    assert event['attributes'] == {'reason': 'qwen_tool_json_syntax'}
    assert event['context']['response_id'] == message['id']
    assert 'oops' not in json.dumps(event) and 'hello' not in json.dumps(event)
    assert not any(item['stage'] == 'inference.rejection' for item in events)
    with pytest.raises(ValueError, match='synthetic_evidence'):
        export_group(trajectories, 4)
    with pytest.raises(ValueError, match='complete group'):
        export_group(trajectories[:3], 4, allow_synthetic=True)
    batch = export_group(trajectories, 4, allow_synthetic=True)
    assert batch['trajectory_count'] == len(batch['records']) == 4
    assert [r['training_reward'] for r in batch['records']] == rewards
    last = batch['records'][-1]
    assert last['tokens'] == [11, 12, 13, 14] and last['old_logprobs'] == [-.2, -.3]
    assert last['loss_mask'] == [0, 0, 1, 1] and not last['padding']

    # Rehashing the outer seal must not turn an inconsistent action into training data.
    forged = deepcopy(ir)
    turn = forged['turns'][0]
    turn['model_output_text'] = VALID
    turn['response']['content'][0]['text'] = VALID
    turn['response_digest'] = digest(turn['response'])
    turn['consumed_content_digest'] = digest(turn['response']['content'])
    forged['trace_seal']['turns_digest'] = digest(forged['turns'])
    assert 'verbatim_tool_json_evidence' in validate_v2(forged)

    for field, value in [('model_output_text', VALID), ('consumed_content_digest', 'fake'),
                         ('consumption_ref', ''), ('verbatim_reason', None), ('finish_reason', 'max_tokens')]:
        forged = deepcopy(ir)
        forged['turns'][0][field] = value
        forged['trace_seal']['turns_digest'] = digest(forged['turns'])
        with pytest.raises(ValueError, match='verbatim_tool_json_evidence'):
            require_ready(forged, allow_synthetic=True)


@pytest.mark.parametrize('fault', ['missing', 'changed', 'unknown_delivery'])
def test_verbatim_requires_actual_consumption(tmp_path, fault):
    gateway, engine = make_gateway(tmp_path)
    registry = gateway.registry
    ident = identity()
    evaluation = receipt(tmp_path, ident, 1)
    trial = evaluation['harbor_trial_id']
    aid, message = gateway.generate(registry.register(ident, trial), payload(tools=TOOLS))
    registry.delivery(aid, message['id'], 'delivery_unknown' if fault == 'unknown_delivery' else 'sent')
    registry.close(aid)
    if fault == 'changed':
        message['content'][0]['text'] = BAD.strip()
    session = write_test_session(tmp_path, message)
    if fault == 'missing':
        session.write_text('', encoding='utf8')
    with pytest.raises(ValueError):
        audit_session(session, registry, aid)
    turns, seal = registry.seal(aid)
    assert seal['errors'] == ['unconfirmed_consumption'] and len(engine.calls) == 1
    ir = assemble(ident, trial, turns, seal, evaluation)
    assert ir['readiness'] == 'EVAL_ONLY' and 'consumption' in validate_v2(ir)


def test_valid_tool_stays_executable(tmp_path):
    gateway, engine = make_gateway(tmp_path, VALID)
    aid, message = gateway.generate(gateway.registry.register(identity(), 'trial'), payload(tools=TOOLS))
    assert message['stop_reason'] == 'tool_use'
    block, = message['content']
    assert block == {'type': 'tool_use', 'name': 'Edit', 'input': {'value': 1},
                     'id': f"toolu_{message['id']}_0"}
    assert len(engine.calls) == 1 and aid == identity().attempt_id


@pytest.mark.parametrize('text', [
    BAD + VALID, VALID + BAD, BAD + BAD, 'prefix' + BAD, BAD + 'suffix',
    '<think>private</think>' + BAD, BAD.replace('</tool_call>', ''),
    BAD.replace('oops', '<tool_call>oops'), BAD.replace('oops}', 'oops'),
    BAD.replace('oops', '"unfinished'), BAD.replace('oops', '[]'),
    BAD.replace('oops', '{}{}'), '<tool_call>{bad}{"name":"Edit","arguments":{}}</tool_call>',
    '<tool_call></tool_call>', '<tool_call>{"name":"Edit","arguments":{},"extra":1}</tool_call>',
    *[BAD.replace('oops', '{"x":' + value + '}') for value in ('NaN', 'Infinity', '-Infinity', '1e999')],
    BAD.replace('oops', 'oops,"x":NaN'), BAD.replace('oops', 'oops,"x":1e999'),
], ids=lambda text: digest(text)[:8])
def test_unsafe_or_non_syntax_errors_still_reject(tmp_path, text):
    gateway, engine = make_gateway(tmp_path, text)
    token = gateway.registry.register(identity(), 'trial')
    with pytest.raises(ProtocolError) as caught:
        gateway.generate(token, payload(tools=TOOLS))
    assert caught.value.reason_code == 'output_format.text' and len(engine.calls) == 1
    assert gateway.registry.has_nontransport_failure(identity().attempt_id)


@pytest.mark.parametrize('fault', ['version', 'missing_logprob', 'positive', 'nan', 'ids', 'count',
                                    'text', 'abort', 'length', 'matched', 'stop_string', 'unaudited'])
def test_bad_serving_evidence_never_falls_back(tmp_path, fault):
    gateway, engine = make_gateway(tmp_path, audited=fault != 'unaudited')
    meta = engine.output['meta_info']
    if fault == 'version':
        meta['weight_version'] = '2'
    elif fault in ('missing_logprob', 'positive', 'nan'):
        meta['output_token_logprobs'][1][0] = {'missing_logprob': None, 'positive': .1, 'nan': float('nan')}[fault]
    elif fault == 'ids':
        engine.output['output_ids'] = [13, 15]
    elif fault == 'count':
        meta['completion_tokens'] = 3
    elif fault == 'text':
        engine.output['text'] = BAD.strip()
    elif fault in ('abort', 'length'):
        meta['finish_reason'] = {'type': fault}
    elif fault == 'matched':
        meta['finish_reason']['matched'] = 13
    elif fault == 'stop_string':
        meta['finish_reason']['matched'] = 'stop'
        engine.text += 'stop'
    stop = ['stop'] if fault == 'stop_string' else []
    ident = identity(sampling_digest=digest({**SAMPLING, 'stop': stop}))
    token = gateway.registry.register(ident, 'trial')
    with pytest.raises(ValueError):
        gateway.generate(token, payload(tools=TOOLS, stop_sequences=stop))
    assert len(engine.calls) == 1 and gateway.registry.has_nontransport_failure(ident.attempt_id)
    gateway.registry.close(ident.attempt_id)
    assert gateway.registry.seal(ident.attempt_id)[0] == []


@pytest.mark.parametrize('setting', [None, 'strict', 'verbatim_text', 'typo', ''])
def test_live_hub_executor_reads_only_worker_environment(tmp_path, monkeypatch, setting):
    # Stop before binding a socket or launching a sandbox. Exercise the actual live backend wiring.
    monkeypatch.delenv(MODE, raising=False)
    if setting is not None:
        monkeypatch.setenv(MODE, setting)
    monkeypatch.setenv('HARBORRL_HUB_ATTEMPT_MIRROR', str(tmp_path / 'mirror'))
    options = dict(run_root=tmp_path, task_path='test-only', profile={}, runner_python=sys.executable,
                   source_dir='.', gateway_host='127.0.0.1')
    if setting in ('typo', ''):
        with pytest.raises(ValueError, match=MODE):
            hub_rollout_executor.RolloutExecutor(**options)
        return
    engine = FakeEngine(BAD)
    auto = SimpleNamespace(from_pretrained=lambda *args, **kwargs: engine)
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(AutoTokenizer=auto))
    captured = []

    class GatewayReady(Exception):
        pass

    def capture(gateway, **kwargs):
        captured.append(gateway)
        raise GatewayReady

    monkeypatch.setattr(hub_rollout_executor, 'make_server', capture)
    executor = hub_rollout_executor.RolloutExecutor(**options)
    override = 'strict' if setting == 'verbatim_text' else 'verbatim_text'
    with pytest.raises(GatewayReady):
        executor.execute({'task_id': 'test-only', 'hf_ckpt': 'test-only', 'audited_raw_logprobs': True,
                          'serving_endpoint': 'http://test-engine', 'invalid_tool_json': override, MODE: override})
    gateway, = captured
    gateway.backend.opener = engine
    ident = identity()
    registry = gateway.registry
    token = registry.register(ident, 'trial')
    if setting == 'verbatim_text':
        # SGLang can report the token IDs exclusively in the logprob rows.
        del engine.output['output_ids']
        del engine.output['meta_info']['finish_reason']['matched']
        aid, message = gateway.generate(token, payload(tools=TOOLS))
        assert message['content'] == [{'type': 'text', 'text': BAD}]
        registry.delivery(aid, message['id'], 'sent')
        with pytest.raises(ValueError, match='already ended'):
            gateway.generate(token, payload(tools=TOOLS))
    else:
        group = GroupSlots([ident, identity('1')])
        group.start(ident.slot_id)
        with pytest.raises(ProtocolError, match='invalid generated tool JSON'):
            gateway.generate(token, payload(tools=TOOLS))
        assert group.rejection_reason(ident) == 'output_format.text'
        assert registry.has_nontransport_failure(ident.attempt_id)
        assert not registry.transport_failure_only(ident.attempt_id)
        registry.close(ident.attempt_id)
        turns, seal = registry.seal(ident.attempt_id)
        assert not turns and seal['errors'] == ['ProtocolError']
        generated, = registry.root.glob('*/generated/*.json')
        assert read_json(generated)['error'] == 'ProtocolError'
    assert len(engine.calls) == 1
