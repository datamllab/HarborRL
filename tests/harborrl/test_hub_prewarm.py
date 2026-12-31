"""Exercise the rollout CLI and native executor without a Hub or checkpoint."""
import os
import signal
import sys
from types import SimpleNamespace

import pytest

from harborrl.deployment import hub_client as client
from harborrl.deployment import hub_rollout_executor as executor


@pytest.fixture
def worker(tmp_path, monkeypatch):
    token = tmp_path / 'token'
    token.write_text('example')
    profile = tmp_path / 'profile.json'
    profile.write_text('{}')
    argv = ['hub_client', '--hub-url', 'http://hub.example', '--node-id', 'worker',
            '--node-type', 'rollout', '--pull-wait-s', '0', '--token-file', str(token), '--working-dir', str(tmp_path),
            '--gateway-host', '127.0.0.1', '--task-path', 'example', '--profile', str(profile)]
    monkeypatch.setattr(sys, 'argv', argv)
    monkeypatch.setenv('HARBORRL_HUB_ATTEMPT_MIRROR', str(tmp_path / 'mirror'))
    monkeypatch.setenv('HARBORRL_PROFILING', '{"mode":"off"}')
    monkeypatch.setattr(executor, '_entry_pid', None)
    monkeypatch.setattr(executor, 'make_server', lambda *a, **kw: pytest.fail('unexpected gateway'))
    handlers = {}
    monkeypatch.setattr(signal, 'signal', handlers.__setitem__)
    events, reports = [], []

    def transport(url, data=None, *, token, method, **kwargs):
        if token != 'example':
            pytest.fail('missing authentication')
        events.append(method)
        if method == 'POST':
            reports.append(data['result'])
            return {}
        if events.count('GET') > 2:
            pytest.fail('unexpected poll')
        return {'task_id': f'task-{len(reports)}', 'request': {
            'prewarm_transformers': True, 'serving_endpoint': 'http://model.example',
            'hf_ckpt': f'checkpoint-{len(reports)}', 'tokenizer_digest': 'mismatch'}}

    def backoff(_):
        # Stop after two deliberately rejected requests, without a real sleep.
        if len(reports) != events.count('GET') or not reports:
            pytest.fail('unexpected polling error')
        if len(reports) == 2:
            handlers[signal.SIGTERM](signal.SIGTERM, None)

    monkeypatch.setattr(client, '_http_request', transport)
    monkeypatch.setattr(client, 'time', SimpleNamespace(monotonic=client.time.monotonic, sleep=backoff))
    return SimpleNamespace(events=events, reports=reports, handlers=handlers, token=token)


@pytest.mark.parametrize('enabled', [False, True])
def test_only_cli_warms_before_pull_and_live_requests_still_verify(worker, monkeypatch, capsys, enabled):
    class AutoTokenizer:
        @staticmethod
        def from_pretrained(checkpoint, *, trust_remote_code):
            worker.events.append((checkpoint, trust_remote_code, os.getpid()))
            return SimpleNamespace(get_vocab=lambda: {}, apply_chat_template=lambda *a, **kw: [1])

    class Transformers:
        @property
        def AutoTokenizer(self):
            worker.events.append(('import', os.getpid(), executor._entry_pid))
            return AutoTokenizer

    monkeypatch.setitem(sys.modules, 'transformers', Transformers())
    if enabled:
        sys.argv.append('--prewarm-transformers')
    client.main()

    pid = os.getpid()
    expected = [('import', pid, None)] if enabled else []
    for index in range(2):
        expected.extend(['GET', ('import', pid, pid), (f'checkpoint-{index}', True, pid), 'POST'])
        assert worker.reports[index]['error'].startswith('tokenizer digest mismatch:')
    assert worker.events == expected
    log = capsys.readouterr().out
    assert log.count('prewarm_transformers') == int(enabled)
    if enabled:
        assert f'pid={pid} status=ok duration_sec=' in log


def test_failed_prewarm_keeps_request_import_errors(worker, monkeypatch, capsys):
    class BrokenTransformers:
        @property
        def AutoTokenizer(self):
            worker.events.append('import')
            raise RuntimeError('dependency details')

    monkeypatch.setitem(sys.modules, 'transformers', BrokenTransformers())
    sys.argv.append('--prewarm-transformers')
    client.main()
    assert worker.events == ['import', 'GET', 'import', 'POST', 'GET', 'import', 'POST']
    assert worker.reports == [{'success': False, 'error': 'dependency details'}] * 2
    startup = capsys.readouterr().out.split('Starting rollout task')[0]
    assert 'status=failed error=RuntimeError duration_sec=' in startup
    assert 'dependency details' not in startup


@pytest.mark.parametrize('signum', [signal.SIGINT, signal.SIGTERM])
def test_signal_during_prewarm_prevents_first_pull(worker, monkeypatch, signum):
    class Transformers:
        @property
        def AutoTokenizer(self):
            worker.events.append('stop')
            worker.handlers[signum](signum, None)
            return object

    monkeypatch.setitem(sys.modules, 'transformers', Transformers())
    sys.argv.append('--prewarm-transformers')
    client.main()
    assert worker.events == ['stop']


@pytest.mark.parametrize('invalid', ['gpu', 'token', 'profile'])
def test_prewarm_requires_rollout_configuration(worker, monkeypatch, invalid):
    monkeypatch.setattr(client, '_prewarm_transformers', lambda: pytest.fail('unexpected prewarm'))
    if invalid == 'gpu':
        sys.argv[sys.argv.index('rollout')] = 'gpu'
    elif invalid == 'profile':
        del sys.argv[-2:]
    else:
        worker.token.write_text('')
    sys.argv.append('--prewarm-transformers')
    with pytest.raises(SystemExit) as exc:
        client.main()
    assert exc.value.code == (1 if invalid == 'token' else 2)
    assert not worker.events
