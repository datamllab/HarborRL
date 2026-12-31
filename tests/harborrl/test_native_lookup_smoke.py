"""Exercise the example entry point, including failures between execution and delivery."""
import json
from pathlib import Path

import pytest

from examples.native import cpu_contract_smoke as smoke


@pytest.mark.parametrize('case', ['pass', 'correct_guess', 'claim_only', 'foreign_id',
                                  'changed_result', 'error_result', 'wrong_answer', 'path_argument'])
def test_smoke_entry(case, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    original_policy = smoke.deterministic_policy
    original_execute = smoke.execute

    def policy(request):
        if case == 'correct_guess' or (case in ('changed_result', 'error_result')
                                       and request['messages'][-1]['role'] == 'tool'):
            return json.loads(next(Path.cwd().glob('*/table.json')).read_text())['target']
        if case == 'claim_only':
            return 'I called lookup.'
        if case == 'path_argument':
            return '<tool_call>{"name":"lookup","arguments":{"key":"../other"}}</tool_call>'
        if case == 'wrong_answer' and request['messages'][-1]['role'] == 'tool':
            return 'incorrect'
        return original_policy(request)

    def deliver(*args):
        result = original_execute(*args)
        if case == 'foreign_id':
            result['tool_use_id'] += '-other'
        elif case == 'changed_result':
            result['content'] = 'substituted'
        elif case == 'error_result':
            result['is_error'] = True
        return result

    monkeypatch.setattr(smoke, 'deterministic_policy', policy)
    monkeypatch.setattr(smoke, 'execute', deliver)
    status = smoke.main([])
    receipt = json.loads(capsys.readouterr().out)
    assert receipt['policy'] == 'deterministic-fixture'
    assert status == int(case != 'pass')
    assert receipt['reward'] == int(case == 'pass')
    assert len(receipt['executions']) == int(case not in ('correct_guess', 'claim_only', 'path_argument'))
    if case == 'pass':
        execution, = receipt['executions']
        assert receipt['requested_id'] == execution['tool_use_id'] == receipt['consumed_id']
        assert execution['result_sha256'] == receipt['consumed_sha256'] == receipt['answer_sha256']
    assert not list(tmp_path.iterdir())
