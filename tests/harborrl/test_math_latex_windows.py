"""Windows math_latex_v1 process boundary and CLI error handling."""
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from harborrl.math import _latex_windows as worker, data
from harborrl.reward_cli import main


def test_timeout_terminates_real_process(monkeypatch):
    children = []
    popen = subprocess.Popen

    def record_child(*args, **kwargs):
        child = popen(*args, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(subprocess, "Popen", record_child)
    monkeypatch.setattr(worker, "_TIMEOUT_SECONDS", 0.001)
    with pytest.raises(ValueError, match="math_latex_v1 timed out"):
        worker.verify_windows("$5$", "5")
    child, = children
    assert child.returncode is not None and child.returncode != 0


def test_child_uses_outer_deadline_and_surfaces_errors(monkeypatch):
    def parse(text, *, parsing_timeout, raise_on_error):
        assert parsing_timeout is None and raise_on_error is True
        return [text]

    def verify(gold, answer, *, timeout_seconds, raise_on_error):
        assert timeout_seconds is None and raise_on_error is True
        assert gold == ["$5$"] and answer == ["$6$"]
        raise RuntimeError("comparison failed")

    monkeypatch.setitem(sys.modules, "math_verify", SimpleNamespace(parse=parse, verify=verify))
    with pytest.raises(RuntimeError, match="comparison failed"):
        worker._score("$6$", " 5 ")
    monkeypatch.setitem(sys.modules, "math_verify", None)
    with pytest.raises(ImportError, match="requires the math_verify package"):
        worker._score("$6$", "5")


@pytest.fixture
def latex_cli(tmp_path, monkeypatch):
    # Exercise the Windows branch on other CI platforms without changing sys.platform.
    monkeypatch.setattr(data, "sys", SimpleNamespace(platform="win32"))
    task = {"task_id": "latex", "problem_id": "p", "prompt": "Compute 2+3", "reference": "5",
            "verifier": "math_latex_v1", "split": "test", "source": "fixture", "license": "MIT"}
    samples = tmp_path / "samples.jsonl"
    (tmp_path / "tasks.jsonl").write_text(json.dumps(task), encoding="utf-8")
    samples.write_text(json.dumps({"task_id": "latex", "response": r"$\boxed{5}$"}), encoding="utf-8")
    return ["test", "--dataset", str(tmp_path), "--samples", str(samples), "--json"]


def test_real_cli_json(latex_cli, capsys):
    pytest.importorskip("math_verify")
    assert main(latex_cli) == 0
    captured = capsys.readouterr()
    assert not captured.err
    row = json.loads(captured.out)["groups"][0]["samples"][0]
    assert (row["status"], row["reward"], row["parsed"]) == ("correct", 1.0, "5")


@pytest.mark.parametrize("failure, message", [
    (OSError("cannot launch"), "could not start Python verifier"),
    (subprocess.CompletedProcess([], 1, b"", b"ImportError: missing math_verify"), "missing math_verify"),
    (subprocess.CompletedProcess([], 1, b"", b"RuntimeError: comparison failed"), "comparison failed"),
    (subprocess.CompletedProcess([], 0, b"noise"), "invalid JSON"),
    (subprocess.CompletedProcess([], 0, b'["false", "5"]'), "invalid result"),
])
def test_cli_verifier_failure_is_not_a_score(latex_cli, monkeypatch, capsys, failure, message):
    def run(*args, **kwargs):
        if isinstance(failure, Exception):
            raise failure
        return failure

    monkeypatch.setattr(subprocess, "run", run)
    assert main(latex_cli) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert "math_latex_v1" in captured.err and message in captured.err


def test_windows_length_and_json_boundary(monkeypatch):
    monkeypatch.setattr(data, "sys", SimpleNamespace(platform="win32"))
    response = ('"\n$π$\\' + "x" * 16384)[:16384]
    calls = []

    def run(args, *, input, capture_output, timeout):
        assert args == [sys.executable, worker.__file__]
        assert capture_output and 0 < timeout <= 15
        calls.append(json.loads(input))
        return subprocess.CompletedProcess(args, 0, b'[null, null]', b"library warning")

    monkeypatch.setattr(subprocess, "run", run)
    assert data.verify(response + "x", "5", "math_latex_v1")["status"] == "unsupported"
    assert data.verify(response, "5", "math_latex_v1")["status"] == "unparseable"
    assert calls == [{"response": response, "reference": "5"}]
