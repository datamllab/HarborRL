"""CPU-only offline reward diagnostics, including the public module entry point."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from harborrl.reward_cli import main

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples/math"


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _args(samples, dataset=EXAMPLES):
    return ["test", "--dataset", str(dataset), "--samples", str(samples)]


def _answers(*values, task_id="train-04", **fields):
    return [{"task_id": task_id, "response": value, **fields} for value in values]


def test_module_entry_real_exact_rational_counterexample(tmp_path):
    path = _jsonl(tmp_path / "answers.jsonl", _answers("7", "6", "5", "?"))
    process = subprocess.run(
        [sys.executable, "-m", "harborrl.reward_cli", *_args(path), "--json"],
        cwd=ROOT, capture_output=True, text=True, timeout=30,
    )
    assert process.returncode == 0, process.stderr
    report = json.loads(process.stdout)
    assert report["trainable"] is False
    assert report["summary"]["status_counts"] == {
        "correct": 0, "incorrect": 3, "unparseable": 1, "unsupported": 0,
    }
    group, = report["groups"]
    assert group["group_id"] == group["task_id"] == "train-04"
    assert group["verifier"] == "exact_rational_v1"
    assert group["mean"] == -0.75
    assert group["variance"] == 0.1875
    assert [s["reward"] for s in group["samples"]] == [-1, -1, -1, 0]
    assert [s["advantage"] for s in group["samples"]] == [-0.25, -0.25, -0.25, 0.75]
    assert set(group["warnings"]) == {
        "positive_advantage_without_correct_answer", "unparseable_outscores_incorrect",
    }


@pytest.mark.parametrize("blank", ["", " \t\n "])
def test_empty_response_outscores_wrong_answers(tmp_path, capsys, blank):
    path = _jsonl(tmp_path / "answers.jsonl", _answers("7", "6", "5", blank))
    assert main([*_args(path), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    group, = report["groups"]
    assert report["summary"]["empty_responses"] == 1
    assert report["summary"]["status_counts"]["unparseable"] == 1
    assert [row["empty_response"] for row in group["samples"]] == [False, False, False, True]
    empty = group["samples"][-1]
    assert empty["status"] == "unparseable" and empty["reward"] == 0
    assert empty["advantage"] == 0.75
    assert "unparseable_outscores_incorrect" in group["warnings"]
    assert "positive_advantage_without_correct_answer" in group["warnings"]


def test_text_distinguishes_empty_from_other_unparseable(tmp_path, capsys):
    path = _jsonl(tmp_path / "answers.jsonl", _answers("?", "", "  "))
    assert main(_args(path)) == 0
    text = capsys.readouterr().out
    assert text.count("empty_response=true") == 2
    assert text.count("empty_response=false") == 1
    assert "empty_responses=2" in text and "unparseable=3" in text


def test_gsm8k_all_correct_and_singleton(tmp_path, capsys):
    task = {"task_id": "gsm", "problem_id": "p", "prompt": "2 * 4?", "reference": "8",
            "verifier": "gsm8k_numeric_v1", "split": "test", "source": "test", "license": "MIT"}
    dataset = _jsonl(tmp_path / "math.jsonl", [task])
    rows = (_answers("7", "6", "5", "?", task_id="gsm")
            + _answers("8", task_id="gsm", group_id="all_correct")
            + _answers("5", task_id="gsm", group_id="one")
            + _answers("#### 8", task_id="gsm", group_id="all_correct"))
    path = _jsonl(tmp_path / "answers.jsonl", rows)
    assert main([*_args(path, dataset), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    wrong, correct, singleton = report["groups"]
    assert wrong["status_counts"] == {"incorrect": 3, "unparseable": 1}
    assert wrong["mean"] == 0
    assert correct["mean"] == 1
    assert correct["status_counts"] == {"correct": 2}
    for group in (wrong, correct):
        assert group["warnings"] == ["zero_variance"]
        assert group["variance"] == 0
        assert all(s["advantage"] == 0 for s in group["samples"])
    assert singleton["samples"][0]["advantage"] is None
    assert singleton["warnings"] == ["singleton_no_grpo_advantage"]
    assert report["summary"]["zero_variance_groups"] == 2
    assert report["summary"]["singleton_groups"] == 1


def test_default_groups_are_per_task_and_centered_without_scaling(tmp_path, capsys):
    rows = _answers("8") + _answers("2", task_id="train-01") + _answers("?", "7", "6")
    path = _jsonl(tmp_path / "answers.jsonl", rows)
    assert main([*_args(path), "--json"]) == 0
    mixed, other = json.loads(capsys.readouterr().out)["groups"]
    assert [row["advantage"] for row in mixed["samples"]] == [1.25, 0.25, -0.75, -0.75]
    assert mixed["warnings"] == ["unparseable_outscores_incorrect"]
    assert other["task_id"] == "train-01" and other["size"] == 1


def test_text_report_and_inert_response(tmp_path, capsys):
    marker = tmp_path / "unexpected"
    script = f"__import__('pathlib').Path({str(marker)!r}).touch()"
    path = _jsonl(tmp_path / "answers.jsonl", _answers("7", script, "x" * 16385))
    assert main(_args(path)) == 0
    assert not marker.exists()
    text = capsys.readouterr().out
    assert "trainable=false" in text
    assert "line=1 status=incorrect reward=-1 advantage=-0.666667" in text
    assert "incorrect=1 unparseable=1 unsupported=1" in text
    assert "WARNING unparseable_outscores_incorrect" in text


@pytest.mark.parametrize("bad, message", [
    ("", "Empty sample"), ("{bad", "line 1"), ("\n", "line 1"), ("[]", "line 1"),
    ('{"task_id":"train-04","response":"8","response":"7"}', "duplicate field"),
    ('{"task_id":"train-04"}', "response"),
    ('{"task_id":"train-04","response":8}', "response"),
    ('{"task_id":"train-04","response":null}', "response"),
    ('{"task_id":" ","response":""}', "task_id"),
    ('{"task_id":"train-04","response":"8","group_id":" "}', "group_id"),
    ('{"task_id":"missing","response":"8"}', "unknown task_id"),
    ('{"task_id":"train-04","response":"8","reward_fn":"injected:score"}', "line 1"),
    ('{"task_id":"train-04","response":"8"}\n'
     '{"task_id":"train-01","group_id":"train-04","response":"2"}', "mixes tasks"),
])
def test_invalid_samples_fail_without_partial_output(tmp_path, capsys, bad, message):
    path = tmp_path / "answers.jsonl"
    path.write_text(bad, encoding="utf-8")
    assert main([*_args(path), "--json"]) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert message in captured.err


def test_explicit_local_reward_keeps_verifier_status(tmp_path, monkeypatch, capsys):
    module = tmp_path / "local_score.py"
    module.write_text('''
print("loaded plugin")
def score(prompt, response, reference, metadata):
    assert "2 * 4" in prompt and reference == "8"
    assert metadata["task_id"] == "train-04" and metadata["group_id"] == "custom"
    assert metadata["verifier"] == "exact_rational_v1"
    print("scored", response)
    return 3.5 if response == "7" else -0.5
''', encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    path = _jsonl(tmp_path / "answers.jsonl", _answers("7", "?", group_id="custom"))
    assert main([*_args(path), "--json", "--reward-fn", "local_score:score"]) == 0
    report = json.loads(capsys.readouterr().out)
    group, = report["groups"]
    assert report["reward_fn"] == "local_score:score"
    assert [s["status"] for s in group["samples"]] == ["incorrect", "unparseable"]
    assert [s["verifier_reward"] for s in group["samples"]] == [-1, 0]
    assert [s["reward"] for s in group["samples"]] == [3.5, -0.5]
    assert [s["advantage"] for s in group["samples"]] == [2, -2]
    assert group["warnings"] == ["positive_advantage_without_correct_answer"]


@pytest.mark.parametrize("spec", ["bad", "missing_reward_module:score", "math:pi", "math:unknown"])
def test_invalid_reward_import(tmp_path, capsys, spec):
    path = _jsonl(tmp_path / "answers.jsonl", _answers("8"))
    assert main([*_args(path), "--json", "--reward-fn", spec]) == 2
    assert "--reward-fn" in capsys.readouterr().err


@pytest.mark.parametrize("output", [[], ["--json"]])
def test_custom_reward_statistics_overflow(tmp_path, monkeypatch, capsys, output):
    def score(**kwargs):
        return 1e308 if kwargs["response"] == "  " else -1e308

    monkeypatch.setattr(sys.modules[__name__], "score", score, raising=False)
    path = _jsonl(tmp_path / "answers.jsonl", _answers("  ", "7"))
    assert main([*_args(path), *output, "--reward-fn", f"{__name__}:score"]) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert "reward statistics overflow" in captured.err


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), 10**400, True, "1", None,
                                   RuntimeError("bad reward"), SystemExit(0)])
def test_invalid_reward_result(tmp_path, monkeypatch, capsys, value):
    def score(**kwargs):
        if kwargs["response"] == "8":
            return 1
        if isinstance(value, BaseException):
            raise value
        return value

    monkeypatch.setattr(sys.modules[__name__], "score", score, raising=False)
    path = _jsonl(tmp_path / "answers.jsonl", _answers("8", "?"))
    assert main([*_args(path), "--json", "--reward-fn", f"{__name__}:score"]) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert "Sample line 2: --reward-fn failed" in captured.err
    assert "Traceback" not in captured.err
