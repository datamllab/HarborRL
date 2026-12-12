"""CPU-only checks for local math task import."""

import hashlib
import json
import subprocess
import sys

import pytest

from harborrl.data import cli
from harborrl.math.data import TASK_FIELDS, load_tasks


def _args(path, *extra, verifier="exact_rational_v1"):
    return ["import", str(path), "--output", str(path.parent / "new"), "--source", "fixture",
            "--license", "MIT", "--verifier", verifier, *extra]


def test_module_round_trip(tmp_path):
    path = tmp_path / "input.jsonl"
    raw = ('{"question":"一加一？","answer":2}\n\n'
           '{"question":"half?","answer":"1/2","task_id":"a","problem_id":"p","split":"test"}\n').encode()
    path.write_bytes(raw)
    result = subprocess.run([sys.executable, "-m", "harborrl.data.cli", *_args(path, "--json")],
                            capture_output=True, text=True, check=True)
    out = tmp_path / "new"
    tasks = out / "tasks.jsonl"
    first, second = load_tasks(tasks)
    assert set(first) == set(second) == TASK_FIELDS
    assert first["prompt"] == "一加一？"
    assert first["reference"] == "2" and first["split"] == "train"
    assert second == dict(prompt="half?", reference="1/2", task_id="a", problem_id="p", split="test",
                          source="fixture", license="MIT", verifier="exact_rational_v1")
    manifest = json.loads((out / "manifest.json").read_bytes())
    assert json.loads(result.stdout) == manifest
    assert manifest["count"] == 2 and manifest["splits"] == {"test": 1, "train": 1}
    assert manifest["input_sha256"] == hashlib.sha256(raw).hexdigest()
    assert manifest["output_sha256"] == hashlib.sha256(tasks.read_bytes()).hexdigest()
    assert manifest["mapping"] == {"prompt": "question", "reference": "answer"}
    assert manifest["provenance"][1] == {"input_line": 3, "output_line": 2, "task_id": "a"}
    assert path.read_bytes() == raw


def test_array_and_fallback(tmp_path):
    path = tmp_path / "input.json"
    path.write_text('[\n  {"prompt":"a\\u2028b", "reference":0.1234567890123456},\n\n'
                    '  {"prompt":"next", "reference":"-2", "split":"train"}\n]', encoding="utf-8-sig")
    assert cli.main(_args(path, "--split", "validation")) == 0
    first, second = load_tasks(tmp_path / "new/tasks.jsonl")
    assert first["reference"] == "0.1234567890123456" and first["prompt"] == "a\u2028b"
    assert first["split"] == "validation" and second["split"] == "train"
    manifest = json.loads((tmp_path / "new/manifest.json").read_bytes())
    assert [row["input_line"] for row in manifest["provenance"]] == [2, 4]


def test_explicit_columns_resolve_ambiguity(tmp_path, capsys):
    path = tmp_path / "input.jsonl"
    path.write_text('{"prompt":"a","question":"b","q":"custom","result":0,"answer":2}')
    assert cli.main(_args(path)) != 0
    assert "ambiguous" in capsys.readouterr().err
    assert cli.main(_args(path, "--prompt-column", "q", "--answer-column", "result")) == 0
    task, = load_tasks(tmp_path / "new/tasks.jsonl")
    assert (task["prompt"], task["reference"]) == ("custom", "0")


@pytest.mark.parametrize("changes,field", [
    ({"reference": "1/0"}, "reference"), ({"reference": None}, "reference"),
    ({"reference": True}, "reference"), ({"prompt": "  "}, "prompt"),
    ({"prompt": "x" * 8193}, "prompt"), ({"task_id": 1}, "task_id"),
    ({"problem_id": ""}, "problem_id"), ({"split": None}, "split"),
    ({"split": "dev"}, "split"), ({"answer": "2"}, "ambiguous"),
    ({"task_id": "one"}, "duplicate task_id"),
    ({"split": "test", "prompt": "first"}, "prompt leakage"),
    ({"split": "validation", "problem_id": "same"}, "problem_id leakage"),
])
def test_bad_record_has_original_line_and_field(tmp_path, capsys, changes, field):
    path = tmp_path / "input.json"
    first = dict(task_id="one", problem_id="same", prompt="first", reference="1")
    second = {"prompt": "second", "reference": "2", **changes}
    raw = f"[\n{json.dumps(first)},\n\n{json.dumps(second)}\n]".encode()
    path.write_bytes(raw)
    assert cli.main(_args(path, "--json")) == 2
    error = json.loads(capsys.readouterr().err)["error"]
    assert "line 4" in error and field in error
    if "leakage" in field or "duplicate" in field:
        assert "first line 2" in error
    assert list(tmp_path.iterdir()) == [path] and path.read_bytes() == raw


@pytest.mark.parametrize("raw,expected", [
    (b'\n{"question":"q","answer":2,"answer":1}', "duplicate JSON field 'answer'"),
    (b'\n{"question":"q","answer":null}', "reference (answer)"),
    (b'\n{"question":"q"}', "missing answer"),
    (b'\n{', "line 2"), (b'\n\xff', "invalid UTF-8"), (b'', "Empty"),
])
def test_invalid_jsonl(tmp_path, capsys, raw, expected):
    path = tmp_path / "input.jsonl"
    path.write_bytes(raw)
    assert cli.main(_args(path)) == 2
    error = capsys.readouterr().err
    assert expected in error and (not raw or "line 2" in error)
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("flag", ["--license", "--source", "--verifier"])
def test_required_options_return_status(tmp_path, flag):
    path = tmp_path / "input.jsonl"
    path.write_text('{"question":"q","answer":2}')
    args = _args(path)
    i = args.index(flag)
    assert cli.main(args[:i] + args[i + 2:]) == 2
    args[i + 1] = " "
    assert cli.main(args) == 2
    assert list(tmp_path.iterdir()) == [path]


def test_existing_directory_is_untouched(tmp_path):
    path = tmp_path / "input.jsonl"
    path.write_text('{"question":"q","answer":1}')
    out = tmp_path / "new"
    out.mkdir()
    assert cli.main(_args(path)) == 2
    assert not list(out.iterdir())
    marker = out / "tasks.jsonl"
    marker.write_bytes(b"keep")
    assert cli.main(_args(path)) == 2
    assert marker.read_bytes() == b"keep"


def test_size_limits_and_cleanup(tmp_path, capsys, monkeypatch):
    path = tmp_path / "input.jsonl"
    with path.open("wb") as stream:
        stream.truncate(16 * 1024 * 1024 + 1)
    assert cli.main(_args(path)) == 2
    assert "16 MiB" in capsys.readouterr().err
    path.write_text('{"question":"q","answer":2}')
    monkeypatch.setattr(cli, "LIMIT", 128)
    assert cli.main(_args(path)) == 2
    assert "line 1: tasks.jsonl exceeds" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [path]


def test_loader_failure_does_not_publish(tmp_path, monkeypatch):
    def reject(path):
        assert path.is_file()
        raise ValueError("loader rejected dataset")

    path = tmp_path / "input.jsonl"
    path.write_text('{"question":"q","answer":1}')
    monkeypatch.setattr(cli, "load_tasks", reject)
    assert cli.main(_args(path)) == 2
    assert list(tmp_path.iterdir()) == [path]


def test_local_parquet(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path = tmp_path / "input.parquet"
    pq.write_table(pa.table({"question": ["one"], "answer": [1]}), path)
    assert cli.main(_args(path)) == 0
    assert load_tasks(tmp_path / "new/tasks.jsonl")[0]["reference"] == "1"


def test_local_hf_arrow_layout(tmp_path):
    pa = pytest.importorskip("pyarrow")
    root = tmp_path / "saved"
    folder = root / "test"
    folder.mkdir(parents=True)
    (root / "dataset_dict.json").write_text('{"splits":["test"]}')
    (folder / "state.json").write_text('{"_data_files":[{"filename":"data.arrow"}]}')
    table = pa.table({"prompt": ["half"], "reference": ["1/2"]})
    with (folder / "data.arrow").open("wb") as stream:
        with pa.ipc.new_stream(stream, table.schema) as writer:
            writer.write_table(table)
    assert cli.main(_args(root)) == 0
    assert load_tasks(tmp_path / "new/tasks.jsonl")[0]["split"] == "test"
    assert cli.main(_args(root, "--output", str(root / "new"))) == 2
    assert not (root / "new").exists()


def test_gsm_official_answer_and_plain_reference(tmp_path, capsys):
    path = tmp_path / "gsm.jsonl"
    rows = [
        {"question": "total?", "answer": "First <<2*3=6>>6.\nThen subtract.\r\n#### -1,234.50\n",
         "source": "fixture", "license": "MIT", "verifier": "gsm8k_numeric_v1"},
        {"question": "half?", "answer": "1/2", "source": "", "license": None, "verifier": " "},
    ]
    raw = "\n".join(map(json.dumps, rows)).encode()
    path.write_bytes(raw)
    assert cli.main(_args(path, "--json", verifier="gsm8k_numeric_v1")) == 0
    assert json.loads(capsys.readouterr().out)["verifier"] == "gsm8k_numeric_v1"
    tasks = load_tasks(tmp_path / "new/tasks.jsonl")
    assert [task["reference"] for task in tasks] == ["-1234.50", "1/2"]
    assert all((t["source"], t["license"], t["verifier"]) == ("fixture", "MIT", "gsm8k_numeric_v1")
               for t in tasks)
    assert path.read_bytes() == raw


def test_latex_custom_columns_without_scoring_package(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "math_verify", None)
    path = tmp_path / "latex.json"
    gold = r"\frac{\sqrt{2}}{2}"
    path.write_text(json.dumps([{"q": "sine?", "gold": gold, "answer": "ignore", "reference": "ignore"}]))
    assert cli.main(_args(path, "--prompt-column", "q", "--answer-column", "gold",
                          verifier="math_latex_v1")) == 0
    task, = load_tasks(tmp_path / "new/tasks.jsonl")
    assert task["reference"] == gold and task["verifier"] == "math_latex_v1"


@pytest.mark.parametrize("verifier,gold", [
    ("exact_rational_v1", "reasoning\n#### 42"),
    ("gsm8k_numeric_v1", "work: 42"),
    ("gsm8k_numeric_v1", r"\boxed{42}"),
    ("gsm8k_numeric_v1", "inline #### 42"),
    ("gsm8k_numeric_v1", "#### 42\n#### 43"),
    ("gsm8k_numeric_v1", "#### 42\nmore"),
    ("gsm8k_numeric_v1", "#### 1,23"),
    ("gsm8k_numeric_v1", "#### 1/0"),
    ("gsm8k_numeric_v1", "#### 2+2"),
    ("gsm8k_numeric_v1", "#### 123" + ",456" * 10),
    ("math_latex_v1", "work\n#### 42"),
    ("math_latex_v1", "x" * 201),
    ("math_latex_v1", "a\nb"),
])
def test_invalid_gold_is_never_inferred(tmp_path, capsys, verifier, gold):
    path = tmp_path / "input.jsonl"
    path.write_text('\n\n' + json.dumps({"question": "q", "gold": gold}))
    assert cli.main(_args(path, "--answer-column", "gold", verifier=verifier)) == 2
    assert "line 3: reference (gold)" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("field,value", [
    ("source", "elsewhere"), ("license", "Apache-2.0"), ("verifier", "gsm8k_numeric_v1"),
])
def test_metadata_conflict_preserves_original(tmp_path, capsys, field, value):
    path = tmp_path / "input.json"
    row = {"prompt": "q", "reference": "2", field: value}
    raw = ('[\n{"prompt":"first","reference":"1"},\n' + json.dumps(row) + ']').encode()
    path.write_bytes(raw)
    assert cli.main(_args(path, "--json")) == 2
    error = json.loads(capsys.readouterr().err)["error"]
    assert f"line 3: {field} conflicts with --{field}" in error
    assert list(tmp_path.iterdir()) == [path] and path.read_bytes() == raw
