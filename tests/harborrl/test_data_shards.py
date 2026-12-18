"""CPU contracts for local text indexes, verified reads and resumable sampling."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from harborrl.data import cli
from harborrl.data.shards import MAX_ROW_BYTES, ShardReader, index_dataset
from harborrl.math.data import load_tasks

ORIGIN = dict(source="example", license="MIT")


def _cli(*args):
    return subprocess.run([sys.executable, "-B", "-m", "harborrl.cli", "data", *map(str, args)],
                          check=True, capture_output=True)


def _index(tmp_path, count=5, **options):
    path = tmp_path / "rows.jsonl"
    with path.open("w", encoding="utf-8") as stream:
        for i in range(count):
            print(json.dumps({"id": i, "text": f"row {i}"}), file=stream)
    root = tmp_path / "index"
    return root, index_dataset(path, root, **ORIGIN, **options)


def test_cli_csv_resume_and_existing_import(tmp_path):
    path = tmp_path / "data.csv"
    path.write_bytes(b'key,q,a,part\r\nb,"two, plus\none?",3,train\r\na,half?,1/2,test\r\n')
    root = tmp_path / "index"
    info = json.loads(_cli("index", path, "--output", root, "--id-column", "key", "--input-column", "q",
                           "--target-column", "a", "--split-column", "part", "--source", "example",
                           "--license", "MIT", "--shard-rows", 1, "--json").stdout)
    assert info == json.loads((root / "manifest.json").read_bytes())
    assert info["shard_count"] == info["count"] == 2
    first = json.loads(_cli("sample", root, "--limit", 1, "--json").stdout)
    assert first["summary"] == info and not first["done"]
    assert first["samples"] == [dict(sample_id="b", input="two, plus\none?", target="3", split="train", **ORIGIN)]
    second = _cli("sample", root, "--cursor", first["cursor"], "--for-import")
    assert second.stderr.strip().decode() == f"Cursor: {info['dataset_digest']}:2"
    fragment = tmp_path / "fragment.jsonl"
    fragment.write_bytes(second.stdout)
    tasks = tmp_path / "tasks"
    assert cli.main(["import", str(fragment), "--output", str(tasks), "--source", "example",
                     "--license", "MIT", "--verifier", "exact_rational_v1"]) == 0
    task, = load_tasks(tasks / "tasks.jsonl")
    assert (task["task_id"], task["prompt"], task["reference"], task["split"]) == ("a", "half?", "1/2", "test")


@pytest.mark.parametrize("count", [1, 2, 3, 4, 5])
def test_all_cursor_boundaries(tmp_path, count):
    root, info = _index(tmp_path, count, shard_rows=2)
    reader = ShardReader(root)
    assert info == reader.summary and info["shard_count"] == (count + 1) // 2
    assert reader.digest == hashlib.sha256(b"".join(p.read_bytes() for p in sorted(root.glob("*.jsonl")))).hexdigest()
    for offset in range(count + 1):
        assert reader.done == (offset == count)
        assert reader.cursor == f"{reader.digest}:{offset}"
        resumed = ShardReader(root, cursor=reader.cursor)
        assert [row["sample_id"] for row in resumed] == list(map(str, range(offset, count)))
        if not reader.done:
            assert next(reader)["input"] == f"row {offset}"
    assert list(reader) == []


def test_identity_ignores_format_mapping_location_and_shard_layout(tmp_path):
    jsonl = tmp_path / "one.jsonl"
    jsonl.write_text('{"question":"x, y", "answer":3, "split":"train", "extra":0}\n'
                     '{"question":"α\\nβ\\u2028", "answer":null}', encoding="utf-8-sig")
    csv = tmp_path / "two.data"
    csv.write_bytes('q,a,s\n"x, y",3,train\n"α\nβ\u2028",,\n'.encode())
    left, right = tmp_path / "first", tmp_path / "second"
    index_dataset(jsonl, left, **ORIGIN)
    index_dataset(csv, right, **ORIGIN, file_format="csv", input_column="q", target_column="a",
                  split_column="s", shard_rows=1)
    a, b = ShardReader(left), ShardReader(right)
    assert a.digest == b.digest and a.summary["shard_count"] != b.summary["shard_count"]
    assert str(tmp_path) not in str(a.summary)
    first = next(a)
    assert first == next(b) and len(first["sample_id"]) == 64
    resumed = ShardReader(right, cursor=a.cursor)
    assert list(a) == list(resumed)
    last = next(b)
    assert last["input"] == "α\nβ\u2028" and "target" not in last and "split" not in last
    assert first["sample_id"] != last["sample_id"]


def test_byte_boundaries_and_direct_resume_verify_whole_target(tmp_path):
    root, info = _index(tmp_path, count=6, shard_bytes=180)
    parts = sorted(root.glob("*.jsonl"))
    assert len(parts) == info["shard_count"] == 3
    assert all(p.stat().st_size <= 180 for p in parts)
    parts[0].unlink()
    reader = ShardReader(root, cursor=info["dataset_digest"] + ":3")
    assert next(reader)["sample_id"] == "3"
    before = reader.cursor
    raw = parts[-1].read_bytes()
    parts[-1].write_bytes(raw.replace(b"row 5", b"bad 5"))
    with pytest.raises(ValueError, match=parts[-1].name):
        next(reader)  # The first row in this shard is intact, but its last row is damaged.
    assert reader.cursor == before
    with pytest.raises(FileNotFoundError, match=parts[0].name):
        next(ShardReader(root))
    with pytest.raises(ValueError, match=parts[-1].name):
        next(ShardReader(root, cursor=before))


def test_invalid_cursor_and_zero_sample(tmp_path, capsys):
    root, info = _index(tmp_path, count=1)
    identity = info["dataset_digest"]
    other = tmp_path / "other"
    index_dataset(tmp_path / "rows.jsonl", other, source="different", license="MIT")
    with pytest.raises(ValueError, match="different dataset"):
        ShardReader(other, cursor=ShardReader(root).cursor)
    for invalid in ("", 1, f"{identity}:2", f"{identity}:-1", f"{identity}:01", f"{identity}:1.5"):
        with pytest.raises(ValueError, match="[Cc]ursor"):
            ShardReader(root, cursor=invalid)
    assert cli.main(["sample", str(root), "--limit", "0", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["samples"] == [] and result["cursor"] == f"{identity}:0"
    for bad in (["--limit", "-1"], ["--limit", "101"], ["--for-import"]):
        assert cli.main(["sample", str(root), "--json", *bad]) == 2
        captured = capsys.readouterr()
        assert not captured.out and json.loads(captured.err)["error"]


@pytest.mark.parametrize("suffix,raw,reason", [
    ("jsonl", b"", "Empty"), ("csv", b"id,input\n", "Empty"),
    ("jsonl", b"\n", "line 1"), ("jsonl", b"[]", "object"), ("jsonl", b"{", "line 1"),
    ("jsonl", b'{"input":"\\ud800"}', "UTF-8"), ("jsonl", b"\xff", "line 1"),
    ("jsonl", b'{"input":"  "}', "nonempty"), ("jsonl", b'{"input":"a","id":""}', "nonempty"),
    ("jsonl", b'{"input":"a","input":"b"}', "duplicate"),
    ("jsonl", b'{"input":"a","x":{"n":1,"n":2}}', "duplicate"),
    ("jsonl", b'{"input":"a","target":false}', "target"),
    ("jsonl", b'{"input":"a","target":NaN}', "number"),
    ("jsonl", b'{"input":"a","x":1e400}', "number"),
    ("jsonl", b'{"input":"a","x":[-Infinity]}', "number"),
    ("jsonl", b'{"input":"a","text":"b"}', "ambiguous"),
    ("jsonl", b'{"input":"a","source":"different"}', "conflicts"),
    ("jsonl", b'{"input":"a","license":"other"}', "conflicts"),
    ("jsonl", b'{"input":"a","split":"dev"}', "split"),
    ("csv", b"input,input\na,b", "duplicate"), ("csv", b"input,id\na,b,c", "columns"),
    ("csv", b'input\n"a\nb', "line 2"), ("csv", b"input,id\na", "columns"),
    ("csv", b"input,id\na,2\nb,3\nc,2", "line 4: duplicate sample_id .*first line 2"),
    ("jsonl", b'{"text":"a"}\n{"text":"b"}\n{"text":"a"}', "line 3: duplicate sample_id"),
])
def test_invalid_source_never_published(tmp_path, suffix, raw, reason):
    path = tmp_path / f"rows.{suffix}"
    path.write_bytes(raw)
    with pytest.raises(ValueError, match=reason):
        index_dataset(path, tmp_path / "index", **ORIGIN, shard_rows=1)
    assert list(tmp_path.iterdir()) == [path] and path.read_bytes() == raw


def test_index_is_independent_of_math_import_budget(tmp_path, monkeypatch, capsys):
    assert cli.LIMIT == 16 * 1024 * 1024
    path = tmp_path / "questions.jsonl"
    path.write_bytes(b'{"question":"sum?","answer":3}')
    with pytest.raises(ValueError, match="16 MiB"):
        cli._read(path, remaining=path.stat().st_size - 1)
    monkeypatch.setattr(cli, "LIMIT", 128)
    assert cli.main(["import", str(path), "--output", str(tmp_path / "math"), "--source", "example",
                     "--license", "MIT", "--verifier", "exact_rational_v1"]) == 2
    assert "tasks.jsonl exceeds the 16 MiB limit" in capsys.readouterr().err
    assert not (tmp_path / "math").exists()
    assert index_dataset(path, tmp_path / "index", **ORIGIN)["count"] == 1


def test_strict_limits_and_mapping(tmp_path):
    path = tmp_path / "rows.csv"
    path.write_bytes(b'input,id\n"one\ntwo\nthree\nfour",k')
    for options, reason in [
        ({"max_row_bytes": 16}, "line 2: record exceeds"), ({"max_row_bytes": 48}, "encoded sample"),
        ({"shard_bytes": 32}, "shard byte"), ({"shard_rows": True}, "shard_rows"),
        ({"shard_rows": 0}, "shard_rows"), ({"shard_bytes": 2**32}, "shard_bytes"),
        ({"max_row_bytes": MAX_ROW_BYTES + 1}, "max_row_bytes"),
        ({"input_column": "id"}, "distinct"), ({"target_column": "bad"}, "missing"),
    ]:
        with pytest.raises(ValueError, match=reason):
            index_dataset(path, tmp_path / "index", **ORIGIN, **options)
    assert list(tmp_path.iterdir()) == [path]


def test_failed_manifest_write_and_existing_destination(tmp_path, monkeypatch):
    path = tmp_path / "rows.jsonl"
    path.write_bytes(b'{"input":"question"}')
    root = tmp_path / "index"

    def fail_write(self, data):
        assert self.name == "manifest.json" and not root.exists()
        assert list(self.parent.glob("*.jsonl"))
        raise OSError("write failed")

    with monkeypatch.context() as context:
        context.setattr(Path, "write_bytes", fail_write)
        with pytest.raises(OSError, match="write failed"):
            index_dataset(path, root, **ORIGIN)
    assert list(tmp_path.iterdir()) == [path]
    root.mkdir()
    marker = root / "manifest.json"
    marker.write_bytes(b"keep")
    with pytest.raises(ValueError, match="new directory"):
        index_dataset(path, root, **ORIGIN)
    assert marker.read_bytes() == b"keep"


@pytest.mark.parametrize("filename", ["manifest.json", "shards.idx"])
def test_reject_corrupt_metadata(tmp_path, filename):
    root, _ = _index(tmp_path)
    path = root / filename
    if filename == "manifest.json":
        info = json.loads(path.read_bytes())
        info["path"] = "../unrelated"
        path.write_text(json.dumps(info))
    else:
        path.write_bytes(bytes(path.stat().st_size))
    with pytest.raises(ValueError, match="manifest|shards.idx"):
        ShardReader(root)


def test_traversal_paths(tmp_path):
    root, _ = _index(tmp_path)
    with pytest.raises(ValueError, match="traversal"):
        ShardReader(root / ".." / root.name)
    with pytest.raises(ValueError, match="traversal"):
        index_dataset(tmp_path / "rows.jsonl", root / ".." / "new", **ORIGIN)


def test_symlinked_inputs_outputs_and_parts(tmp_path):
    root, _ = _index(tmp_path)
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(root, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Directory symlinks unavailable: {exc}")
    with pytest.raises(ValueError, match="Symlinks"):
        ShardReader(alias)
    with pytest.raises(ValueError, match="Symlinks"):
        index_dataset(tmp_path / "rows.jsonl", alias / "new", **ORIGIN)
    part = next(root.glob("*.jsonl"))
    original = part.rename(tmp_path / "original")
    part.symlink_to(original)
    with pytest.raises(ValueError, match="Symlinks"):
        index_dataset(part, tmp_path / "new", **ORIGIN)
    with pytest.raises(ValueError, match="Symlinks"):
        next(ShardReader(root))


def test_bounded_python_memory_in_fresh_process(tmp_path):
    # Keep each file under 2 MB. Holding all IDs or rows in Python would exceed the budget.
    source = tmp_path / "rows.csv"
    with source.open("w", encoding="utf-8") as stream:
        print("id,text", file=stream)
        for i in range(4096):
            print(f"{i:0180d}," + "x" * 128, file=stream)
    script = """
import sys, tracemalloc
from harborrl.data.shards import ShardReader, index_dataset
tracemalloc.start()
index_dataset(sys.argv[1], sys.argv[2], source='example', license='MIT', shard_rows=32)
assert sum(1 for _ in ShardReader(sys.argv[2])) == 4096
print(tracemalloc.get_traced_memory()[1])
"""
    result = subprocess.run([sys.executable, "-B", "-c", script, str(source), str(tmp_path / "index")],
                            check=True, capture_output=True)
    assert int(result.stdout) < 900_000
