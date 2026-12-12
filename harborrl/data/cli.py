"""Import local math problems into a new, split-locked task directory."""

import argparse
import hashlib
import io
import json
import re
import sys
import tempfile
from collections import Counter
from decimal import Decimal
from pathlib import Path

from harborrl.math.data import GSM_NUMBER, LATEX_REFERENCE, NUMBER, VERIFIERS, load_tasks
from harborrl.trajectories.native import digest, encode

LIMIT = 16 * 1024 * 1024
SPLITS = ("train", "validation", "test")
_LINE_ESCAPES = str.maketrans({"\x85": r"\u0085", "\u2028": r"\u2028", "\u2029": r"\u2029"})


def _read(path, remaining=LIMIT):
    if not path.is_file():
        raise ValueError(f"Expected a local file: {path}")
    with path.open("rb") as stream:
        data = stream.read(remaining + 1)
    if len(data) > remaining:
        raise ValueError(f"Input exceeds the 16 MiB limit: {path.name}")
    return data


def _unique(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate JSON field {name!r}")
        result[name] = value
    return result


def _invalid_number(value):
    raise ValueError(f"invalid JSON number {value}")


_DECODER = json.JSONDecoder(
    object_pairs_hook=_unique, parse_float=Decimal, parse_constant=_invalid_number
)


def _json_rows(raw, array):
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        line = raw.count(b"\n", 0, exc.start) + 1
        raise ValueError(f"line {line}: invalid UTF-8") from exc
    if not array:
        for line, record in enumerate(io.StringIO(text, newline=None), 1):
            if not record.strip(" \t\r\n"):
                continue
            try:
                yield line, _DECODER.decode(record)
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"line {line}: {exc}") from exc
        return

    # Decode individual elements so pretty-printed arrays retain physical line numbers.
    space = re.compile(r"[ \t\r\n]*")
    pos = space.match(text).end()
    if not text.startswith("[", pos):
        raise ValueError("Expected a JSON array")
    pos = space.match(text, pos + 1).end()
    line, previous = 1, 0
    while not text.startswith("]", pos):
        line += text.count("\n", previous, pos)
        previous = pos
        try:
            row, pos = _DECODER.raw_decode(text, pos)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {exc.lineno}: {exc.msg}") from exc
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"line {line}: {exc}") from exc
        yield line, row
        pos = space.match(text, pos).end()
        if text.startswith("]", pos):
            break
        if not text.startswith(",", pos):
            raise json.JSONDecodeError("expected ',' or ']'", text, pos)
        pos = space.match(text, pos + 1).end()
        if text.startswith("]", pos):
            raise json.JSONDecodeError("trailing comma", text, pos)
    pos = space.match(text, pos + 1).end()
    if pos != len(text):
        raise json.JSONDecodeError("trailing data after JSON array", text, pos)


def _arrow_rows(raw, parquet=False):
    try:
        import pyarrow as pa
        if parquet:
            import pyarrow.parquet as pq
    except ImportError as exc:
        raise ValueError("Local Parquet and saved HF datasets require pyarrow") from exc
    source = pa.BufferReader(raw)
    batches = pq.ParquetFile(source).iter_batches(batch_size=512) if parquet else pa.ipc.open_stream(source)
    for batch in batches:
        if len(set(batch.schema.names)) != batch.num_columns:
            raise ValueError("Duplicate Arrow column names")
        yield from batch.to_pylist()


def _hf_rows(root, info):
    """Read save_to_disk Arrow streams directly, without loading Hub code or caches."""
    files = {}
    remaining = LIMIT

    def read(path):
        nonlocal remaining
        if not path.resolve().is_relative_to(root) or path.is_symlink():
            raise ValueError("Expected a local HF dataset file within the input directory")
        data = _read(path, remaining)
        remaining -= len(data)
        files[path.relative_to(root).as_posix()] = hashlib.sha256(data).hexdigest()
        return data

    index = root / "dataset_dict.json"
    splits = [None]
    if index.exists():
        splits = _DECODER.decode(read(index).decode())["splits"]
        if not isinstance(splits, list) or any(s not in SPLITS for s in splits):
            raise ValueError(f"Invalid HF split list, expected names from {SPLITS}")
    line = 0
    for split in splits:
        folder = root / split if split else root
        state = _DECODER.decode(read(folder / "state.json").decode())
        if not isinstance(state, dict) or not isinstance(state.get("_data_files"), list):
            raise ValueError("Invalid HF state.json: expected _data_files list")
        locked = split if split is not None else state.get("_split")
        if locked is not None and locked not in SPLITS:
            raise ValueError(f"Invalid HF split {locked!r}")
        for shard in state["_data_files"]:
            name = shard["filename"]
            if not isinstance(name, str) or not re.fullmatch(r"[\w.-]+\.arrow", name):
                raise ValueError("Invalid local HF Arrow filename")
            for row in _arrow_rows(read(folder / name)):
                line += 1
                if locked is not None:
                    if row.setdefault("split", locked) != locked:
                        raise ValueError(f"line {line}: split conflicts with HF split {locked}")
                yield line, row
    info.update(input_files=files, input_sha256=digest(files))


def _rows(path, info):
    if path.is_dir():
        info["input_format"] = "hf_save_to_disk"
        yield from _hf_rows(path.resolve(), info)
        return
    raw = _read(path)
    info["input_sha256"] = hashlib.sha256(raw).hexdigest()
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        info["input_format"] = "parquet"
        yield from enumerate(_arrow_rows(raw, parquet=True), 1)
    else:
        array = suffix == ".json" or (
            suffix != ".jsonl" and raw.removeprefix(b"\xef\xbb\xbf").lstrip().startswith(b"[")
        )
        info["input_format"] = "json" if array else "jsonl"
        yield from _json_rows(raw, array)


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{field} is not valid UTF-8 text") from exc
    return value


def _column(row, explicit, aliases, flag):
    if explicit is not None:
        return explicit
    matches = [name for name in aliases if name in row]
    if len(matches) != 1:
        reason = "ambiguous" if matches else "missing"
        raise ValueError(f"{reason} {'/'.join(aliases)} column, specify {flag}")
    return matches[0]


def _reference(value, column, verifier):
    field = f"reference ({column})"
    if type(value) in (int, float, Decimal):
        value = str(value)
    value = _text(value, field)
    if verifier == "math_latex_v1":
        if not LATEX_REFERENCE.fullmatch(value) or value.splitlines() != [value] or "####" in value:
            raise ValueError(f"{field} must be a single-line LaTeX answer (1-200 characters, no ####)")
        return value
    if verifier == "gsm8k_numeric_v1" and "####" in value:
        # Gold must be unambiguous. The response scorer also searches prose and boxed answers.
        final = value.rstrip(" \t\r\n").rsplit("\n", 1)[-1]
        match = re.fullmatch(rf"[ \t]*####[ \t]*({GSM_NUMBER})", final)
        if value.count("####") != 1 or not match:
            raise ValueError(f"{field} requires exactly one final '#### NUMBER' line")
        value = match[1].replace(",", "")
    if not re.fullmatch(NUMBER, value):
        raise ValueError(f"{field} must be a bounded exact rational")
    return value


def _task(row, args, mapping):
    if not isinstance(row, dict):
        raise ValueError("expected an object")
    for field in ("source", "license", "verifier"):
        value = row.get(field)
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        if value != getattr(args, field):
            raise ValueError(f"{field} conflicts with --{field}")
    question = _column(row, args.prompt_column, ("question", "prompt"), "--prompt-column")
    answer = _column(row, args.answer_column, ("answer", "reference"), "--answer-column")
    if question == answer:
        raise ValueError("prompt and answer columns must be distinct")
    for key, name in (("prompt", question), ("reference", answer)):
        if mapping.setdefault(key, name) != name:
            raise ValueError(f"inconsistent {key} column, expected {mapping[key]!r}")
    prompt = _text(row.get(question), f"prompt ({question})")
    if len(prompt) > 8192:
        raise ValueError(f"prompt ({question}) exceeds 8192 characters")
    reference = _reference(row.get(answer), answer, args.verifier)
    split = _text(row.get("split", args.split), "split")
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    problem_id = _text(row["problem_id"], "problem_id") if "problem_id" in row else digest(prompt)
    task_id = (_text(row["task_id"], "task_id") if "task_id" in row
               else digest([args.source, problem_id, prompt, reference]))
    return dict(task_id=task_id, problem_id=problem_id, prompt=prompt, reference=reference,
                split=split, source=args.source, license=args.license, verifier=args.verifier)


def _write_tasks(args, path, info):
    mapping, origins = {}, []
    seen = {"prompt": {}, "problem_id": {}}
    task_lines = {}
    counts = Counter()
    checksum = hashlib.sha256()
    with path.open("xb") as stream:
        for line, row in _rows(args.input, info):
            try:
                task = _task(row, args, mapping)
            except ValueError as exc:
                raise ValueError(f"line {line}: {exc}") from exc
            split = task["split"]
            for field, table in seen.items():
                first, prior = table.setdefault(task[field], (line, split))
                if prior != split:
                    raise ValueError(f"line {line}: {field} leakage across splits (first line {first})")
            task_id = task["task_id"]
            if task_id in task_lines:
                raise ValueError(f"line {line}: duplicate task_id (first line {task_lines[task_id]})")
            task_lines[task_id] = line
            # Escape Unicode line separators too, since load_tasks uses str.splitlines().
            data = encode(task).decode().translate(_LINE_ESCAPES).encode() + b"\n"
            if stream.tell() + len(data) > LIMIT:
                raise ValueError(f"line {line}: tasks.jsonl exceeds the 16 MiB limit")
            stream.write(data)
            checksum.update(data)
            counts[split] += 1
            origins.append({"input_line": line, "output_line": len(origins) + 1,
                            "task_id": task["task_id"]})
    load_tasks(path)
    info.update(mapping=mapping, count=len(origins), splits=dict(counts),
                output_sha256=checksum.hexdigest(), provenance=origins)


def _import(args):
    for name in ("source", "license", "prompt_column", "answer_column"):
        value = getattr(args, name)
        if value is not None:
            _text(value, "--" + name.replace("_", "-"))
    output = args.output
    if output.exists() or output.is_symlink():
        raise ValueError(f"Output must be a new directory: {output}")
    if output.resolve().is_relative_to(args.input.resolve()):
        raise ValueError("Output must be outside the input dataset")
    info = dict(schema_version="math-task-import-v1", source=args.source, license=args.license,
                verifier=args.verifier, default_split=args.split, output_file="tasks.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".import-") as staging:
        prepared = Path(staging) / "dataset"
        prepared.mkdir()
        _write_tasks(args, prepared / "tasks.jsonl", info)
        (prepared / "manifest.json").write_bytes(encode(info) + b"\n")
        if output.exists() or output.is_symlink():
            raise ValueError(f"Output must be a new directory: {output}")
        prepared.rename(output)
    return info


def main(argv=None):
    parser = argparse.ArgumentParser(prog="harborrl data", description=__doc__)
    command = parser.add_subparsers(required=True).add_parser("import", allow_abbrev=False)
    command.add_argument("input", type=Path, metavar="INPUT", help="JSONL, JSON array, Parquet or saved HF directory")
    command.add_argument("--output", type=Path, required=True, metavar="NEW_DIR")
    command.add_argument("--source", required=True)
    command.add_argument("--license", required=True)
    command.add_argument(
        "--verifier", required=True, choices=sorted(VERIFIERS),
        help="Only gsm8k_numeric_v1 extracts a final #### number. "
             "math_latex_v1 checks single-line references on import. Scoring requires math_verify.",
    )
    command.add_argument("--prompt-column", help="default: infer question or prompt")
    command.add_argument("--answer-column", help="default: infer answer or reference")
    command.add_argument("--split", choices=SPLITS, default="train", help="fallback for rows without split")
    command.add_argument("--json", action="store_true")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return exc.code
    try:
        info = _import(args)
    except (ValueError, TypeError, KeyError, OSError, ArithmeticError, RecursionError) as exc:
        message = f"{args.input}: {exc}"
        print(json.dumps({"error": message}) if args.json else message, file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(info, sort_keys=True))
    else:
        print(f"Imported {info['count']} tasks into {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
