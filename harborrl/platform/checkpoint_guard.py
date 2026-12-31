"""Supervise retention because pinned Slime silently ignores unknown CLI flags."""
import argparse
from functools import lru_cache, partial
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import zipfile


_TRACKER = 'latest_checkpointed_iteration.txt'
_BOUND_SCHEMA = 'harborrl-bound-checkpoint-v1'
_REQUIRED = {'.metadata', 'common.pt', 'metadata.json'}
_INVALID = (OSError, ValueError, KeyError, TypeError, IndexError, RecursionError, zipfile.BadZipFile)
_NO_PROOF = ('missing trusted writer commit. Run python -m harborrl.platform.checkpoint_guard '
             'commit --checkpoint-root ROOT --manifest WRITER_JSON with the original writer records '
             'or save a new checkpoint with commit_checkpoint()')


def _lstat(path):
    info = path.lstat()
    if (stat.S_ISLNK(info.st_mode)
            or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError(f'unsafe checkpoint link: {path}')
    return info


def _safe_path(path):
    path = Path(path).absolute()
    for part in (*reversed(path.parents), path):
        try:
            _lstat(part)
        except FileNotFoundError:
            break
    return path.resolve()


def _files(path):
    for child in path.iterdir():
        mode = _lstat(child).st_mode
        if stat.S_ISDIR(mode):
            yield from _files(child)
        elif stat.S_ISREG(mode):
            yield child
        else:
            raise ValueError(f'unsafe checkpoint file: {child}')


def _object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('duplicate JSON key')
    return result


def _json(data):
    value = json.loads(data, object_pairs_hook=_object)
    if not isinstance(value, dict):
        raise ValueError('expected a JSON object')
    return value


def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _proof_paths(path):
    store = _safe_path(path.parent / '.harborrl-commits')
    return _safe_path(store / f'{path.name}.json'), _safe_path(store / f'{path.name}.commit')


def _bound(manifest):
    # A damaged bound record must never fall back to ordinary resume or pruning.
    return 'binding' in manifest or manifest.get('schema_version') == _BOUND_SCHEMA


def _validate_manifest(manifest, step):
    if (type(manifest.get('step')) is not int or manifest['step'] < 0 or manifest['step'] != step
            or not isinstance(manifest.get('files'), dict) or not manifest['files'].keys() > _REQUIRED):
        raise ValueError('expected matching step, checkpoint metadata and an explicit shard set')
    for name, entry in manifest['files'].items():
        if not isinstance(name, str) or (name not in _REQUIRED and not re.fullmatch(r'[A-Za-z0-9_.-]+\.distcp', name)):
            raise ValueError(f'unsafe checkpoint shard name: {name!r}')
        if (not isinstance(entry, dict) or type(entry.get('bytes')) is not int or entry['bytes'] <= 0
                or not isinstance(entry.get('sha256'), str) or not re.fullmatch('[0-9a-f]{64}', entry['sha256'])):
            raise ValueError(f'invalid expected size or SHA-256 for {name}')
    return manifest['files']


def _committed_manifest(path, step, *, allow_legacy=False):
    manifest, marker = _proof_paths(path)
    if not marker.is_file():
        if allow_legacy and not manifest.exists():
            return None
        raise ValueError(_NO_PROOF)
    if not manifest.is_file():
        raise ValueError('missing committed checkpoint manifest')
    data = manifest.read_bytes()
    if marker.read_bytes() != hashlib.sha256(data).hexdigest().encode('ascii'):
        raise ValueError('checkpoint manifest does not match the commit marker')
    record = _json(data)
    _validate_manifest(record, step)
    return record


def _expected(path, step, *, allow_legacy=False):
    record = _committed_manifest(path, step, allow_legacy=allow_legacy)
    if record is None:
        return None
    if _bound(record):
        raise ValueError('bound checkpoint requires restore_checkpoint() with dataset, bundle and backend commit')
    return record['files']


def _check_files(path, expected):
    files = list(_files(_safe_path(path)))
    names = {file.relative_to(path).as_posix() for file in files}
    shards = {name for name in names if name.lower().endswith('.distcp')}
    if not _REQUIRED <= names or not shards:
        raise ValueError('missing checkpoint metadata or shards')
    if expected is not None:
        wanted = expected.keys() - _REQUIRED
        if shards != wanted:
            raise ValueError(f'checkpoint shard mismatch: missing={sorted(wanted - shards)}, '
                             f'unexpected={sorted(shards - wanted)}')
        for name, entry in expected.items():
            file = path / name
            if file.stat().st_size != entry['bytes']:
                raise ValueError(f'checkpoint size mismatch: {name}')
            if _sha256(file) != entry['sha256']:
                raise ValueError(f'checkpoint SHA-256 mismatch: {name}')
    if _json((path / 'metadata.json').read_bytes()).get('sharded_backend') != 'torch_dist':
        raise ValueError('expected the torch_dist checkpoint backend')
    for name in shards:
        with zipfile.ZipFile(path / name) as archive:
            if not archive.infolist():
                raise ValueError('empty checkpoint archive')
    return sum(file.stat().st_size for file in files)


def _publish(path, data):
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def commit_checkpoint(root, step, *, expected_files, dataset=None, cursor=None, bundle=None, backend_commit=None):
    """Publish a completed save from a trusted writer, before advancing its tracker.

    Supply the writer's full name -> {bytes, sha256} map for all planned distcp
    files, .metadata, common.pt and metadata.json after all ranks have finished.
    Never derive this set from a directory listing. Only the writer should have
    write access to .harborrl-commits. Its digest detects damage, not forgery.

    To bind consumption, supply the indexed dataset directory, ShardReader.cursor,
    the acknowledged bundle directory and a trusted checkpoint_binding.BackendCommit.
    Binding streams the entire dataset to verify the digest. Bound checkpoints
    require restore_checkpoint() and block automatic retention.
    """
    manifest = {'step': step, 'files': expected_files}
    expected = _validate_manifest(manifest, step)
    root = _safe_path(root)
    path = _published(root, step).get(step)
    if path is None:
        raise ValueError(f'missing checkpoint iteration {step}')
    target, marker = _proof_paths(path)
    if marker.exists():
        raise ValueError(f'checkpoint already committed: {path.name}')
    _check_files(path, expected)
    if any(value is not None for value in (dataset, cursor, bundle, backend_commit)):
        from harborrl.platform.checkpoint_binding import verify_binding

        if any(entry.keys() != {'bytes', 'sha256'} for entry in expected.values()):
            raise ValueError('bound checkpoints accept only bytes and sha256 for each file')
        manifest['schema_version'] = _BOUND_SCHEMA
        manifest['binding'], _ = verify_binding(step, dataset=dataset, cursor=cursor, bundle=bundle,
                                                backend_commit=backend_commit)
    data = json.dumps(manifest, sort_keys=True).encode('utf-8')
    if target.exists():
        # A save interrupted before the marker may only retry the same binding.
        pending = target.read_bytes()
        if pending != data and (_bound(manifest) or _bound(_json(pending))):
            raise ValueError('conflicting pending checkpoint binding')
    target.parent.mkdir(exist_ok=True)
    _publish(target, data)
    _publish(marker, hashlib.sha256(data).hexdigest().encode('ascii'))
    return marker


def restore_checkpoint(root, *, dataset, bundle, backend_commit):
    """Verify the tracked bound checkpoint and return its path, step and positioned reader.

    Supply the current dataset and bundle directories and independent backend
    confirmation. This does not publish receipts, load weights or execute tools.
    """
    from harborrl.platform.checkpoint_binding import verify_binding

    try:
        root = _safe_path(root)
        step = _latest(root)
        path = _published(root, step).get(step)
        if path is None:
            raise ValueError(f'missing tracked checkpoint {step}')
        manifest = _committed_manifest(path, step)
        binding = manifest.get('binding')
        if manifest.get('schema_version') != _BOUND_SCHEMA or not isinstance(binding, dict):
            raise ValueError('missing or unsupported checkpoint binding')
        _check_files(path, manifest['files'])
        verified, reader = verify_binding(step, dataset=dataset, cursor=binding.get('cursor'), bundle=bundle,
                                          backend_commit=backend_commit)
        if binding != verified:
            raise ValueError('checkpoint binding conflicts with delivery, dataset or backend commit')
        if _committed_manifest(path, step) != manifest or _latest(root) != step:
            raise ValueError('checkpoint commit or tracker changed during verification')
    except _INVALID as error:
        raise ValueError(f'cannot restore bound checkpoint: {error}') from error
    return {'step': step, 'path': path, 'reader': reader}


def _check_hf(template, step):
    hf = _safe_path(template.format(rollout_id=step))
    files = set(_files(hf))
    index = hf / 'model.safetensors.index.json'
    if index not in files:
        raise ValueError('missing HF index')
    weights = _json(index.read_bytes())['weight_map']
    if not isinstance(weights, dict) or not weights:
        raise ValueError('empty HF weight map')
    for name in set(weights.values()):
        if (not isinstance(name, str) or '\\' in name or ':' in name
                or any(part in ('', '.', '..') for part in name.split('/')) or hf / name not in files):
            raise ValueError('unsafe or missing HF shard path')
        shard = hf / name
        with shard.open('rb') as stream:
            size = int.from_bytes(stream.read(8), 'little')
            if not 0 < size < 100_000_000:
                raise ValueError('invalid safetensors header')
            header = _json(stream.read(size))
        end = max(v['data_offsets'][1] for k, v in header.items() if k != '__metadata__')
        if type(end) is not int or end < 0 or shard.stat().st_size != 8 + size + end:
            raise ValueError('incomplete HF shard')
    return hf


def _latest(root):
    tracker = root / _TRACKER
    if not stat.S_ISREG(_lstat(tracker).st_mode):
        raise ValueError('invalid checkpoint tracker')
    value = tracker.read_text().strip()
    if not re.fullmatch('[0-9]+', value):
        raise ValueError('invalid checkpoint iteration')
    return int(value)


def _published(root, latest):
    paths = {}
    for path in root.iterdir():
        if re.fullmatch(r'iter_[0-9]+', path.name):
            step = int(path.name[5:])
            if step <= latest:
                if step in paths:
                    raise ValueError(f'ambiguous checkpoint iteration {step}')
                paths[step] = path
    return paths


def _inspect(path, step, hf_template=None, *, allow_legacy=False):
    try:
        expected = _expected(path, step, allow_legacy=allow_legacy)
        hf = _check_hf(hf_template, step) if hf_template else None
        size = _check_files(path, expected)
    except _INVALID as error:
        raise ValueError(f'{path.name}: {error}') from error
    return {'step': step, 'path': path, 'hf': hf, 'bytes': size, 'verified': expected is not None}


def complete_checkpoints(root, hf_template=None):
    """Discover unbound checkpoints. Legacy records cannot authorize resume or pruning."""
    try:
        root = _safe_path(root)
        paths = _published(root, _latest(root))
    except _INVALID:
        return []
    complete = []
    for step, path in sorted(paths.items()):
        try:
            complete.append(_inspect(path, step, hf_template, allow_legacy=True))
        except _INVALID:
            continue
    return complete


def _blocked(journal, reason):
    logging.getLogger(__name__).warning('Checkpoint retention blocked: %s', reason)
    _journal(journal, 'retention_blocked', reason=reason)


def prune(root, keep, *, hf_template=None, journal=None, on_blocked=_blocked):
    from harborrl.profiling import Span
    with Span('checkpoint.retention'):
        return _prune(root, keep, hf_template=hf_template, journal=journal, on_blocked=on_blocked)


def _retention_plan(root, latest, keep, hf_template):
    paths = _published(root, latest)
    if latest not in paths:
        raise ValueError(f'missing tracked checkpoint {latest}')
    # Do not stream the whole checkpoint every two seconds when nothing can be pruned.
    _expected(paths[latest], latest)
    committed = [step for step in sorted(paths) if _proof_paths(paths[step])[1].is_file()]
    if len(committed) <= keep:
        return []
    if committed[-1] != latest:
        raise ValueError('checkpoint commit changed during verification')
    # Validate the tracked successor last. Never fall back to an older successor.
    records = [_inspect(paths[step], step, hf_template) for step in committed]
    if hf_template:
        parent = _safe_path(Path(hf_template).parent)
        exports = {record['hf'] for record in records}
        if (len(exports) != len(records) or any(hf.parent != parent or root.is_relative_to(hf)
                or any(hf.is_relative_to(path) for path in paths.values()) for hf in exports)):
            raise ValueError('unsafe or shared HF retention target')
    if _latest(root) != latest:
        raise ValueError('checkpoint tracker changed during verification')
    return records[:-keep]


def _journal(journal, event, **fields):
    if journal:
        with _safe_path(journal).open('a') as stream:
            stream.write(json.dumps({'event': event, **fields}) + '\n')


def _prune(root, keep, *, hf_template=None, journal=None, on_blocked=_blocked):
    if type(keep) is not int or keep < 1:
        raise ValueError('keep must be a positive integer')
    try:
        root = _safe_path(root)
        try:
            latest = _latest(root)
        except FileNotFoundError:
            return []
        plan = _retention_plan(root, latest, keep, hf_template)
    except _INVALID as error:
        on_blocked(journal, str(error))
        return []
    removed = []
    for checkpoint in plan:
        for path in (checkpoint['path'], checkpoint['hf']):
            if path is None:
                continue
            if _safe_path(path) != path:
                raise ValueError('unsafe checkpoint retention target')
            files = [{'path': str(f.relative_to(path)), 'bytes': f.stat().st_size} for f in _files(path)]
            _journal(journal, 'prune_planned', path=str(path), successor=latest, files=files, time=time.time())
            shutil.rmtree(path)
            removed.append(str(path))
            _journal(journal, 'pruned', path=str(path))
        manifest, marker = _proof_paths(checkpoint['path'])
        marker.unlink()
        manifest.unlink()
    return removed


def _commit_main():
    parser = argparse.ArgumentParser(prog=f'{sys.argv[0]} commit', description=commit_checkpoint.__doc__)
    parser.add_argument('--checkpoint-root', required=True, type=Path)
    parser.add_argument('--manifest', required=True, type=Path,
                        help='Trusted writer JSON with step and files, never a scan of a saved directory')
    args = parser.parse_args(sys.argv[2:])
    try:
        manifest = _json(_safe_path(args.manifest).read_bytes())
        if _bound(manifest) or manifest.keys() & {'backend_commit', 'cursor', 'dataset', 'bundle'}:
            raise ValueError('use commit_checkpoint() with the original evidence for bound checkpoints')
        marker = commit_checkpoint(args.checkpoint_root, manifest['step'], expected_files=manifest['files'])
    except _INVALID as error:
        parser.error(f'cannot commit checkpoint: {error}')
    print(marker)
    return 0


def main():
    if sys.argv[1:2] == ['commit']:
        return _commit_main()
    parser = argparse.ArgumentParser(epilog='Use the commit subcommand to publish a trusted writer manifest.')
    parser.add_argument('--checkpoint-root', required=True, type=Path)
    parser.add_argument('--keep', type=int, default=2)
    parser.add_argument('--min-free-gb', type=float, default=128)
    parser.add_argument('--expected-gb', type=float, default=0)
    parser.add_argument('--margin', type=float, default=1.15)
    parser.add_argument('--hf-template')
    parser.add_argument('--resume-root', type=Path)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if (not command or args.keep < 1 or args.min_free_gb < 0 or args.expected_gb < 0 or args.margin < 1
            or not all(math.isfinite(x) for x in (args.min_free_gb, args.expected_gb, args.margin))):
        parser.error('valid command, retention count and space limits required')
    args.checkpoint_root = _safe_path(args.checkpoint_root)
    args.checkpoint_root.mkdir(parents=True, exist_ok=True)
    expected = args.expected_gb * 1024**3
    if args.resume_root:
        try:
            root = _safe_path(args.resume_root)
            latest = _latest(root)
            source = _inspect(_published(root, latest)[latest], latest)
            if _latest(root) != latest:
                raise ValueError('checkpoint tracker changed during verification')
        except _INVALID as error:
            raise RuntimeError(f'resume root contains no complete published checkpoint: {error}') from error
        expected = max(expected, source['bytes'])
    free = shutil.disk_usage(args.checkpoint_root).free
    required = max(args.min_free_gb * 1024**3, expected * args.margin)
    if free < required:
        raise RuntimeError(f'checkpoint preflight requires {required / 1024**3:.1f} GiB; free={free / 1024**3:.1f}')
    journal = _safe_path(args.checkpoint_root / 'retention.jsonl')
    journal.write_text(json.dumps({'event': 'start', 'keep': args.keep, 'free_bytes': free,
                                   'required_bytes': required, 'command': command}) + chr(10))
    # Suppress repeated diagnostics while the same save is pending, never verification.
    retain = partial(prune, args.checkpoint_root, args.keep, hf_template=args.hf_template,
                     journal=journal, on_blocked=lru_cache(maxsize=1)(_blocked))
    child = subprocess.Popen(command, start_new_session=True)
    stopping = None

    def stop(signum, _frame):
        nonlocal stopping
        if child.poll() is None:
            stopping = stopping or time.monotonic()
            try:
                os.killpg(child.pid, signum)
            except ProcessLookupError:
                pass

    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        while child.poll() is None:
            retain()
            if stopping and time.monotonic() - stopping > 30:
                stop(signal.SIGKILL, None)
            time.sleep(2)
        retain()
        return child.returncode
    finally:
        if child.poll() is None:
            stop(signal.SIGTERM, None)
            try:
                child.wait(30)
            except subprocess.TimeoutExpired:
                stop(signal.SIGKILL, None)
                child.wait()
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == '__main__':
    raise SystemExit(main())
