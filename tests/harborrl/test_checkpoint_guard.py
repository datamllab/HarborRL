import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest

from harborrl.platform import checkpoint_guard
from harborrl.platform.checkpoint_guard import commit_checkpoint, complete_checkpoints, prune


GUARD = [sys.executable, '-B', '-m', 'harborrl.platform.checkpoint_guard']


def archive(data):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as stream:
        stream.writestr(zipfile.ZipInfo('tensor'), data)
    return buffer.getvalue()


def writer_data(step):
    return {'.metadata': b'opaque metadata', 'common.pt': b'common',
            'metadata.json': json.dumps({'sharded_backend': 'torch_dist'}).encode(),
            '0.distcp': archive(b'data'), '__1_0.distcp': archive(str(step).encode())}


def expected_files(step):
    return {name: {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
            for name, data in writer_data(step).items()}


def checkpoint(root, step, *, commit=True):
    path = root / f'iter_{step:07d}'
    path.mkdir(parents=True)
    for name, data in writer_data(step).items():
        (path / name).write_bytes(data)
    if commit:
        commit_checkpoint(root, step, expected_files=expected_files(step))
    (root / 'latest_checkpointed_iteration.txt').write_text(str(step))
    return path


def test_prune_waits_for_published_complete_successor(tmp_path):
    first = checkpoint(tmp_path, 0)
    second = checkpoint(tmp_path, 1)
    (tmp_path / 'latest_checkpointed_iteration.txt').write_text('0')
    assert prune(tmp_path, 1) == []
    (tmp_path / 'latest_checkpointed_iteration.txt').write_text('1')
    archive = (second / '0.distcp').read_bytes()
    (second / '0.distcp').write_bytes(archive[:20])
    assert prune(tmp_path, 1) == []
    assert first.exists()
    (second / '0.distcp').write_bytes(archive)
    journal = tmp_path / 'retention.jsonl'
    assert prune(tmp_path, 1, journal=journal) == [str(first)]
    assert second.exists()
    assert [json.loads(line)['event'] for line in journal.read_text().splitlines()] == ['prune_planned', 'pruned']


def test_tracker_change_cancels_retention(tmp_path, monkeypatch):
    first = checkpoint(tmp_path, 0)
    second = checkpoint(tmp_path, 1)
    digest = checkpoint_guard._sha256

    def advance_tracker(path):
        if path == second / '0.distcp':
            (tmp_path / 'latest_checkpointed_iteration.txt').write_text('2')
        return digest(path)

    monkeypatch.setattr(checkpoint_guard, '_sha256', advance_tracker)
    assert prune(tmp_path, 1) == []
    assert first.exists() and second.exists()


def hf_exports(tmp_path):
    template = str(tmp_path / 'hf' / 'rollout-{rollout_id}')
    for step in (0, 1):
        hf = Path(template.format(rollout_id=step))
        hf.mkdir(parents=True)
        (hf / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'w': 'model.safetensors'}}))
        header = json.dumps({'w': {'data_offsets': [0, 4]}}).encode()
        (hf / 'model.safetensors').write_bytes(len(header).to_bytes(8, 'little') + header + b'data')
    return template


def test_prune_preserves_checkpoint_until_hf_export_complete(tmp_path):
    root = tmp_path / 'checkpoints'
    first = checkpoint(root, 0)
    second = checkpoint(root, 1)
    template = hf_exports(tmp_path)
    tail = Path(template.format(rollout_id=1)) / 'model.safetensors'
    good = tail.read_bytes()
    tail.write_bytes(good[:-1])
    assert prune(root, 1, hf_template=template) == []
    assert first.exists()
    tail.write_bytes(good)
    assert len(prune(root, 1, hf_template=template)) == 2
    assert not first.exists() and second.exists() and tail.exists()


def test_symlink_generation_is_never_pruned(tmp_path):
    outside = tmp_path / 'outside'
    external = checkpoint(outside, 0)
    root = tmp_path / 'root'
    checkpoint(root, 1)
    (root / 'iter_0000000').symlink_to(external, target_is_directory=True)
    assert [record['step'] for record in complete_checkpoints(root)] == [1]
    assert prune(root, 1) == []
    assert external.exists()


def test_supervisor_returns_child_status_and_checks_space_before_launch(tmp_path):
    prefix = [*GUARD, '--checkpoint-root', str(tmp_path / 'cp')]
    result = subprocess.run(prefix + ['--min-free-gb', '0', '--', sys.executable, '-c', 'raise SystemExit(7)'],
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 7, result.stderr
    marker = tmp_path / 'should-not-exist'
    result = subprocess.run(prefix + ['--min-free-gb', '1000000000', '--', sys.executable, '-c',
        f'from pathlib import Path; Path({str(marker)!r}).touch()'], capture_output=True, text=True, timeout=15)
    assert result.returncode != 0 and 'checkpoint preflight requires' in result.stderr
    assert not marker.exists()


@pytest.mark.parametrize('damage, message', [
    ('truncated', 'size mismatch'), ('missing', 'shard mismatch'), ('tampered', 'SHA-256 mismatch'),
    ('legacy', 'commit --checkpoint-root'), ('uncommitted', 'missing trusted writer commit'),
])
def test_resume_refuses_corrupt_latest_even_with_valid_older_checkpoint(tmp_path, damage, message):
    root = tmp_path / 'source'
    checkpoint(root, 0)
    second = checkpoint(root, 1, commit=damage != 'legacy')
    if damage == 'truncated':
        (second / '0.distcp').write_bytes(b'partial')
    elif damage == 'missing':
        (second / '__1_0.distcp').unlink()
    elif damage == 'tampered':
        (second / '0.distcp').write_bytes(archive(b'edit'))
    elif damage == 'uncommitted':
        (root / '.harborrl-commits' / f'{second.name}.commit').unlink()
    marker = tmp_path / 'child-started'
    result = subprocess.run([*GUARD, '--checkpoint-root', str(tmp_path / 'target'), '--resume-root', str(root),
        '--min-free-gb', '0', '--', sys.executable, '-c', f'from pathlib import Path; Path({str(marker)!r}).touch()'],
        capture_output=True, text=True, timeout=15)
    assert result.returncode != 0 and 'no complete published checkpoint' in result.stderr
    assert message in result.stderr
    assert not marker.exists()


def test_supervisor_consumes_writer_commit_and_allows_verified_resume(tmp_path):
    root = tmp_path / 'checkpoints'
    first = checkpoint(root, 0)
    latest = checkpoint(root, 1, commit=False)
    plan = tmp_path / 'writer.json'
    plan.write_text(json.dumps({'step': 1, 'files': expected_files(1)}))
    result = subprocess.run([*GUARD, '--checkpoint-root', str(root), '--keep', '1', '--min-free-gb', '0',
        '--', *GUARD, 'commit', '--checkpoint-root', str(root), '--manifest', str(plan)],
        capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert not first.exists() and latest.exists()
    assert Path(result.stdout.strip()).is_file()
    assert complete_checkpoints(root)[0]['verified']
    result = subprocess.run([*GUARD, '--checkpoint-root', str(tmp_path / 'target'), '--resume-root', str(root),
        '--min-free-gb', '0', '--', sys.executable, '-c', 'raise SystemExit(7)'],
        capture_output=True, text=True, timeout=15)
    assert result.returncode == 7, result.stderr


def test_legacy_discovery_never_authorizes_deletion_or_creates_proof(tmp_path):
    first = checkpoint(tmp_path, 0, commit=False)
    latest = checkpoint(tmp_path, 1, commit=False)
    (latest / '__1_0.distcp').unlink()
    assert [(r['step'], r['verified']) for r in complete_checkpoints(tmp_path)] == [(0, False), (1, False)]
    journal = tmp_path / 'retention.jsonl'
    assert prune(tmp_path, 1, journal=journal) == []
    event = json.loads(journal.read_text())
    assert event['event'] == 'retention_blocked' and 'commit --checkpoint-root' in event['reason']
    assert not (tmp_path / '.harborrl-commits').exists()
    with pytest.raises(ValueError, match='shard mismatch'):
        commit_checkpoint(tmp_path, 1, expected_files=expected_files(1))
    assert not (tmp_path / '.harborrl-commits').exists()
    checkpoint(tmp_path, 2)
    assert prune(tmp_path, 1) == []
    assert first.exists() and latest.exists()


@pytest.mark.parametrize('damage', [
    'missing', 'unexpected', 'nested', 'tampered', 'common.pt', '.metadata', 'metadata.json',
    'missing-marker', 'bad-marker', 'bad-manifest', 'wrong-step', 'legacy',
])
def test_invalid_tracked_generation_blocks_all_pruning(tmp_path, damage):
    old = checkpoint(tmp_path, 0)
    prior = checkpoint(tmp_path, 1)
    latest = checkpoint(tmp_path, 2, commit=damage != 'legacy')
    store = tmp_path / '.harborrl-commits'
    marker = store / f'{latest.name}.commit'
    manifest = store / f'{latest.name}.json'
    if damage == 'missing':
        (latest / '__1_0.distcp').unlink()
    elif damage == 'unexpected':
        (latest / 'other.distcp').write_bytes(archive(b'extra'))
    elif damage == 'nested':
        (latest / 'subdir').mkdir()
        (latest / 'subdir' / '0.distcp').write_bytes(archive(b'extra'))
    elif damage == 'tampered':
        (latest / '0.distcp').write_bytes(archive(b'edit'))
    elif damage in ('common.pt', '.metadata', 'metadata.json'):
        (latest / damage).write_bytes(writer_data(2)[damage][::-1])
    elif damage == 'missing-marker':
        marker.unlink()
    elif damage == 'bad-marker':
        marker.write_bytes(b'committed')
    elif damage == 'bad-manifest':
        manifest.write_bytes(manifest.read_bytes() + b' ')
    elif damage == 'wrong-step':
        manifest.write_text(json.dumps({'step': 1, 'files': expected_files(2)}))
        marker.write_text(hashlib.sha256(manifest.read_bytes()).hexdigest())
    journal = tmp_path / 'retention.jsonl'
    assert prune(tmp_path, 1, journal=journal) == []
    assert json.loads(journal.read_text())['event'] == 'retention_blocked'
    assert old.exists() and prior.exists() and latest.exists()
    assert [r['step'] for r in complete_checkpoints(tmp_path) if r['verified']] == [0, 1]


@pytest.mark.parametrize('change', ['../0.distcp', 'C:\\0.distcp', '/0.distcp', 'extra', 'size', 'digest', 'empty'])
def test_writer_rejects_invalid_plan_before_publishing(tmp_path, change):
    checkpoint(tmp_path, 1, commit=False)
    files = expected_files(1)
    if change == 'extra':
        del files['__1_0.distcp']
    elif change == 'size':
        files['0.distcp']['bytes'] -= 1
    elif change == 'digest':
        files['0.distcp']['sha256'] = '0' * 64
    elif change == 'empty':
        del files['0.distcp'], files['__1_0.distcp']
    else:
        files[change] = files.pop('0.distcp')
    with pytest.raises(ValueError):
        commit_checkpoint(tmp_path, 1, expected_files=files)
    assert not (tmp_path / '.harborrl-commits').exists()


@pytest.mark.parametrize('target', ['root', 'tracker', 'generation', 'shard', 'store', 'manifest', 'marker'])
def test_symlinks_cannot_supply_proof_or_data(tmp_path, target):
    root = tmp_path / 'checkpoints'
    first = checkpoint(root, 0)
    latest = checkpoint(root, 1)
    store = root / '.harborrl-commits'
    link = {'root': root, 'tracker': root / 'latest_checkpointed_iteration.txt', 'generation': latest,
            'shard': latest / '__1_0.distcp', 'store': store, 'manifest': store / f'{latest.name}.json',
            'marker': store / f'{latest.name}.commit'}[target]
    outside = link.rename(tmp_path / 'outside')
    link.symlink_to(outside, target_is_directory=outside.is_dir())
    assert prune(root, 1) == []
    assert first.exists() and latest.exists() and outside.exists()


@pytest.mark.parametrize('damage', ['index-link', 'shard-link', 'traversal', 'empty', 'shared'])
def test_hf_retention_requires_safe_distinct_exports(tmp_path, damage):
    root = tmp_path / 'checkpoints'
    first = checkpoint(root, 0)
    checkpoint(root, 1)
    template = hf_exports(tmp_path)
    hf = Path(template.format(rollout_id=1))
    index = hf / 'model.safetensors.index.json'
    if damage in ('index-link', 'shard-link'):
        link = index if damage == 'index-link' else hf / 'model.safetensors'
        outside = link.rename(tmp_path / 'outside')
        link.symlink_to(outside)
    elif damage == 'traversal':
        index.write_text(json.dumps({'weight_map': {'w': '../rollout-0/model.safetensors'}}))
    elif damage == 'empty':
        index.write_text(json.dumps({'weight_map': {}}))
    else:
        template = str(hf)
    assert prune(root, 1, hf_template=template) == []
    assert first.exists() and hf.exists()
