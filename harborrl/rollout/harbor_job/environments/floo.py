"""Floo sandbox adapter on the shared audited HarborRL lifecycle.

Floo (https://getfloo.com) runs isolated micro-VM sandboxes for agents.
Its Python SDK, ``floo-sandbox``, follows Modal's ``Sandbox`` API:
``App.lookup``, ``Image.from_registry``, ``Sandbox.create``, ``exec``,
``filesystem`` file calls and ``terminate``.

This adapter subclasses :class:`ManagedOpenSandboxEnvironment` so it
passes the ``environment_class`` gate and reuses HarborRL's admission,
startup-slot, lifecycle-record and cleanup-debt machinery unchanged.
Only the provider calls differ: creation, command execution, file
transfer and termination go through ``floo_sandbox`` instead of the
OpenSandbox SDK. The credential file holds a Floo API key; it is handed
to the SDK through ``FLOO_API_KEY`` (and ``FLOO_ORG_ID`` when the
``org_id`` option is set), never written into configuration or records.

Known limits, stated plainly:

- Floo sandbox sizes top out at 4 vCPUs and 4 GiB of memory, so a task
  requesting more is rejected at start instead of silently downsized.
- The agent gateway URL is passed through unchanged, so it must be
  reachable from the public internet; Floo sandboxes have no route back
  to the runner host.
- Independent cleanup reconciliation (``reconcile.py``) still speaks
  the OpenSandbox inventory protocol. Until it learns Floo's REST
  surface (``GET /v1/orgs/sandboxes``, ``POST .../terminate``), a Floo
  attempt whose cleanup is unresolved keeps its admission debt and
  needs manual termination plus receipt handling by the operator.
"""
import asyncio
import os
import shlex
import tarfile
import tempfile
from pathlib import Path

from harborrl.rollout.harbor_job.environments.opensandbox import (
    ManagedOpenSandboxEnvironment,
)
from harborrl.rollout.harbor_job.sandbox_config import read_credential

try:  # Harbor >= 0.23 exports the result type beside BaseEnvironment.
    from harbor.environments.base import ExecResult
except ImportError:  # pragma: no cover - older Harbor layouts
    from harbor.environments.opensandbox import ExecResult  # type: ignore

# Largest Floo sandbox size ("large"): 4 vCPUs, 4 GiB memory, 16 GiB disk.
MAX_CPUS = 4
MAX_MEMORY_MB = 4096
# One filesystem write/read call carries at most 8 MiB on Floo.
MAX_FILE_BYTES = 8 * 1024 * 1024


def _load_floo():
    try:
        import floo_sandbox
    except ImportError as exc:
        raise RuntimeError(
            'Floo adapter requires the floo-sandbox package; '
            "install harborrl[sandbox] or 'pip install floo-sandbox'"
        ) from exc
    return floo_sandbox


class FlooEnvironment(ManagedOpenSandboxEnvironment):
    """Run Harbor trials in Floo sandboxes via the floo-sandbox SDK."""

    @classmethod
    def validate_config(cls, cfg):
        options = cfg.get('options') or {}
        if set(options) - {'app_name', 'org_id'}:
            raise ValueError('Floo options accept only app_name and org_id')
        app_name = options.get('app_name')
        if not isinstance(app_name, str) or not app_name.strip():
            raise ValueError('Floo options require a nonempty app_name')
        org_id = options.get('org_id')
        if org_id is not None and (not isinstance(org_id, str) or not org_id.strip()):
            raise ValueError('Floo org_id must be a nonempty string')
        if any(binding.get('options') for binding in cfg.get('bindings', [])):
            raise ValueError('Floo adapter does not accept binding options')
        if cfg.get('domain', '').rstrip('/') != 'https://api.getfloo.com':
            raise ValueError('Floo domain must be https://api.getfloo.com')

    @classmethod
    def _sign_in(cls, cfg):
        os.environ['FLOO_API_KEY'] = read_credential(cfg)
        org_id = (cfg.get('options') or {}).get('org_id')
        if org_id:
            os.environ['FLOO_ORG_ID'] = org_id

    @classmethod
    async def network_check(cls, cfg):
        """Verify the credential by listing unfinished sandboxes; allocates nothing."""
        cls._sign_in(cfg)
        floo = _load_floo()
        live = await asyncio.to_thread(lambda: len(list(floo.Sandbox.list())))
        return {'status': 'ok', 'provider': 'floo', 'live_sandboxes': live}

    def __init__(self, *args, **kwargs):
        self._floo_sandbox = None
        super().__init__(*args, **kwargs)
        self._floo_sandbox = None

    def _resources(self):
        config = getattr(self, 'task_env_config', None)
        cpus = getattr(config, 'cpus', None) or getattr(config, 'cpu', None)
        memory_mb = getattr(config, 'memory_mb', None)
        if cpus is not None and cpus > MAX_CPUS:
            raise ValueError(f'Floo sandboxes provide at most {MAX_CPUS} vCPUs')
        if memory_mb is not None and memory_mb > MAX_MEMORY_MB:
            raise ValueError(f'Floo sandboxes provide at most {MAX_MEMORY_MB} MiB of memory')
        resources = {}
        if cpus:
            resources['cpu'] = cpus
        if memory_mb:
            resources['memory'] = memory_mb
        return resources

    def _create(self):
        self._sign_in(self.cfg)
        floo = _load_floo()
        app = floo.App.lookup(self.cfg['options']['app_name'], create_if_missing=True)
        image = floo.Image.from_registry(self.binding['image'])
        return floo.Sandbox.create(
            app=app,
            image=image,
            timeout=self.cfg['lifecycle_minutes'] * 60,
            **self._resources(),
        )

    async def start(self, force_build):
        if self._startup_reservation is None:
            await self.reserve_startup()
        try:
            self.record_state('creating')
            try:
                sandbox = await asyncio.wait_for(
                    asyncio.to_thread(self._create), self.cfg['create_timeout_s'])
            except BaseException as exc:  # noqa: BLE001 - persist unknown allocation too
                self.startup_failed('create', exc)
                self.record_state('creation_unknown')
                self.cleanup_required(
                    'Floo sandbox creation outcome unknown; check the Floo '
                    'sandbox inventory before retry')
                raise RuntimeError('Floo sandbox creation outcome unknown') from None
            self._floo_sandbox = sandbox
            self._sandbox = sandbox
            self.record['sandbox_id'] = (
                getattr(sandbox, 'object_id', None) or getattr(sandbox, 'id', None))
            self.record_state('created')
            upload = getattr(self, '_upload_environment_dir_after_start', None)
            if upload is not None:
                await upload()
            self.record_state('ready')
        finally:
            await self.release_startup()

    async def stop(self, delete=True):
        sandbox, self._floo_sandbox = self._floo_sandbox, None
        self._sandbox = None
        if sandbox is None:
            await self.release_startup()
            return
        self.record_state('deleting')
        try:
            await asyncio.wait_for(
                asyncio.to_thread(sandbox.terminate), self.cfg['cleanup_timeout_s'])
        except BaseException:  # noqa: BLE001 - preserve cleanup debt on cancellation
            self.record_state('delete_failed')
            self.cleanup_required('Floo sandbox termination was not acknowledged')
            raise RuntimeError('Floo sandbox deletion failed') from None
        self.record_state('deleted')

    def _require_sandbox(self):
        if self._floo_sandbox is None:
            raise RuntimeError('Floo sandbox is not started')
        return self._floo_sandbox

    def _run(self, command, cwd, env, user):
        sandbox = self._require_sandbox()
        merged = dict(getattr(self, '_persistent_env', None) or {})
        merge = getattr(self, '_merge_env', None)
        merged.update(merge(env) if merge is not None else (env or {}))
        prefix = ''.join(f'export {key}={shlex.quote(str(value))}; '
                         for key, value in merged.items())
        if cwd:
            prefix += f'cd {shlex.quote(cwd)} && '
        script = prefix + command
        resolve = getattr(self, '_resolve_user', None)
        resolved = resolve(user) if resolve is not None else user
        if resolved not in (None, 'root', 0):
            script = f'su -s /bin/sh {shlex.quote(str(resolved))} -c {shlex.quote(script)}'
        process = sandbox.exec('bash', '-lc', script)
        stdout = process.stdout.read()
        stderr = process.stderr.read()
        return_code = process.wait()
        if return_code is None:
            return_code = getattr(process, 'returncode', 0)
        return ExecResult(stdout=stdout, stderr=stderr, return_code=return_code)

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        run = asyncio.to_thread(self._run, command, cwd, env, user)
        if timeout_sec is None:
            return await run
        return await asyncio.wait_for(run, timeout_sec)

    async def upload_file(self, source_path, target_path):
        data = Path(source_path).read_bytes()
        if len(data) > MAX_FILE_BYTES:
            raise ValueError('Floo filesystem calls carry at most 8 MiB per file')
        sandbox = self._require_sandbox()
        parent = str(Path(target_path).parent)
        await self.exec(f'mkdir -p {shlex.quote(parent)}')
        await asyncio.to_thread(sandbox.filesystem.write_bytes, data, str(target_path))

    async def download_file(self, source_path, target_path):
        sandbox = self._require_sandbox()
        data = await asyncio.to_thread(sandbox.filesystem.read_bytes, str(source_path))
        target = Path(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    async def upload_dir(self, source_dir, target_dir):
        source = Path(source_dir)
        with tempfile.NamedTemporaryFile(suffix='.tar.gz', delete=False) as stream:
            archive = Path(stream.name)
        try:
            with tarfile.open(archive, 'w:gz') as tar:
                tar.add(source, arcname='.')
            remote = f'/tmp/harborrl-upload-{os.getpid()}.tar.gz'
            await self.upload_file(archive, remote)
            result = await self.exec(
                f'mkdir -p {shlex.quote(str(target_dir))} && '
                f'tar -xzf {shlex.quote(remote)} -C {shlex.quote(str(target_dir))} && '
                f'rm -f {shlex.quote(remote)}')
            if result.return_code != 0:
                raise RuntimeError('Floo directory upload failed inside the sandbox')
        finally:
            archive.unlink(missing_ok=True)

    async def download_dir(self, source_dir, target_dir):
        remote = f'/tmp/harborrl-download-{os.getpid()}.tar.gz'
        result = await self.exec(
            f'tar -czf {shlex.quote(remote)} -C {shlex.quote(str(source_dir))} .')
        if result.return_code != 0:
            raise RuntimeError('Floo directory download failed inside the sandbox')
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / 'download.tar.gz'
            await self.download_file(remote, archive)
            await self.exec(f'rm -f {shlex.quote(remote)}')
            target = Path(target_dir)
            target.mkdir(parents=True, exist_ok=True)
            with tarfile.open(archive, 'r:gz') as tar:
                tar.extractall(target, filter='data')
