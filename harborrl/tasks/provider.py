"""Native Harbor task discovery, locking, and prompt materialization."""
from __future__ import annotations

from pathlib import Path

from harborrl.data.harbor.native_inspector import inspect_native
from harborrl.tasks.locks import read_catalog


class NativeTaskProvider:
    provider_id = "native_harbor"
    jsonl = False

    def discover(self, tasks_dir):
        return sorted(path.parent for path in Path(tasks_dir).rglob("task.toml"))

    def inspect(self, path, *, expected_digest=None):
        return inspect_native(path, expected_digest=expected_digest)

    def catalog(self, config):
        return read_catalog(config, jsonl=self.jsonl)

    def prompt_rows(self, entries):
        rows = []
        for entry in entries:
            instruction = (Path(entry["path"]) / "instruction.md").read_text(encoding="utf-8")
            metadata = {"harborrl_native": True, "native_task": entry}
            if self.jsonl:
                metadata["task_provider"] = self.provider_id
            rows.append({"task": instruction, "metadata": metadata})
        return rows
