"""Offline contracts for installed declarations and an explicitly run lock producer."""
import json
import sys
from importlib import metadata
from pathlib import Path

import pytest

from harborrl.cli import main
from harborrl.options.catalog import build_catalog
from harborrl.tasks.content import tomllib, tree_digest
from harborrl.tasks.external_providers import discover_providers, resolve_provider
from harborrl.tasks.jsonl_provider import JsonlTaskProvider
from harborrl.tasks.provider import NativeTaskProvider

PROJECT = Path(__file__).resolve().parents[2] / "examples/native/provider_package"
GROUP = "harborrl.task_providers.v1"


@pytest.fixture
def installed(monkeypatch):
    packages = []

    def points():
        return metadata.EntryPoints(point for package in packages for point in package.entry_points)

    def forbidden(*args, **kwargs):
        pytest.fail("Discovery must not load producers or locate package files")

    monkeypatch.setattr(metadata, "entry_points", points)
    monkeypatch.setattr(metadata.EntryPoint, "load", forbidden)
    monkeypatch.setattr(metadata.PathDistribution, "locate_file", forbidden)
    return packages


def distribution(root, name, *, version="1.0", requires=("harborrl",), group=GROUP,
                 entries="orders = sample_producer:main"):
    root.mkdir()
    headers = ["Metadata-Version: 2.1", f"Name: {name}", f"Version: {version}"]
    headers.extend(f"Requires-Dist: {value}" for value in requires)
    (root / "METADATA").write_text("\n".join(headers) + "\n", encoding="utf-8")
    (root / "entry_points.txt").write_text(f"[{group}]\n{entries}\n", encoding="utf-8")
    return metadata.Distribution.at(root)


def test_package_appears_and_disappears_without_import(installed, tmp_path, monkeypatch, capsys):
    class Guard:
        def find_spec(self, fullname, *args):
            if fullname.split(".")[0] == "harborrl_orders_provider":
                pytest.fail("Discovery tried to import the external package")

    monkeypatch.setattr(sys, "meta_path", [Guard(), *sys.meta_path])
    project = tomllib.loads((PROJECT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    target = project["entry-points"][GROUP]["orders"]
    assert target == project["scripts"]["harborrl-orders"] == "harborrl_orders_provider.__main__:main"
    before = build_catalog()
    assert before["external_providers"] == []
    with pytest.raises(ValueError, match="Install a trusted package"):
        resolve_provider("orders", 1)
    installed.append(distribution(tmp_path / "orders.dist-info", project["name"], version=project["version"],
                                  requires=project["dependencies"], entries=f"orders = {target}"))
    declaration = {
        "id": "orders", "protocol_version": 1, "package": "harborrl-orders-provider",
        "package_version": "0.1.0", "status": "declared", "trainable": False,
        "dependencies": ["harborrl"], "capabilities": ["write_native_json", "write_native_jsonl"],
        "required_fields": ["tasks_dir", "revision", "output"],
    }
    assert resolve_provider("orders", protocol_version=1) == declaration
    assert build_catalog() == {**before, "external_providers": [declaration]}
    assert main(["options", "providers", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "catalog_version": 1, "schema_versions": before["schema_versions"], "external_providers": [declaration],
    }
    assert main(["options", "providers"]) == 0
    text = capsys.readouterr().out
    for field in ("orders", "protocol v1", "harborrl-orders-provider 0.1.0", "declarations only",
                  "write_native_jsonl", "dependencies=harborrl", "tasks_dir, revision, output"):
        assert field in text
    installed.clear()
    assert discover_providers() == []
    with pytest.raises(ValueError, match="not found"):
        resolve_provider("orders", 1)


def test_exact_protocol_and_id(installed, tmp_path):
    installed.append(distribution(tmp_path / "future.dist-info", "future", group="harborrl.task_providers.v2"))
    row, = discover_providers()
    assert row["status"] == "unsupported_protocol" and row["protocol_version"] == 2
    assert row["capabilities"] == []
    with pytest.raises(ValueError, match="Install a release declaring protocol v1"):
        resolve_provider("orders", 1)
    installed.append(distribution(tmp_path / "current.dist-info", "current"))
    assert resolve_provider("orders", 1)["package"] == "current"
    for requested in (2, "1", True, 1.0):
        with pytest.raises(ValueError, match="protocol version 1"):
            resolve_provider("orders", requested)
    for requested in ("Orders", " orders", "../orders", "orders:main"):
        with pytest.raises(ValueError, match="provider ID"):
            resolve_provider(requested, 1)


def test_conflicts_are_local_and_order_independent(installed, tmp_path, capsys):
    builtin = build_catalog()["task_providers"]
    installed.append(distribution(tmp_path / "second.dist-info", "second"))
    installed.append(distribution(tmp_path / "first.dist-info", "first", entries=(
        "orders = first:main\nnative_harbor = first:main\nharbor_jsonl = first:main\nother = first:main")))
    rows = discover_providers()
    installed.reverse()
    assert discover_providers() == rows
    assert [row["package"] for row in rows if row["id"] == "orders"] == ["first", "second"]
    for provider_id in ("orders", "native_harbor", "harbor_jsonl"):
        assert all(row["status"] == "conflict" for row in rows if row["id"] == provider_id)
        with pytest.raises(ValueError, match="conflict.*Remove duplicate packages"):
            resolve_provider(provider_id, 1)
    assert resolve_provider("other", 1)["status"] == "declared"
    assert main(["options", "tasks", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["task_providers"] == builtin and "external_providers" not in result
    installed.pop()
    assert resolve_provider("orders", 1)["package"] == "first"


def test_untrusted_values_are_never_rendered_or_followed(installed, tmp_path, capsys):
    installed.append(distribution(tmp_path / "ignored.dist-info", "ignored", group=GROUP + ".extra"))
    installed.append(distribution(tmp_path / "bad.dist-info", "<tag>", version="$(cmd)", entries="bad = bad:main"))
    installed.append(distribution(tmp_path / "sample.dist-info", "example", entries=(
        "<tag> = fake:main\npath = ../../outside:main\ncall = example:main()\norders = example:main"),
        requires=("harborrl>=0.1", "addon[extra] @ file:///outside", 'addon; python_version < "4"')))
    rows = discover_providers()
    assert [(row["id"], row["status"]) for row in rows] == [
        ("bad", "invalid"), ("call", "invalid"), ("orders", "declared"), ("path", "invalid"),
    ]
    assert resolve_provider("orders", 1)["dependencies"] == ["addon", "harborrl"]
    for provider_id in ("bad", "call", "path"):
        with pytest.raises(ValueError, match="Invalid metadata"):
            resolve_provider(provider_id, 1)
    for flags in ([], ["--json"]):
        assert main(["options", "providers", *flags]) == 0
        output = capsys.readouterr().out
        assert all(word not in output for word in ("<tag>", "$(cmd)", "outside", "python_version", ":main"))


def test_unreadable_entry_points_preserve_builtin_options(installed, monkeypatch):
    before = build_catalog()

    def unreadable():
        raise ValueError("Broken entry point metadata")

    monkeypatch.setattr(metadata, "entry_points", unreadable)
    assert build_catalog() == before
    with pytest.raises(ValueError, match="Repair the package metadata"):
        resolve_provider("orders", 1)


@pytest.fixture
def orders(monkeypatch):
    # Run the trusted console entry point directly, without building or installing.
    monkeypatch.syspath_prepend(str(PROJECT / "src"))
    from harborrl_orders_provider.__main__ import main as orders_main

    return orders_main


def make_task(root, extra=""):
    (root / "tests").mkdir(parents=True)
    (root / "task.toml").write_text('[environment]\ndocker_image = "example:1"\n' + extra, encoding="utf-8")
    (root / "instruction.md").write_text("Look up an order.\n", encoding="utf-8")
    (root / "tests/test.sh").write_text("exit 1\n", encoding="utf-8")


@pytest.mark.parametrize("suffix, reader", [(".json", NativeTaskProvider()), (".jsonl", JsonlTaskProvider())])
def test_example_round_trip(orders, tmp_path, suffix, reader):
    root = tmp_path / "local tasks"
    make_task(root / "order-b")
    make_task(root / "order-a")
    target = tmp_path / "locks" / ("orders" + suffix)
    source = root / "order-b" if suffix == ".json" else root
    args = ["--tasks-dir", str(source), "--revision", "source-v3", "--output", str(target)]
    assert orders(args) == 0
    config = {"tasks": {"catalog": str(target)}}
    rows = reader.catalog(config)
    expected = ["order-b"] if suffix == ".json" else ["order-a", "order-b"]
    assert [row["id"] for row in rows] == expected
    for row in rows:
        task = root / row["id"]
        assert row["revision"] == "source-v3" and Path(row["path"]) == task
        assert row["task_digest"] == tree_digest(task) and row["reward_profile"]["key"] == "reward"
    before = target.read_bytes()
    with pytest.raises(SystemExit):
        orders(args)
    assert target.read_bytes() == before
    (root / "order-b/instruction.md").write_text("Changed", encoding="utf-8")
    with pytest.raises(ValueError, match="content changed"):
        reader.catalog(config)


def test_example_rejects_partial_locks(orders, tmp_path, capsys):
    root = tmp_path / "collection"
    make_task(root / "a")
    make_task(root / "b", "gpus = 1\n")
    target = tmp_path / "orders.json"
    with pytest.raises(SystemExit) as error:
        orders(["--tasks-dir", str(root), "--revision", "r1", "--output", str(target)])
    assert error.value.code == 2 and "UNSUPPORTED" in capsys.readouterr().err
    assert not target.exists()
