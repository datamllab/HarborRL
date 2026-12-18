"""End-to-end CLI matrix for a checkout containing the production bundle receiver."""
import json
import shutil
import sys
from pathlib import Path

from harborrl.cli import main
from harborrl.trajectories.native import digest, read_json


def test_portable_production_receiver_matrix(tmp_path, capsys):
    before = set(sys.modules)
    from harborrl.export.bundle import acknowledge_bundle, read_bundle

    source = Path(__file__).resolve().parents[2] / "examples/native/tasks/orders"
    task = shutil.copytree(source, tmp_path / "external")
    (task / "table.json").write_text('{"target":"dispatched-51"}')
    digests, bundle_ids = set(), set()
    for receiver in ("bundle", "slime"):
        for site in ("local", "hub"):
            output = tmp_path / f"{site}-{receiver}"
            args = ["run", str(task), "--site", site, "--output", str(output), "--replay"]
            if (site, receiver) != ("local", "bundle"):
                args.extend(["--to", receiver])
            assert main(args) == 0
            summary = json.loads(capsys.readouterr().out)
            assert summary["receiver"] == receiver and summary["evidence_kind"] == "synthetic"
            digests.add(summary["ir_digest"])
            if receiver == "bundle":
                batch, groups = read_bundle(output, allow_synthetic=True)
                assert digest(groups) == summary["ir_digest"]
                assert batch.groups[0].group_size == 2 and len(groups) == 1
                assert groups[0][1]["turns"][1]["model_output_text"] == "dispatched-51"
                assert summary["bundle_id"]
                bundle_ids.add(summary["bundle_id"])
                acknowledge_bundle(output, consumer="portable-cpu", allow_synthetic=True)
                assert not {"torch", "slime", "ray", "transformers"}.intersection(set(sys.modules) - before)
            else:
                assert read_json(output / "slime-summary.json") == summary
                assert [s["trajectory_id"] for s in summary["samples"]] == [
                    unit.trajectory_id for unit in batch.groups[0].trajectories for _ in unit.turns
                ]
    assert len(digests) == len(bundle_ids) == 1
