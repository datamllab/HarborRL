#!/bin/sh
# Standalone check for an answer on stdin. CPU replay verifies in memory.
set -eu
python -c '
import json, pathlib, sys
with pathlib.Path(sys.argv[1]).open(encoding="utf-8") as table:
    expected = json.load(table)["target"]
print(json.dumps({"reward": int(sys.stdin.read().strip() == expected)}))
' "$(dirname "$0")/../table.json" >reward.json
