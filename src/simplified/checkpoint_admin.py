"""Inspect retained checkpoint roles and resume candidates."""

import argparse
import json
from pathlib import Path
from checkpoint_store import Store, statistics, budget

p = argparse.ArgumentParser()
p.add_argument("command", choices=["status", "repair-index", "pin"])
p.add_argument("--run-dir", required=True)
p.add_argument("--file")
p.add_argument("--reason")
a = p.parse_args()
root = Path(__file__).resolve().parents[1]
run = Path(a.run_dir).resolve()
assert any(
    run.is_relative_to((root / x).resolve()) for x in ["runs", "tests"]
), "Unexpected run path"
d = run / "checkpoints"
if a.command == "status":
    result = dict(checkpoints=statistics(d), budget=budget(d))
else:
    from operations import Lease

    with Lease():
        result = (
            Store(d).repair() if a.command == "repair-index" else Store(d).pin(a.file, a.reason)
        )
print(json.dumps(result, ensure_ascii=False, indent=2))
