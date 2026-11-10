"""Command-line entry points for data, training setup, inference and analysis."""

import argparse
import sys
import os
import subprocess
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "command",
        choices=[
            "smoke",
            "verify",
            "evaluate",
            "compare",
            "prepare",
            "replay",
            "assets",
            "training-bundle",
        ],
    )
    p.add_argument("args", nargs=argparse.REMAINDER)
    a = p.parse_args()
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), env.get("PYTHONPATH", "")])
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    if a.command == "replay":
        q = argparse.ArgumentParser()
        q.add_argument("entry")
        q.add_argument("--execute", action="store_true")
        q.add_argument("--allow-long-run", action="store_true")
        q.add_argument("arguments", nargs="*")
        v = q.parse_intermixed_args(a.args)
        registry = json.loads((ROOT / "experiments/entrypoints.json").read_text())
        item = next((x for x in registry if x["id"] == v.entry), None)
        if not item:
            raise SystemExit("Unknown entry. See experiments/entrypoints.json")
        cmd = [sys.executable, str(ROOT / item["file"]), *v.arguments]
        print(
            json.dumps(
                {"command": cmd, "kind": item["kind"], "default_action": "plan only"}, indent=2
            ),
            flush=True,
        )
        if not v.execute:
            return
        if env.get("MINER_ASSET_OVERRIDES"):
            raise SystemExit(
                (
                    "Replay writes its own outputs: remove read-only historical asset overrides; "
                    "restore assets to a new directory."
                )
            )
        if item["kind"] in ["training", "prepare"] and not v.allow_long_run:
            raise SystemExit("Long training/preparation requires --allow-long-run. Not executed.")
        if item["kind"] == "helper":
            raise SystemExit("Module helper, not an executable pipeline stage.")
        # Model modules named miner run in separate processes to keep their imports isolated.
        src = ROOT / item["file"]
        env["PYTHONPATH"] = os.pathsep.join(
            [
                str(src.parent),
                str(ROOT / "src"),
                str(ROOT / "src/frozen"),
                str(ROOT / "src/analysis"),
                str(ROOT / "src/local_runtime"),
                env["PYTHONPATH"],
            ]
        )
        subprocess.run(cmd, env=env, check=True, cwd=ROOT)
        return
    names = {
        "smoke": "smoke.py",
        "verify": "verify_results.py",
        "evaluate": "evaluate.py",
        "compare": "evaluate.py",
        "prepare": "prepare_data.py",
        "assets": "assets.py",
        "training-bundle": "prepare_training.py",
    }
    args = a.args
    if a.command == "compare":
        args = ["--methods", "full,category,uniform,shared", *args]
    subprocess.run(
        [sys.executable, str(ROOT / "tools" / names[a.command]), *args],
        env=env,
        check=True,
        cwd=ROOT,
    )


if __name__ == "__main__":
    main()
