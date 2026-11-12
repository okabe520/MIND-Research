"""Command-line entry points for data, training setup, inference and analysis."""

import argparse
import sys
import os
import subprocess
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def checked_run(cmd, **kwargs):
    try:
        return subprocess.run(cmd, **kwargs)
    except subprocess.CalledProcessError as exc:
        print(f"\nStage failed (exit {exc.returncode}): {subprocess.list2cmdline(cmd)}", file=sys.stderr)
        print("The underlying error is shown above. Run python run.py doctor to inspect environment and asset readiness; README gives stage order.", file=sys.stderr)
        raise SystemExit(exc.returncode) from None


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
            "encode-news",
            "doctor",
            "convergence",
            "external-test",
        ],
    )
    p.add_argument("args", nargs=argparse.REMAINDER)
    a = p.parse_args()
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), env.get("PYTHONPATH", "")])
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    for key, directory in {"HF_HOME": "huggingface", "CUDA_CACHE_PATH": "cuda", "MPLCONFIGDIR": "matplotlib"}.items():
        env.setdefault(key, str(ROOT / ".cache" / directory))
    if a.command == "replay":
        q = argparse.ArgumentParser()
        q.add_argument("entry")
        q.add_argument("--execute", action="store_true")
        q.add_argument("--allow-long-run", action="store_true")
        q.add_argument("arguments", nargs="*")
        forwarded = []
        wrapper_args = a.args
        if "--" in wrapper_args:
            split = wrapper_args.index("--")
            forwarded = wrapper_args[split + 1:]
            wrapper_args = wrapper_args[:split]
        v = q.parse_intermixed_args(wrapper_args)
        v.arguments.extend(forwarded)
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
        checked_run(cmd, env=env, check=True, cwd=ROOT)
        return
    names = {
        "smoke": "smoke.py",
        "verify": "verify_results.py",
        "evaluate": "evaluate.py",
        "compare": "evaluate.py",
        "prepare": "prepare_data.py",
        "assets": "assets.py",
        "training-bundle": "prepare_training.py",
        "encode-news": "encode_news.py",
        "doctor": "doctor.py",
        "convergence": "convergence.py",
        "external-test": "external_test.py",
    }
    args = a.args
    if a.command == "compare":
        args = ["--methods", "full,category,uniform,shared", *args]
    checked_run(
        [sys.executable, str(ROOT / "tools" / names[a.command]), *args],
        env=env,
        check=True,
        cwd=ROOT,
    )


if __name__ == "__main__":
    main()
