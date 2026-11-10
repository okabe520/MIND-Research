"""List, copy and verify selected data/checkpoint files from an external asset store."""

import argparse
import json
import hashlib
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from project_paths import ROOT, resolve


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8 * 2**20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["list", "check", "restore"])
    p.add_argument("--id", action="append", default=[])
    p.add_argument("--source-root", type=Path)
    p.add_argument("--use-original-locations", action="store_true")
    a = p.parse_args()
    data = json.loads((ROOT / "checkpoints/assets_manifest.json").read_text())
    items = [x for x in data["assets"] if not a.id or any(x["id"].startswith(i) for i in a.id)]
    if a.command == "list":
        print(
            json.dumps(
                [{k: x[k] for k in ["id", "bytes", "sha256", "role"]} for x in items], indent=2
            )
        )
        return
    if a.command == "restore" and not a.id:
        raise SystemExit("Select --id prefix(es); bulk copying is intentionally opt-in.")
    errors = []
    for x in items:
        target = Path(resolve("assets/" + x["relative_path"]))
        if a.command == "restore" and not target.exists():
            source = (
                (a.source_root / x["relative_path"])
                if a.source_root
                else Path(x["original_location"])
                if a.use_original_locations
                else None
            )
            if source is None:
                raise SystemExit(
                    "Provide --source-root asset-store or --use-original-locations (owner local only)."
                )
            if sha(source) != x["sha256"]:
                raise ValueError("Source checksum mismatch: " + x["id"])
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        if not target.exists() or sha(target) != x["sha256"]:
            errors.append(x["id"])
    print(json.dumps({"selected": len(items), "failed": errors}, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
