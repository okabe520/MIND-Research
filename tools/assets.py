"""List available model/data files and copy selected files into the asset directory."""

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
                [
                    {
                        "id": x["id"],
                        "path": resolve("assets/" + x["relative_path"]),
                        "role": x["role"],
                    }
                    for x in items
                ],
                indent=2,
            )
        )
        return
    if a.command == "restore" and not a.id:
        raise SystemExit("Select --id prefix(es); bulk copying is intentionally opt-in.")
    errors = []
    for x in items:
        target = Path(resolve("assets/" + x["relative_path"]))
        source = (
            a.source_root / x["relative_path"]
            if a.source_root
            else Path(x["original_location"])
            if a.use_original_locations
            else None
        )
        expected = x.get("sha256")
        if a.command == "restore":
            if source is None:
                raise SystemExit("Provide --source-root or --use-original-locations.")
            if not source.is_file():
                raise FileNotFoundError(source)
            source_value = sha(source)
            if expected is not None and source_value != expected:
                raise ValueError("Model/data file differs: " + x["id"])
            if target.exists():
                if sha(target) != source_value:
                    raise ValueError(
                        "Destination already contains a different file: " + str(target)
                    )
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                if sha(target) != source_value:
                    raise ValueError("File copy incomplete: " + x["id"])
        if not target.is_file() or target.stat().st_size == 0:
            errors.append(x["id"])
        elif expected is not None and sha(target) != expected:
            errors.append(x["id"])
        elif source is not None and (not source.is_file() or sha(target) != sha(source)):
            errors.append(x["id"])
    print(json.dumps({"selected": len(items), "failed": errors}, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
