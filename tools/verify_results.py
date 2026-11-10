"""Compare per-impression metrics with saved internal-validation summaries."""

import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(relative_path):
    return json.loads((ROOT / relative_path).read_text(encoding="utf-8"))


def main():
    checks = {}

    def check(name, actual, expected):
        error = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
        assert error < 1e-11, (name, error)
        checks[name] = {"value": np.asarray(actual).tolist(), "max_abs_error": error}

    full_status = read("results/01_fullbert/status.json")
    simple_status = read("results/04_simplified_training/status.json")
    with np.load(ROOT / "results/01_fullbert/metrics_epoch5.npz") as data:
        check("fullbert", data["metrics"].mean(0), full_status["validation_metrics"][-1]["metrics"])
    with np.load(ROOT / "results/04_simplified_training/metrics_epoch5.npz") as data:
        check(
            "independent_simplified",
            data["metrics"].mean(0),
            simple_status["validation_metrics"][-1]["metrics"],
        )
    coverage = next(
        row
        for row in read("results/03_head_analysis/coverage_summary.json")
        if row["group"] == "All"
    )
    with np.load(ROOT / "results/05_scoring_methods/metrics.npz") as data:
        for method in ["full", "uniform", "category"]:
            check(method, data[method].mean(0), coverage["metrics"][method])
    shared = next(
        row
        for row in read("results/03_head_analysis/coverage_shared_summary.json")
        if row["group"] == "All"
    )
    with np.load(ROOT / "results/05_scoring_methods/shared_metrics.npz") as data:
        check("shared", data["metrics"].mean(0), shared["shared_metrics"])
    fallback = next(
        row for row in read("results/07_empty_history/main_summary.json") if row["group"] == "All"
    )
    with np.load(ROOT / "results/07_empty_history/metrics.npz") as data:
        check(
            "empty_fallback",
            data["empty_fallback"].mean(0),
            fallback["methods"]["empty_fallback"]["metrics"],
        )
    rows = read("results/02_dynamic_k/summary.json")
    for mode in ["32", "dynamic"]:
        selected = [
            row["metrics"][3]
            for row in rows
            if row.get("mode") == mode
            and row.get("regularization") == "pair"
            and not row.get("pilot", False)
        ]
        assert len(selected) == 3
        checks["frozen_" + mode] = {"nDCG10": float(np.mean(selected)), "seeds": 3}
    assert full_status["state"] == simple_status["state"] == "completed"
    assert full_status["step"] == simple_status["step"] == 7405
    assert full_status["epoch"] == simple_status["epoch"] == 5
    print(json.dumps({"passed": True, "checks": checks}, indent=2))
    return checks


if __name__ == "__main__":
    main()
