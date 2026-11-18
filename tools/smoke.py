"""CPU checks of padding, empty histories and cached weighted-MINER scoring."""

import os
import sys
import json
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/analysis")]
os.environ["MINER_INFERENCE_BENCH_OUT"] = str(ROOT / "outputs/smoke")
import inference_bench_common as c
from shared_attention import SharedAttention, reference_shared_logits
from external_test import shared_scores


def main():
    torch = c.torch
    torch.manual_seed(20261024)
    V = torch.randn(12, 8)
    V[0] = 0
    cat = torch.tensor([0, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1])
    head = c.m.MINERHead(torch.randn(3, 4), dimension=8, context=4, k=3).eval()
    hi = torch.tensor([[1, 2, 0], [0, 0, 0], [3, 0, 0]])
    ci = torch.tensor([[4, 5], [6, 7], [8, 9]])
    with torch.inference_mode():
        direct, reg = head(V[hi], V[ci], cat[hi], cat[ci], hi != 0)
        cache = c.prepare("A", head, V)
        pooled = c.match_A(head, cache, c.history_A(head, cache, hi, cat), ci, cat)
        assert torch.allclose(direct, pooled, atol=2e-6, rtol=2e-6)
        assert torch.isfinite(direct).all() and torch.isfinite(reg).all()
        assert torch.equal(direct[1], torch.zeros(2))
        assert torch.allclose(direct[2], V[3] @ V[ci[2]].T, atol=2e-6)
        shorter, _ = head(V[hi[:1, :2]], V[ci[:1]], cat[hi[:1, :2]], cat[ci[:1]], hi[:1, :2] != 0)
        assert torch.allclose(shorter, direct[:1], atol=2e-6)
        shared = SharedAttention(head.codes).eval()
        assert shared.shared_code.shape == (4,)
        assert not list(shared.parameters()) and not shared.shared_code.requires_grad
        projected = cache["Z"][hi]
        torch.testing.assert_close(shared(projected), reference_shared_logits(head.codes, projected), atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(shared(projected[0]), reference_shared_logits(head.codes, projected[0]), atol=2e-6, rtol=2e-6)
        reference = lambda z: reference_shared_logits(head.codes, z)
        optimized = shared_scores(c, head, cache, hi, ci, cat, shared)
        expected = shared_scores(c, head, cache, hi, ci, cat, reference)
        torch.testing.assert_close(optimized, expected, atol=2e-6, rtol=2e-6)
        assert torch.equal(optimized[1], torch.zeros(2))
        shortened = shared_scores(c, head, cache, hi[:1, :2], ci[:1], cat, shared)
        torch.testing.assert_close(shortened, optimized[:1], atol=2e-6, rtol=2e-6)
    for p in [
        ROOT / "run.py",
        *list((ROOT / "src").rglob("*.py")),
        *list((ROOT / "tools").glob("*.py")),
    ]:
        compile(p.read_text(encoding="utf-8-sig"), str(p), "exec")
    entries = json.loads((ROOT / "experiments/entrypoints.json").read_text())
    for x in entries:
        assert (ROOT / x["file"]).is_file(), x
    print(
        json.dumps(
            {
                "passed": True,
                "tests": [
                    "direct vs category-cached full MINER",
                    "finite empty history and zero scores",
                    "single history dot product",
                    "padding invariance",
                    "frozen single-query shared attention vs 32-logit reference",
                    "shared external scoring, empty history and padding",
                    "compile all source",
                    "experiment entry paths",
                ],
                "entries": len(entries),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
