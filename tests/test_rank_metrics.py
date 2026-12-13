"""Regression tests for the ranking metrics in src/real_rank.py (cases from the external review)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from real_rank import borda, jclean, ndcg_at  # noqa: E402


def test_ndcg_ignores_input_order_for_ties():
    keys = [f"p{i}" for i in range(10)]
    truth = {k: float(i) for i, k in enumerate(keys)}
    score = {k: 1.0 for k in keys}
    a, b = ndcg_at(score, truth, keys), ndcg_at(score, truth, keys[::-1])
    assert abs(a - b) < 1e-12 and 0.4 < a < 0.7          # chance level, not 0.20 or 1.00


def test_ndcg_perfect_and_partial_ties():
    keys = [f"p{i}" for i in range(10)]
    truth = {k: float(i) for i, k in enumerate(keys)}
    assert abs(ndcg_at(dict(truth), truth, keys) - 1) < 1e-12
    s = dict(truth); s["p9"] = s["p8"] = 100.0             # tie between the two best = mean of both orders
    s1, s2 = dict(truth), dict(truth); s2["p8"] = 100.0
    assert abs(ndcg_at(s, truth, keys) - (ndcg_at(s1, truth, keys) + ndcg_at(s2, truth, keys)) / 2) < 1e-12


def test_borda_missing_is_neutral():
    keys = ["a", "b", "c", "d"]
    tot = borda([{"a": 2.0, "b": 1.0}], keys)             # one source covers two phones
    assert tot["a"] == 1.0 and tot["b"] == 0.0 and tot["c"] == tot["d"] == 0.5


def test_json_clean():
    assert jclean({"x": np.nan, "y": [1.0, np.float64("inf")]}) == {"x": None, "y": [1.0, None]}
