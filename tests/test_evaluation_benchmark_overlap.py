"""Deterministic tests for benchmark construction + overlap ("Benchmark Interface" / "Retrieval Overlap Analysis").

No LLM.  Validates the gold-set is exactly 60, categories, deterministic
order, and the leakage probe, plus Jaccard / complementarity edge cases.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from evaluation import benchmark as B  # noqa: E402
from evaluation import overlap as O  # noqa: E402


# ---- benchmark ---------------------------------------------------------------
def _items():
    return B.build_benchmark()


def test_benchmark_size_60():
    assert len(_items()) == 60


def test_benchmark_categories():
    cats = {i.category for i in _items()}
    assert cats == {"article", "term"}


def test_benchmark_deterministic_ids():
    a = [i.query_id for i in _items()]
    b = [i.query_id for i in _items()]
    assert a == b
    assert a == [f"q{i:03d}" for i in range(1, 61)]


def test_benchmark_each_has_unique_target():
    items = _items()
    assert len({i.target_lineage_id for i in items}) == len(items)


def test_benchmark_reference_answer_present():
    items = _items()
    assert all(i.reference_answer for i in items)
    assert all(i.reference_basis == "target_chunk_text" for i in items)


# ---- leakage probe -----------------------------------------------------------
def test_leakage_flags_lora_positives():
    items = _items()
    pairs = Path(__file__).resolve().parent.parent / \
        "notebooks/data/retrieval/pairs_stage1.jsonl"
    probes = B.leakage_probes(pairs, items)
    pos = probes["positive_targets"]
    n = sum(1 for i in items if i.target_lineage_id in pos)
    # known: 49 of 60 gold targets are LoRA training positives
    assert n >= 40, n


def test_summary_reports_leakage():
    s = B.summary(_items())
    assert "leakage" in s
    assert s["leakage"]["targets_that_are_lora_training_positives"] >= 40


# ---- overlap -----------------------------------------------------------------
def test_jaccard_identical():
    assert O.jaccard({"a", "b"}, {"a", "b"}) == 1.0


def test_jaccard_disjoint():
    assert O.jaccard({"a"}, {"b"}) == 0.0


def test_jaccard_empty_union():
    assert O.jaccard(set(), set()) == 0.0


def test_jaccard_partial():
    assert abs(O.jaccard({"a", "b", "c"}, {"b", "c", "d"}) - 2 / 4) < 1e-9


def test_overlap_matrix_pairs():
    pq = {"dense": {"q1": [{"lineage_id": "a"}, {"lineage_id": "b"}]},
          "sparse": {"q1": [{"lineage_id": "b"}, {"lineage_id": "c"}]}}
    res = O.overlap_matrix(pq, ["dense", "sparse"], k=2)
    assert "dense~sparse" in res
    # top-2 dense {a,b}, sparse {b,c} -> inter {b}=1, union {a,b,c}=3
    # (overlap_matrix rounds to 4 dp -> 0.3333)
    assert res["dense~sparse"] == 0.3333


def test_overlap_skips_missing_systems():
    pq = {"dense": {"q1": [{"lineage_id": "a"}]}}
    res = O.overlap_matrix(pq, ["dense", "sparse"], k=1)
    assert "dense~sparse" not in res


def _item(qid, target):
    return B.BenchmarkItem(
        query_id=qid, question="q", doc_id="doc", target_lineage_id=target,
        category="article")


def test_complementarity_unique_only_by():
    items = [_item("q1", "a"), _item("q2", "d")]
    pq = {
        "dense":  {"q1": [{"lineage_id": "a"}], "q2": [{"lineage_id": "x"}]},
        "sparse": {"q1": [{"lineage_id": "x"}], "q2": [{"lineage_id": "d"}]},
        "graph":  {"q1": [{"lineage_id": "b"}], "q2": [{"lineage_id": "x"}]},
    }
    res = O.complementarity(pq, items, ["dense", "sparse", "graph"], k=1)
    ub = res["unique_relevant_only_by"]
    # q1 target a: only dense hits it; q2 target d: only sparse hits it
    assert ub["dense"] == 1
    assert ub["sparse"] == 1
    assert ub["graph"] == 0
    assert res["core_systems"] == ["dense", "sparse", "graph"]


def test_complementarity_fusion_only():
    items = [_item("q1", "c")]
    pq = {
        "dense": {"q1": [{"lineage_id": "a"}]},
        "sparse": {"q1": [{"lineage_id": "b"}]},
        "hybrid": {"q1": [{"lineage_id": "c"}, {"lineage_id": "a"}]},
    }
    res = O.complementarity(pq, items, ["dense", "sparse", "hybrid"], k=2)
    assert res["targets_found_only_after_fusion"] == 1
    assert res["queries_with_no_method_hitting_target"] == 1
