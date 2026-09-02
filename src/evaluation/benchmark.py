"""Standardized benchmark (per the "Benchmark Interface" requirement) re-constructed from the existing corpus.

The 60-query gold set built in ``notebooks/05_Retrieval_Layer.ipynb`` (cell
8) is the project's de-facto benchmark: article-title queries +
DEFINED_IN term-definition queries, each with a *target* lineage_id the
system must retrieve.  This module re-derives that set **identically**
(same filters, same random seed, same truncation at 60) so the evaluation
runs and the historical ``retrieval_summary.csv`` numbers stay comparable,
then re-expresses it in the standardized schema:

    {
      "query_id": "...",
      "question": "...",
      "reference_answer": "...",     # best-effort, see note below
      "relevant_document_ids": [...],
      "relevant_chunk_ids": [...],   # the target lineage_id(s)
      "relevant_entities": [...],
      "relevant_relationships": [...],
      "category": "article" | "term",
      "difficulty": "easy"|"medium",
      "leakage": {...},              # per "Avoid Data Leakage": was this a training positive?
      "metadata": {...}
    }

Note on ``reference_answer``: the gold set was built for *retrieval*, not
generation, so it carries a target passage but no authored reference answer.
To keep the framework honest (per "Do not invent fields" / "No Fabricated Results"), we set ``reference_answer`` to the **text of
the target chunk** -- the passage the correct answer must be grounded in --
and flag it as ``reference_basis: 'target_chunk_text'``.  Answer-level
metrics (F1/EM) are therefore measured against the target passage, not a
human-authored answer, and are reported with that caveat (per the "Answer-Level Metrics" requirement).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


def _repo_root() -> Path:
    import os
    env = os.getenv("ENERGY_AUDIT_ROOT")
    if env and Path(env).exists():
        return Path(env).resolve()
    cur = Path(__file__).resolve().parent
    for cand in [cur, *cur.parents]:
        if (cand / "notebooks").is_dir() and (cand / "data").is_dir():
            return cand
    return cur.parent


@dataclass
class BenchmarkItem:
    query_id: str
    question: str
    doc_id: str
    target_lineage_id: str
    category: str            # "article" | "term"
    term: Optional[str] = None
    article_title: Optional[str] = None
    reference_answer: Optional[str] = None
    reference_basis: str = "target_chunk_text"
    difficulty: str = "easy"
    metadata: dict = field(default_factory=dict)
    leakage: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "query_id": self.query_id,
            "question": self.question,
            "doc_id": self.doc_id,
            "reference_answer": self.reference_answer,
            "reference_basis": self.reference_basis,
            "relevant_document_ids": [self.doc_id],
            "relevant_chunk_ids": [self.target_lineage_id],
            "relevant_entities": ([self.term] if self.category == "term" else []),
            "relevant_relationships": [],
            "category": self.category,
            "difficulty": self.difficulty,
            "term": self.term,
            "article_title": self.article_title,
            "metadata": self.metadata,
            "leakage": self.leakage,
        }


def _build_gold(r, c) -> List[dict]:
    """Exact replica of notebook 05 cell 8 (filters + seed 7 + truncation 60)."""
    import random
    nodes = r.corpus["graph"].nodes
    articles = [n for n in nodes.values()
                if n.get("kind") == "article" and n.get("title")
                and not re.match(r"^Article\s+\d+$", n["title"].strip())]
    chunks_by_lid = {x.lineage_id: x for x in r.chunks}

    gold = []
    for n in articles:
        lid = n["lineage_id"]
        if lid not in chunks_by_lid:
            continue
        doc, num = lid.split(":article:")
        title = n["title"]
        if len(title) < 12:
            continue
        gold.append({"doc_id": doc, "num": num,
                     "question": f"{title} obligations under {doc}",
                     "target": lid, "category": "article",
                     "title": title, "chunk_text": chunks_by_lid[lid].text})

    defined_terms = 0
    for e in [json.loads(l) for l in
              (c.NOTEBOOKS_DATA / "graph" / "edges.jsonl").read_text().splitlines()
              if l.strip()]:
        if e["kind"] != "DEFINED_IN" or e.get("unresolved"):
            continue
        doc = e["doc_id"]
        term = e.get("term")
        if not term or len(term) < 4:
            continue
        target = next((x.lineage_id for x in r.chunks
                       if x.doc_id == doc and term in x.text and len(x.text) < 900),
                      None)
        if target is None:
            continue
        ch = chunks_by_lid[target]
        gold.append({"doc_id": doc,
                     "question": f"What does '{term}' mean in {doc}?",
                     "target": target, "category": "term", "term": term,
                     "chunk_text": ch.text})
        defined_terms += 1
        if defined_terms >= 40:
            break

    rnd = random.Random(7)
    # original dedupes by (doc_id, question, target) tuple -- replicate exactly
    seen = set()
    dedup = []
    for g in gold:
        key = (g["doc_id"], g["question"], g["target"])
        if key in seen:
            continue
        seen.add(key)
        dedup.append(g)
    gold = dedup
    rnd.shuffle(gold)
    return gold[:60]


def _leakage(probes: dict, item) -> dict:
    """Per "Avoid Data Leakage": was this query/target implicated by the LoRA training pairs?

    ``probes`` is a pre-computed dict (built once by :func:`leakage_probes`)
    of:
      positive_targets: set(lineage_id of every training positive)
      queries:          set(training query strings)
    """
    pos = probes["positive_targets"]
    qs = probes["queries"]
    return {
        "target_is_training_positive": item["target"] in pos,
        "question_matches_training_query": item["question"] in qs,
    }


def leakage_probes(pairs_path: Path, gold: List[dict]) -> dict:
    """Pre-compute the sets needed for the per-item leakage probe (per "Avoid Data Leakage")."""
    if not pairs_path.exists():
        return {"positive_targets": set(), "queries": set()}
    pos = set()
    qs = set()
    for line in pairs_path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            p = json.loads(line)
        except json.JSONDecodeError:
            continue
        if p.get("positive", {}).get("lineage_id"):
            pos.add(p["positive"]["lineage_id"])
        if p.get("query"):
            qs.add(p["query"])
    return {"positive_targets": pos, "queries": qs}


def build_benchmark(chunks_dir=None, graph_dir=None,
                    pairs_path: Optional[Path] = None
                    ) -> List[BenchmarkItem]:
    """Re-derive the 60-item benchmark and return standardized items.

    Deterministic: identical to the historical notebook construction, so the
    aggregate numbers it produces are comparable to ``retrieval_summary.csv``.
    """
    import common as c
    from retrieval import default_retriever

    if pairs_path is None:
        pairs_path = c.NOTEBOOKS_DATA / "retrieval" / "pairs_stage1.jsonl"

    r = default_retriever()
    gold = _build_gold(r, c)
    probes = leakage_probes(pairs_path, gold)
    n_leak = 0
    items = []
    for i, g in enumerate(gold, start=1):
        leak = _leakage(probes, g)
        n_leak += int(leak["target_is_training_positive"])
        items.append(BenchmarkItem(
            query_id=f"q{i:03d}",
            question=g["question"],
            doc_id=g["doc_id"],
            target_lineage_id=g["target"],
            category=g["category"],
            term=g.get("term"),
            article_title=g.get("title"),
            reference_answer=g.get("chunk_text"),
            reference_basis="target_chunk_text",
            difficulty="easy" if g["category"] == "article" else "medium",
            leakage=leak,
        ))
    items[-1].metadata["n_targets_that_are_training_positives"] = n_leak
    return items


def save(items: List[BenchmarkItem], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump([i.as_dict() for i in items], f, indent=2, ensure_ascii=False)
    return out_path


def load(items_or_path) -> List[BenchmarkItem]:
    """Accept a path (read json) or a list of dicts/`BenchmarkItem`s."""
    if isinstance(items_or_path, (list, tuple)):
        src = items_or_path
    else:
        with open(items_or_path) as f:
            src = json.load(f)
    if src and isinstance(src, BenchmarkItem):
        return list(src)
    if src and isinstance(src[0], BenchmarkItem):
        return list(src)
    out = []
    for d in src:
        out.append(BenchmarkItem(
            query_id=d["query_id"], question=d["question"],
            doc_id=d.get("doc_id", d["relevant_document_ids"][0]),
            target_lineage_id=d["relevant_chunk_ids"][0],
            category=d.get("category", "unknown"),
            term=d.get("term"), article_title=d.get("article_title"),
            reference_answer=d.get("reference_answer"),
            reference_basis=d.get("reference_basis", ""),
            difficulty=d.get("difficulty", "unknown"),
            metadata=d.get("metadata", {}), leakage=d.get("leakage", {}),
        ))
    return out


def summary(items: List[BenchmarkItem]) -> dict:
    from collections import Counter
    cats = Counter(i.category for i in items)
    docs = Counter(i.doc_id for i in items)
    leak_pos = sum(1 for i in items if i.leakage.get("target_is_training_positive"))
    leak_q = sum(1 for i in items if i.leakage.get("question_matches_training_query"))
    return {
        "n": len(items),
        "category_counts": dict(cats),
        "n_docs": len(docs),
        "docs": dict(sorted(docs.items(), key=lambda kv: -kv[1])[:12]),
        "leakage": {
            "targets_that_are_lora_training_positives": leak_pos,
            "questions_that_match_training_queries": leak_q,
            "note": ("data-leakage: the LoRA encoder was trained on "
                     "positive pairs whose target is this gold item's target. "
                     "Any dense-finetune row benefiting from this is a known "
                     "inflation; the base-encoder rows are the clean baseline."),
        },
    }
