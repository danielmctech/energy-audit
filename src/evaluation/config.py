"""Centralised, reproducible evaluation configuration.

Implements the "Reproducibility" and "Evaluation Configuration Matrix" sections.

Every tunable -- seeds, top-k, fusion/rrf parameters, retrieval cutoffs,
generation parameters, evaluation metric set -- lives here so that notebooks
and CLI share one source of truth and no experiment parameter is hard-coded
across cells.  Changing a value here changes every run identically.

NOTE on methodological neutrality (per the "Methodological Neutrality" requirement): the SAME k-set, benchmark and
relevance judgments are applied to every system.  No per-system cutoffs are
chased to flatter one configuration.  The one intentional asymmetry is the
dense *model variant* (base vs LoRA stage1/stage2), which is exactly the
ablation the "Fine-Tuning Evaluation" requirement asks to isolate, and it is held on an otherwise
identical index.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple


def _repo_root() -> Path:
    """Repo root: honour ENERGY_AUDIT_ROOT, else walk up from this file."""
    env = os.getenv("ENERGY_AUDIT_ROOT")
    if env and Path(env).exists():
        return Path(env).resolve()
    cur = Path(__file__).resolve().parent
    for cand in [cur, *cur.parents]:
        if (cand / "notebooks").is_dir() and (cand / "data").is_dir():
            return cand
    return cur.parent


ROOT = _repo_root()
DATA = ROOT / "notebooks" / "data"
EVAL_RESULTS = DATA / "evaluation"

# Output sub-directories (per the "Output Structure" requirement).  Created on demand, never reorganised.
OUT_AGGREGATE = EVAL_RESULTS / "aggregate"
OUT_PER_QUERY = EVAL_RESULTS / "per_query"
OUT_RETRIEVAL = EVAL_RESULTS / "retrieval"
OUT_GENERATION = EVAL_RESULTS / "generation"
OUT_GRAPHS = EVAL_RESULTS / "graph"
OUT_ABLATION = EVAL_RESULTS / "ablations"
OUT_FIGURES = ROOT / "notebooks" / "data" / "figures"
OUT_REPORTS = EVAL_RESULTS / "reports"

#: Deterministic seeds.  Everything stochastic (bootstrap, scenario
#: construction, pair order, shuffle) reads a seed from here so results are
#: reproducible (per the "Bootstrap Confidence Intervals" and "Reproducibility" requirements).
SEED = 2024
BOOTSTRAP_SEED = 2024


@dataclass(frozen=True)
class EvalConfig:
    """All evaluation-time parameters.  ``frozen`` so a run's config can be
    hashed / embedded verbatim into the reproducibility report."""

    #: top-k values reported for Recall/Precision/Hit (per "Retrieval Metrics", "Precision@K", "Hit Rate / Success@K")
    k_values: Tuple[int, ...] = (1, 3, 5, 10, 20)
    #: retrieval cutoff used to fetch candidates before truncating to k.
    #: Larger than max(k) so that Precision@K is computed on a full top-k
    #: window ("Precision@K": do not divide by K if fewer than K were retrieved).
    retrieve_k: int = 50

    #: bootstrap resampling (per the "Bootstrap Confidence Intervals" requirement)
    n_bootstrap: int = 2000
    bootstrap_ci: float = 0.95

    #: LLM-as-judge / answer-model settings, shared by all systems so
    #: comparisons are on an identical generation footing (per "End-to-End RAG Evaluation" / "Methodological Neutrality").
    llm_model: str = "qwen3.8:27b"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 2048
    judge_model: str = "qwen3.8:27b"   # same family as generator -> documented
    judge_scale: int = 5               # 1..5 rubric

    #: Scenario construction protocol (per the "Additional information" requirement).
    #: Two architecturally independent drafters produce Candidate A / B;
    #: an anonymised adversarial adjudicator picks between them; a fourth,
    #: independent model escalates ONLY when the adjudicator rejects both.
    scenario_drafter_a: str = "gemma3:27b"
    scenario_drafter_b: str = "mistral-small3.1:24b"
    scenario_adjudicator: str = "qwen3.8:27b"
    scenario_escalator: str = "nemotron-3-nano:30b"

    def as_dict(self) -> dict:
        d = {}
        for f in self.__dataclass_fields__:
            d[f] = getattr(self, f)
        return d


#: Evaluation Configuration Matrix (per the "Evaluation Configuration Matrix" requirement).  Keyed by a stable name used
#: verbatim in tables / figures / per-query logs.
#:
#:   retrieval : sparse | dense | hybrid | graph | neo4j_graph |
#:               hybrid_graph  (Retriever.MODES)
#:   graph     : whether the result is a graph-traversal system
#:   reranking : "Not implemented" in this repo -> the row is present but
#:               explicitly marked N/A (user decision), never a fabricated value
#:   dense_model : "base" | "finetuned_stage1" | "finetuned_stage2" (ablation)
EXPERIMENTS: Dict[str, dict] = {
    # --- single-method baselines -----------------------------------------
    "dense":      {"retrieval": "dense",      "graph": False,
                   "reranking": "not_implemented", "dense_model": "base"},
    "sparse":     {"retrieval": "sparse",     "graph": False,
                   "reranking": "not_implemented", "dense_model": None},
    "hybrid":     {"retrieval": "hybrid",     "graph": False,
                   "reranking": "not_implemented", "dense_model": "base"},
    "graph":      {"retrieval": "graph",      "graph": True,
                   "reranking": "not_implemented", "dense_model": None},
    "neo4j":      {"retrieval": "neo4j_graph","graph": True,
                   "reranking": "not_implemented", "dense_model": None},
    # --- hybrid + graph composition (per "Graph + Hybrid Evaluation") ----
    # Distinct from ``hybrid``: this is the dedicated ``hybrid_graph`` retrieval
    # mode, which fuses sparse + dense + graph-neighbours via RRF so graph nodes
    # can enter the top-k and shift ordering, rather than the ``hybrid`` mode's
    # fixed top-k with only a graph-boost annotation on survivors.
    "hybrid_graph": {"retrieval": "hybrid_graph", "graph": True,
                     "reranking": "not_implemented", "dense_model": "base"},
    # --- fine-tuning ablation (per "Fine-Tuning Evaluation"): identical pipeline, 3 encoders --
    "dense_ft_s1":  {"retrieval": "dense", "graph": False,
                     "reranking": "not_implemented", "dense_model": "finetuned_stage1"},
    "dense_ft_s2":  {"retrieval": "dense", "graph": False,
                     "reranking": "not_implemented", "dense_model": "finetuned_stage2"},
}

#: Which experiments the *answer* (end-to-end RAG) evaluation runs.  Graph
#: systems use the GraphRAG query API; dense/sparse/hybrid/hybrid_graph
#: build a context from their retrieved chunks and run the same LLM.
#: hybrid_graph has the same context window and prompt as hybrid; the only
#: thing that differs is *which chunks rank into the top-5* (RRF fusion of
#: sparse + dense + 1-2 hop graph-neighbour lists can reorder the context).
GENERATION_SYSTEMS: Tuple[str, ...] = ("sparse", "dense", "hybrid", "hybrid_graph", "neo4j")

#: Metric names, in report order (Recall/Precision/Hit/MRR/nDCG).
RETRIEVAL_METRICS = ("recall", "precision", "hit", "mrr", "ndcg")

#: Failure taxonomy for error analysis (per the "Error Classification" requirement).  Stored as raw evidence +
#: a *suggested* label; the label is a hypothesis, not an assertion.
ERROR_LABELS = (
    "RETRIEVAL_FAILURE",
    "PARTIAL_RETRIEVAL",
    "CORRECT_RETRIEVAL_WRONG_ANSWER",
    "GRAPH_RETRIEVAL_FAILURE",
    "CONTEXT_FAILURE",
    "GENERATION_FAILURE",
    "HALLUCINATION",
    "CORRECT",
)
