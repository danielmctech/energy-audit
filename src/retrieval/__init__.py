"""Hybrid Sparse-Dense-Graph RAG retrieval layer.

``retrieve(query, k, mode)`` returns ranked ``RetrievedChunk`` records with
full lineage (lineage_id + source text + methods that surfaced it + graph
edge provenance). Modes:
``sparse | dense | graph | neo4j_graph | hybrid | hybrid_graph``.

``graph``        = bounded BFS over CROSS_REFERENCES/AMENDS from sparse seeds.
``neo4j_graph``  = vector-seeded bounded Cypher traversal over all four edge
                   kinds, both directions (Neo4j-backed, P2).
``hybrid``       = RRF(sparse, dense); graph neighbours are annotated but do
                   not enter the candidate pool (fixed ordering).
``hybrid_graph`` = RRF(sparse, dense, graph-neighbours); graph-sourced chunks
                   are fused in alongside the channel lists, so they can enter
                   the top-k and shift relative ordering.

All internal search methods return lineage-keyed ranked lists:
``[(lineage_id, raw_score), ...]`` sorted by score desc.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import json

from ._corpus import load_corpus
from .fusion import GRAPH_BOOST, rrf_fuse
from .sparse import SparseIndex

__all__ = ["RetrievedChunk", "Retriever", "retrieve", "default_retriever"]


@dataclass
class RetrievedChunk:
    text: str
    lineage_id: str
    source_methods: List[str]
    score: float
    graph_edge_type: Optional[str] = None  # e.g. "CROSS_REFERENCES@1hop"
    model_variant: Optional[str] = None   # base | finetuned_stageN
    doc_id: Optional[str] = None
    node_type: Optional[str] = None
    extra: dict = field(default_factory=dict)


class _Lazy:
    def __init__(self, fn):
        self._fn = fn
        self._value = None
        self._lock = threading.Lock()

    def get(self):
        with self._lock:
            if self._value is None:
                self._value = self._fn()
            return self._value


class Retriever:
    MODES = ("sparse", "dense", "graph", "neo4j_graph", "hybrid",
             "hybrid_graph")

    def __init__(self, chunks_dir: Optional[Path] = None,
                 graph_dir: Optional[Path] = None,
                 dense_models: Optional[list] = None,
                 dense_specs: Optional[dict] = None):
        import os

        if dense_specs is None:
            dense_specs = {"all-MiniLM-L6-v2": "all-MiniLM-L6-v2"}
            raw = os.getenv("RETRIEVAL_EXTRA_DENSE")
            if raw:
                try:
                    for item in json.loads(raw):
                        if item.get("name") and item.get("model"):
                            dense_specs[item["name"]] = item["model"]
                except (ValueError, AttributeError) as exc:  # noqa: BLE001
                    print("RETRIEVAL_EXTRA_DENSE ignored:", exc)
        if dense_models is None:
            dense_models = list(dense_specs)
        self.corpus = load_corpus(chunks_dir, graph_dir)
        self.chunks = self.corpus["chunks"]
        self._texts = [c.text for c in self.chunks]
        self._idx_to_lid = [c.lineage_id for c in self.chunks]
        self._by_lineage = {c.lineage_id: i
                            for i, c in enumerate(self.chunks)}
        self.sparse = SparseIndex(self._texts)

        from .dense import DenseIndex
        from .graph import GraphRetriever

        self.dense_specs = dense_specs
        self.dense_models = dense_models
        self._dense = {
            name: _Lazy(lambda n=name: DenseIndex(
                self._texts, model_name=dense_specs.get(n, n)))
            for name in self.dense_models
        }
        self._graph = _Lazy(lambda: GraphRetriever(self.corpus["graph"]))
        # lazy Neo4j-backed graph mode (P2). Built on first use only --
        # importing it connects to Neo4j / pulls neo4j_graphrag, so we
        # must not touch it for callers who never select the mode.
        self._neo4j_graph = _Lazy(self._build_neo4j_graph)

    # -- single methods (lineage_id ranked lists) ------------------------
    def search_sparse(self, query: str, k: int = 50) -> List[tuple]:
        return [(self._idx_to_lid[i], s)
                for i, s in self.sparse.search(query, k)]

    def search_dense(self, query: str, k: int = 50) -> dict:
        return {name: [(self._idx_to_lid[i], s)
                       for i, s in idx.get().search(query, k)]
                for name, idx in self._dense.items()}

    def search_graph(self, query: str, k: int = 50,
                     n_seeds: int = 10) -> list:
        """Return [(lineage_id, hop, [edge_kinds])] for the top seeds
        (hop=0, kinds=[]) plus their 1-2 hop graph neighbors. All
        entries are chunks in the retrieval corpus."""
        from ._corpus import article_node_for

        graph = self._graph.get()
        resolved = []   # (seed_lid, node)
        seen_nodes = set()
        for lid, _s in self.search_sparse(query, n_seeds):
            c = self.chunks[self._by_lineage[lid]]
            node = article_node_for(c, self.corpus["article_index"], graph)
            if node and node not in seen_nodes:
                seen_nodes.add(node)
                resolved.append((lid, node))
        out = [(lid, 0, []) for lid, _node in resolved]
        for lid, _score, hop, kinds in graph.search(sorted(seen_nodes),
                                                    max_hops=2):
            if lid in self._by_lineage:
                out.append((lid, hop, kinds))
        return out[:k]

    # -- public entry point -----------------------------------------------
    def retrieve(self, query: str, k: int = 10, mode: str = "hybrid"
                 ) -> List[RetrievedChunk]:
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}, got {mode!r}")
        if mode == "sparse":
            rank_lists = [("sparse", self.search_sparse(query, max(k, 5)))]
            fused = rrf_fuse(rank_lists)
            top = sorted(fused, key=lambda lid: (-fused[lid]["score"], lid))
            return self._from_top(top, fused, rank_lists, k)
        if mode == "dense":
            name, ranked = self.best_dense(query, max(k, 5))
            rank_lists = [(name, ranked)]
            fused = rrf_fuse(rank_lists)
            top = sorted(fused, key=lambda lid: (-fused[lid]["score"], lid))
            return self._from_top(top, fused, rank_lists, k,
                                  model_variant=name)
        if mode == "graph":
            return self._from_graph(query, k)
        if mode == "neo4j_graph":
            return self._from_neo4j_graph(query, k)
        if mode == "hybrid_graph":
            return self._hybrid_graph(query, k)
        return self._hybrid(query, k)

    def _build_neo4j_graph(self):
        """Lazy P2 retriever -- built on first use; touches Neo4j only then."""
        import sys

        src = str(Path(__file__).resolve().parent.parent)
        if src not in sys.path:
            sys.path.insert(0, src)
        from graphrag_n4j.retriever import Neo4jGraphRetriever
        return Neo4jGraphRetriever()

    def search_neo4j_graph(self, query: str, k: int = 50) -> list:
        """``[(lineage_id, hop, [edge_kinds])]`` over the Neo4j graph --
        hybrid vector seeds + bounded bidirectional expansion (P2).
        Same result contract as :meth:`search_graph`; the seeding
        strategy (vector vs sparse-BM25) and traversal scope (4 edge
        kinds, both directions) differ, so the two are directly
        comparable but *not* subsets of each other."""
        return self._neo4j_graph.get().search(query, k)

    # -- modes --------------------------------------------------------------
    def best_dense(self, query: str, k: int):
        results = self.search_dense(query, k)
        cands = [(name, ranked) for name, ranked in results.items()
                 if ranked]
        if not cands:
            return "dense", []
        return max(cands, key=lambda nr: nr[1][0][1])

    def _hybrid(self, query: str, k: int) -> List[RetrievedChunk]:
        rank_lists = [("sparse", self.search_sparse(query, max(k, 5)))]
        for name, ranked in self.search_dense(query, max(k, 5)).items():
            rank_lists.append((name, ranked))
        fused = rrf_fuse(rank_lists)
        top_lids = sorted(fused, key=lambda lid: (-fused[lid]["score"], lid))
        top_lids = top_lids[: max(k, 5)]
        top_set = set(top_lids)
        # graph boost: regulatory 1-2 hop neighbors of the top seeds
        neigh = [g for g in self.search_graph(query, 30)
                 if g[1] >= 1 and g[0] in top_set]
        for g in neigh:
            fused[g[0]]["score"] += GRAPH_BOOST * (1.0 if g[1] == 1 else 0.5)
        return self._from_top(top_lids, fused, rank_lists, k,
                              graph_edges=neigh)

    def _hybrid_graph(self, query: str, k: int) -> List[RetrievedChunk]:
        """RRF over the sparse, dense *and* graph channels.

        Unlike :meth:`_hybrid` -- which computes the top-k from sparse+dense
        and then only annotates (and cosmetically rescored) the survivors --
        here the 1-2 hop regulatory neighbours form a *third* ranked list fed
        into :func:`rrf_fuse`.  Consequences that make this structurally
        distinct from ``hybrid``:

        * a chunk reachable via CROSS_REFERENCES/AMENDS but *not* surfaced by
          either channel can enter the top-k (new-node admission);
        * a chunk appearing in more channels accumulates RRF credit, so the
          relative ordering of the fused set can shift (re-ranking).

        The neighbour list is the same ``search_graph`` set (ordered by hop
        weight, seeds excluded) used to *annotate* provenance, so the fused
        ranking and the reported ``graph_edge_type`` stay consistent.
        """
        from .graph import HOP_WEIGHT

        n = max(k, 5)
        rank_lists = [("sparse", self.search_sparse(query, n))]
        for name, ranked in self.search_dense(query, n).items():
            if ranked:
                rank_lists.append((name, ranked))
        # graph channel: 1-2 hop neighbours, ordered by hop weight (seeds out)
        graph_rows = [g for g in self.search_graph(query, max(3 * n, 30))
                      if g[1] >= 1]
        if graph_rows:
            rank_lists.append(
                ("graph", [(lid, HOP_WEIGHT.get(hop, 0.25))
                           for lid, hop, _kinds in graph_rows]))
        fused = rrf_fuse(rank_lists)
        top_lids = sorted(fused, key=lambda lid: (-fused[lid]["score"], lid))
        top_lids = top_lids[: max(k, 5)]
        top_set = set(top_lids)
        neigh = [g for g in graph_rows if g[0] in top_set]
        return self._from_top(top_lids, fused, rank_lists, k,
                              graph_edges=neigh)

    def _from_graph(self, query: str, k: int) -> List[RetrievedChunk]:
        """Graph mode = seeds + their 1-2 hop article neighbours.

        hop=0 is the seed's own containing article (the article node the
        sparse seed resolves to). hop>=1 are graph neighbours reached by
        CROSS_REFERENCES / AMENDS. Both are returned so the user sees the
        full regulatory context in one call."""
        return self._graph_render(query, self.search_graph(query, k * 3), k)

    def _from_neo4j_graph(self, query: str, k: int) -> List[RetrievedChunk]:
        """Neo4j graph mode (P2) = hybrid vector seeds + bounded 1-2 hop
        bidirectional expansion over all four edge kinds. Same rendering
        contract as :meth:`_from_graph`; seeding strategy and traversal
        scope differ, so the two are comparable but not nested."""
        return self._graph_render(query, self.search_neo4j_graph(query, k * 3), k)

    def _graph_render(self, query: str, ranked: list,
                      k: int) -> List[RetrievedChunk]:
        out: List[RetrievedChunk] = []
        for lid, hop, kinds in ranked[:k]:
            idx = self._by_lineage.get(lid)
            if idx is None:
                continue
            c = self.chunks[idx]
            if hop == 0:
                methods = ["graph:seed"]
                edge_str = "seed"
            else:
                methods = [f"graph:{kind}@{hop}hop" for kind in kinds]
                edge_str = f"{';'.join(kinds)}@{hop}hop"
            out.append(RetrievedChunk(
                text=c.text, lineage_id=lid, source_methods=methods,
                score=1.0 if hop <= 1 else 0.5,
                graph_edge_type=edge_str,
                doc_id=c.doc_id, node_type=c.node_type,
                extra={"graph": {"hop": hop, "edges": kinds, "boost": 0.0}}))
        return out[:k]

    def _from_top(self, top_lids: List[str], fused, rank_lists: List[tuple],
                  k: int, graph_edges: Optional[list] = None,
                  model_variant: Optional[str] = None
                  ) -> List[RetrievedChunk]:
        if isinstance(top_lids, tuple):
            top_lids = list(top_lids)
        selected = [lid for lid in top_lids if lid in fused][:k]
        if not selected:
            selected = sorted(fused, key=lambda lid: (-fused[lid]["score"], lid))[:k]
        edge_by_lid = {g[0]: (g[1], g[2]) for g in graph_edges or []}
        out: List[RetrievedChunk] = []
        for lid in selected:
            idx = self._by_lineage.get(lid)
            if idx is None:
                continue
            c = self.chunks[idx]
            methods = list(fused[lid]["methods"])
            extra = {}
            if lid in edge_by_lid:
                hop, kinds = edge_by_lid[lid]
                extra["graph"] = {"hop": hop, "edges": kinds,
                                 "boost": GRAPH_BOOST * (1.0 if hop == 1 else 0.5)}
            out.append(RetrievedChunk(
                text=c.text, lineage_id=lid, source_methods=methods,
                score=round(fused[lid]["score"], 6),
                graph_edge_type=(f"{';'.join(edge_by_lid[lid][1])}@"
                                 f"{edge_by_lid[lid][0]}hop"
                                 if lid in edge_by_lid else None),
                model_variant=model_variant, doc_id=c.doc_id,
                node_type=c.node_type, extra=extra))
        return out


_default: Optional[Retriever] = None
_default_lock = threading.Lock()


def default_retriever() -> Retriever:
    """The single shared Retriever used by :func:`retrieve`.

    Notebooks should build ``r = retrieval.default_retriever()`` so the local
    ``r`` and the public ``retrieve()`` entry point operate on the *same*
    instance (identical ``dense_models``, chunk order, etc.). Building a
    separate ``Retriever()`` risks the two diverging, which breaks
    cross-validations that compare ``retrieve()`` results against ``r``.
    """
    global _default
    with _default_lock:
        if _default is None:
            _default = Retriever()
        return _default


def retrieve(query: str, k: int = 10, mode: str = "hybrid"
             ) -> List[RetrievedChunk]:
    return default_retriever().retrieve(query, k=k, mode=mode)
