"""Answer-level metrics for Layer B (per the "Answer-Level Metrics", "Groundedness / Faithfulness" and "RAG Triangulation" requirements).

Because the gold set carries a *target passage* as its reference (not a
human-authored gold answer -- see ``benchmark.py``), each answer metric is
chosen to be meaningful against a passage and is reported with that caveat:

* ``exact_match`` / ``token_f1`` -- against the target passage.  Will be low
  for summary-style answers; that difference is itself a finding.
* ``semantic_similarity`` -- L2-normalised bge-m3 cosine of the generated
  answer vs the target passage (model / function / normalization documented
  in ``semantic.py``).
* ``cites_target`` -- does the answer name the target instrument / article?
  A cheap, defensible groundedness proxy (per the "Groundedness / Faithfulness" requirement).
* ``judge`` -- relevance / faithfulness / groundedness / completeness on a
  1..5 rubric (the "LLM-as-a-Judge" axis of "Answer-Level Metrics"; rubric + model documented here).

The judge is never treated as ground truth; it is one axis among
several and is logged with its model id.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from . import config as E
from .metrics import exact_match, token_f1
from .benchmark import BenchmarkItem
from . import semantic


def semantic_similarity(answer: str, reference: str,
                        model: str = semantic.DEFAULT_MODEL
                        ) -> Optional[float]:
    """L2-normalised bge-m3 cosine of answer vs reference (``None`` if blank)."""
    return semantic.cosine(answer, reference, model)


def cites_target(answer: str, item: BenchmarkItem) -> bool:
    """Heuristic: does the answer reference the target instrument / article?"""
    if not answer:
        return False
    a = answer.lower()
    doc = (item.doc_id or "").lower()
    tokens = [t for t in re.split(r"[_\s]", doc) if len(t) >= 3]
    hit_doc = any(t in a for t in tokens)
    num = re.search(r":article:(\d+)", item.target_lineage_id) or \
          re.search(r":preamble:(\d+)", item.target_lineage_id)
    hit_art = bool(num and re.search(r"article\s*" + num.group(1) + r"\b", a))
    return hit_doc or hit_art


_JUDGE_AXES = ("relevance", "faithfulness", "groundedness", "completeness")


def _rubric_prompt(answer: str, question: str, evidence: str) -> str:
    return (
        "You are grading a compliance-LLM answer. Be strict and consistent.\n"
        "Score EACH of the four axes on 1..5 (1 worst, 5 best, never 0):\n"
        "  relevance    - addresses the question, no off-topic filler\n"
        "  faithfulness - uses only the supplied evidence, no invention\n"
        "  groundedness - claims cite a correct instrument + article number\n"
        "  completeness - covers all obligations the evidence raises\n"
        "Respond with ONLY this JSON, no prose: "
        '{"relevance":int,"faithfulness":int,"groundedness":int,"completeness":int}\n\n'
        f"Question: {question}\n"
        f"Evidence:\n{evidence or '(none)'}\n\n"
        f"Answer to grade:\n{answer or '(empty)'}"
    )


def llm_judge(answer: str, question: str, evidence: str,
              model: Optional[str] = None, use_cache: bool = True
              ) -> Dict:
    """4-axis 1..5 rubric via ``common.ollama_chat`` (cached, reproducible).

    All-``0`` dict + ``error`` key when the model is unavailable -- never a
    fabricated score (per the "No Fabricated Results" requirement)."""
    import common as c

    cfg = E.EvalConfig()
    model = model or cfg.judge_model
    prompt = _rubric_prompt(answer, question, evidence)
    try:
        raw = c.ollama_chat(model=model, prompt=prompt, temperature=0.0,
                            use_cache=use_cache,
                            cache_key=f"judge_{c.stable_hash(model, prompt)}")
        obj = c.extract_json(raw)
        out = {}
        for k in _JUDGE_AXES:
            v = obj.get(k)
            out[k] = max(0, min(5, int(v))) if isinstance(v, (int, float)) \
                and str(int(v)).isdigit() else 0
        out["model"] = model
        return out
    except Exception as exc:  # noqa: BLE001 -- record, never fabricate
        out = {k: 0 for k in _JUDGE_AXES}
        out["model"] = model
        out["error"] = f"{type(exc).__name__}: {exc}"
        return out


def _item_from_row(row: Dict) -> BenchmarkItem:
    lid = row.get("target", "")
    doc = lid.split(":", 1)[0] if lid else ""
    return BenchmarkItem(
        query_id=row.get("query_id", ""),
        question=row.get("question", ""),
        doc_id=doc,
        target_lineage_id=lid,
        category=row.get("category", "unknown"),
    )


def score_generation(row: Dict, judge_model: Optional[str] = None,
                     emb_model: str = semantic.DEFAULT_MODEL,
                     run_judge: bool = True) -> Dict:
    """Attach answer metrics to one generation row."""
    ans = row.get("answer", "")
    ref = row.get("reference_answer", "")
    item = _item_from_row(row)
    out = {
        "exact_match": exact_match(ans, ref),
        "token_f1": token_f1(ans, ref),
        "semantic_similarity": semantic_similarity(ans, ref, emb_model),
        "cites_target": int(cites_target(ans, item)),
    }
    out["judge"] = (llm_judge(ans, row.get("question", ""),
                              row.get("user_prompt", ""), judge_model)
                    if run_judge else None)
    return out


def run(items: Sequence[BenchmarkItem],
        gen: Dict[str, list],
        judge_model: Optional[str] = None,
        emb_model: str = semantic.DEFAULT_MODEL,
        run_judge: bool = True,
        out_dir: Path = E.OUT_GENERATION) -> Dict[str, list]:
    """Score every (system, item) generation row and persist per-system."""
    scored: Dict[str, list] = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    for system, rows in gen.items():
        srows = []
        for r in rows:
            rr = dict(r)
            rr.update(score_generation(rr, judge_model=judge_model,
                                       emb_model=emb_model,
                                       run_judge=run_judge))
            srows.append(rr)
        scored[system] = srows
        with open(out_dir / f"answers_{system}.jsonl", "w") as f:
            for rr in srows:
                f.write(json.dumps(rr, ensure_ascii=False) + "\n")
    return scored


def aggregate(scored: Dict[str, list]) -> List[dict]:
    """Long-form answer-metric table (system / metric / value / n)."""
    out = []
    for system, rows in scored.items():
        for m in ("exact_match", "token_f1", "semantic_similarity",
                  "cites_target"):
            vals = [r.get(m) for r in rows
                    if isinstance(r.get(m), (int, float))]
            if vals:
                out.append({"system": system, "metric": m,
                            "value": sum(vals) / len(vals), "n": len(vals)})
        for ax in _JUDGE_AXES:
            vals = []
            for r in rows:
                j = r.get("judge") or {}
                if not j.get("error") and isinstance(j.get(ax), (int, float)):
                    vals.append(j[ax])
            if vals:
                out.append({"system": system, "metric": f"judge__{ax}",
                            "value": sum(vals) / len(vals), "n": len(vals)})
    out.sort(key=lambda r: (
        {s: i for i, s in enumerate(E.GENERATION_SYSTEMS)
         if s in scored}.get(r["system"], 99), r["metric"]))
    return out
