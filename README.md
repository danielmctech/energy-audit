# EU Energy Regulatory Corpus - Hybrid Sparse-Dense-Graph RAG

A six-notebook pipeline that ingests a 25-document EU energy-regulatory corpus
(EU electricity Regulation/Directive, REMIT/ACER GDPR, NIS2, ENTSO-E, national
TSO/DSO rules), builds a lineage-traceable chunk corpus and a regulatory
knowledge graph, and exposes a hybrid retrieval layer - retrieval only, no
generation.

---

## Architecture

```
  PDF corpus (25 docs)
        │
  01 corpus audit ────► document inventory, section/article statistics
        │
  02 parser eval ─────► layout fidelity of PDF→markdown vs ground truth
        │               (LLM structure extraction: qwen3.8:27b / deepseek-r1:32b)
  03a structure maps ─► articles, definitions, obligations
        │
  03b AST chunks ─────► 3,640 chunks with lineage IDs (doc:article:N / doc:sentence:span)
        │
  04 graph ────────────► 2,049 nodes / 4,139 edges
        │                (CROSS_REFERENCES, AMENDS, DEFINED_IN, APPLIES_TO)
  05 retrieval layer ──► retrieve(query, k, mode)
                          mode ∈ sparse | dense | graph | hybrid | hybrid_graph
```

The retrieval layer (`src/retrieval/`) combines three methods and a fusion:

| method | engine |
|---|---|
| `sparse` | Okapi BM25 over a regex-normalised token stream (`rank_bm25`) |
| `dense` | `all-MiniLM-L6-v2` embeddings + FAISS cosine (L2-normalised vectors, `IndexFlatIP`) |
| `graph` | 1–2 hop expansion of seed articles over `CROSS_REFERENCES` / `AMENDS` edges |
| `hybrid` | Reciprocal-Rank Fusion (k=60) over sparse+dense, plus a boost when a top hit is a 1–2 hop graph neighbour |
| `hybrid_graph` | RRF (k=60) over sparse + dense + a 1–2 hop graph-neighbour list, so graph-sourced chunks enter the top-k and reorder the set |

Every `RetrievedChunk` carries `lineage_id`, `source_methods`, graph-edge
provenance, and (in hybrid) a per-method RRF contribution, so any result can be
traced back to a specific chunk, article, and the retrieval methods that
surfaced it.

---

## Regulatory coverage

| Source | Scope |
|---|---|
| EU Electricity Regulation 2019/943 | Market access, capacity allocation |
| EU Electricity Directive 2019/944 | Prosumer rights, non-discrimination |
| REMIT / REMIT II (1227/2011, 2024) | Market manipulation, insider trading |
| ACER operational guidance | REMIT transaction reporting fields |
| GDPR Article 25 | Data protection by design, metering data |
| ePrivacy Directive | Smart meter data handling |
| NIS2 Directive 2022/2555 | Cybersecurity for critical energy infrastructure |
| ENTSO-E network codes | Settlement periods, balancing methodology |
| National TSO/DSO rules | Jurisdiction-specific transpositions (ES, DE, FR…) |

---

## Hardware requirements

| Component | Minimum | Recommended |
|---|---|---|
| GPU | 24 GB VRAM | 32 GB VRAM (RTX 5090) |
| RAM | 32 GB | 64 GB |
| Storage | 60 GB free | 100 GB SSD |
| CUDA | 12.x | 13.x |
| OS | Ubuntu 22.04 | Ubuntu 24.04 / WSL2 |

---

## Prerequisites

- [Ollama](https://ollama.com) >= 0.23.0 installed and running
- [pyenv](https://github.com/pyenv/pyenv) installed (see setup below)
- Python 3.11.9 via pyenv
- Git with SSH key configured for GitHub
- Models pulled in Ollama (see step 4 below)

---

## Quick start

### 1. Clone the repository

```bash
git clone git@github.com:YOUR_USERNAME/energy-audit.git
cd energy-audit
```

### 2. Install Python via pyenv

```bash
pyenv install 3.11.9
pyenv local 3.11.9       # creates .python-version automatically
```

### 3. Create and activate the virtual environment

```bash
pyenv virtualenv 3.11.9 energy-audit
pyenv local energy-audit
python --version          # should return Python 3.11.9
```

### 4. Pull the Ollama models used by the pipeline

Notebooks 02/03a call Ollama for LLM structure extraction (cached, so each
document is only extracted once):

```bash
ollama pull qwen3.8:27b          # default reasoner
ollama pull deepseek-r1:32b      # baseline reasoner (A/B eval)
ollama ps                        # verify both load on GPU
```

No vector DB or embeddings model needs to be pulled manually: `05` builds its
dense index locally - `sentence-transformers` downloads `all-MiniLM-L6-v2` on
first run, `faiss-cpu` is a pure CPU library, and `rank_bm25` is pure Python.

### 5. Install Python dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 6. Register the Jupyter kernel

```bash
python -m ipykernel install --user \
  --name energy-audit \
  --display-name "Energy Audit (Python 3.11)"
```

### 7. Configure environment variables

```bash
cp .env.example .env
# Edit .env - point OLLAMA_BASE_URL / ENERGY_AUDIT_REASONER at your setup
```

### 8. Open in VS Code

```bash
code .
# Select WSL: Ubuntu in bottom-left if on WSL2
# Select kernel: Energy Audit (Python 3.11) in any notebook
```

### 9. Install all extensions in VS Code

```bash
# Install jq if not already present
sudo apt install -y jq

# Parse and install
jq -r '.recommendations[]' ~/energy-audit/.vscode/extensions.json | \
  xargs -I {} code --install-extension {}

# Verify all were installed correctly
code --list-extensions | sort
```

### 10. Run the pipeline notebooks in order

| Notebook | Purpose |
|---|---|
| `notebooks/01_corpus_audit.ipynb` | Corpus audit - document inventory, section/article stats |
| `notebooks/02_parser_eval.ipynb` | Parser evaluation - layout fidelity against ground truth |
| `notebooks/03a_Structure_Maps.ipynb` | Regulatory structure maps (articles, definitions, obligations) |
| `notebooks/03b_AST_Chunks.ipynb` | AST chunk corpus with lineage IDs (3,640 chunks, 25 docs) |
| `notebooks/04_Graph_Construction.ipynb` | Knowledge graph: 2,049 nodes, 4,139 edges (CROSS_REFERENCES / AMENDS / DEFINED_IN) |
| `notebooks/05_Retrieval_Layer.ipynb` | Hybrid Sparse-Dense-Graph RAG + 4-mode ablation |

### Per-notebook guides

Each notebook has a short guide in [`docs/notebooks/`](docs/notebooks/README.md) -
what it does, its inputs/outputs, where the logic lives in `src/`, and its
importance to the thesis (ranked from prerequisite → contribution). Read the
[README](docs/notebooks/README.md) for the importance table and the
`lineage_id` contract that ties the pipeline together.

### RAG retrieval layer

Retrieval entry point (`src/retrieval/`, retrieval-only, no generation):

```python
from retrieval import retrieve
results = retrieve("Who must publish inside information under REMIT?", k=10, mode="hybrid")
```

Four modes: `sparse` (BM25), `dense` (MiniLM + FAISS), `graph` (1–2 hop over
CROSS_REFERENCES/AMENDS edges), and `hybrid` (Reciprocal-Rank Fusion with a
graph-neighbour boost). Every `RetrievedChunk` carries `lineage_id`,
`source_methods`, and graph-edge provenance.

Ablation (40 gold queries, recall@K, `notebooks/data/retrieval/`):

| mode | R@3 | R@5 | R@10 | R@20 |
|---|---|---|---|---|
| sparse  | 0.825 | 0.90  | 0.925 | 0.95  |
| dense   | 0.70  | 0.775 | 0.80  | 0.925 |
| graph   | 0.85  | 0.90  | 0.925 | 0.925 |
| **hybrid** | **0.875** | **0.925** | **0.95** | **0.975** |

A two-stage LoRA fine-tune (`fine_tune.py`, `finetuned_stage1` /
`finetuned_stage2` adapters under `notebooks/data/retrieval/`) is available as
an additional dense variant via the `RETRIEVAL_EXTRA_DENSE` env hook; on the
current gold set the base MiniLM still leads at R@3/R@5 (see
`encoder_ablation.csv`), so hybrid defaults to the base encoder.

---

## Project structure

```
energy-audit/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── .python-version                # pyenv (3.11)
├── data/raw|processed/            # 01-03b intermediates
├── outputs/                       # 01 artifacts (corpus_audit.json, corpus_metadata.json)
├── notebooks/
│   ├── 01_corpus_normalisation_and_Metadata_Audit.ipynb
│   ├── 02_Parser_Evaluation.ipynb
│   ├── 03a_Structure_Extraction.ipynb
│   ├── 03b_AST_Construction.ipynb
│   ├── 04_Graph_Construction.ipynb
│   ├── 05_Retrieval_Layer.ipynb
│   ├── 06_GraphRAG_Query_API.ipynb
│   ├── 07_Graph_Exploration.ipynb
│   ├── 08_Evaluation_Framework.ipynb
│   └── data/                      # artifacts (gitignored)
│       ├── llm_cache/        prompt-level cache (model, text-hash) for 02/03a
│       ├── ground_truth/     ground_truth_allDocs_v2.json
│       ├── structure_maps/   03a per-doc structure maps
│       ├── ast/              03b chunks_{doc}.json (3,640 chunks)
│       ├── graph/            04 nodes.jsonl, edges.jsonl, graph_summary.csv
│       └── retrieval/        05 pairs_stage1.jsonl, finetuned_stage{1,2}/adapter,
│                             retrieval_summary.csv, encoder_ablation.csv
└── src/
    ├── common.py                  # config + path resolution (c.ROOT, c.NOTEBOOKS_DATA)
    ├── neo4j_config.py            # Neo4j + GraphRAG client factory (env-driven)
    ├── parsing/                   # 02 PDF parsing + ground-truth layer
    │   ├── parsers.py             # PDF→markdown backends (pymupdf/docling/unstructured)
    │   ├── llm_extractor.py       # LLM structure extraction via Ollama (cached)
    │   └── ground_truth.py        # 02/03a GT extraction (heuristic + LLM review)
    ├── structure/                 # 03a → 04 deterministic corpus → AST → graph pipeline
    │   ├── structure_maps.py      # 03a articles / definitions / obligations
    │   ├── ast_builder.py         # 03b chunking + lineage IDs
    │   └── graph_builder.py       # 04 CROSS_REFERENCES / AMENDS / DEFINED_IN edges
    ├── bootstrap_manifest.py      # rebuild outputs/corpus_metadata.json
    ├── retrieval/                 # hybrid sparse-dense-graph RAG (05)
    │   ├── __init__.py            # Retriever + retrieve(query, k, mode)
    │   ├── _corpus.py             # chunk/graph loading, tokenizer
    │   ├── sparse.py              # BM25
    │   ├── dense.py               # MiniLM + FAISS cosine
    │   ├── graph.py               # 1–2 hop neighbour expansion
    │   ├── fusion.py              # RRF k=60 + graph boost
    │   ├── pair_builder.py        # LoRA training pairs
    │   └── fine_tune.py           # 2-stage LoRA (MNRL loss)
    ├── graphrag_n4j/              # Neo4j-backed GraphRAG (ingestion + query API, 06)
    └── evaluation/                # 08 thesis evaluation framework (spec §1–§43)
```

---

## Environment variables

Copy `.env.example` to `.env` and edit as needed:

```
# Paths (optional - defaults to the repo root this script was started from)
# ENERGY_AUDIT_ROOT=/path/to/energy-audit

# Ollama (used by 02/03a LLM structure extraction)
OLLAMA_BASE_URL=http://localhost:11434
ENERGY_AUDIT_REASONER=qwen3.8:27b          # default reasoner

# RAG / dense
RETRIEVAL_EXTRA_DENSE=                      # optional: JSON list of extra dense variants
                                            #   [{"name":"finetuned_stage1","model":"notebooks/data/retrieval/finetuned_stage1/adapter"},
                                            #    {"name":"finetuned_stage2","model":"notebooks/data/retrieval/finetuned_stage2/adapter"}]
```



## License

MIT License - see `LICENSE` for details.
