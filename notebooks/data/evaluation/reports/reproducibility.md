# Reproducibility report

- **generated (UTC)**: 2026-08-29T22:21:55.347245Z
- **python**: 3.11.9
- **platform**: Linux-6.6.87.2-microsoft-standard-WSL2-x86_64-with-glibc2.39
- **git commit**: b684a34d27803470453225a7ceba671d90b7ed6c
- **branch**: feat/rag-ingestion-pipeline | dirty: True

## Models

| role | value |
|---|---|
| generator_llm | qwen3.8:27b |
| judge_llm | qwen3.8:27b |
| embedding_graphrag | bge-m3 |
| semantic_similarity_embedding | BAAI/bge-m3 |
| dense_base | all-MiniLM-L6-v2 |
| dense_finetuned | notebooks/data/retrieval/finetuned_stage1/adapter<br>notebooks/data/retrieval/finetuned_stage2/adapter |
| scenario_protocol | {'drafters': ['gemma3:27b', 'mistral-small3.1:24b'], 'adjudicator': 'qwen3.8:27b', 'escalator': 'nemotron-3-nano:30b'} |

## Generation

- temperature 0.0 | max_tokens 2048 | context-window 5

## Retrieval

- k-set [1, 3, 5, 10, 20] | retrieve-k 50
- fusion: RRF (src/retrieval/fusion.py) + graph boost (GRAPH_BOOST) for hybrid
- reranking: not implemented (reported as N/A, per Reranking Evaluation)

## Statistics

- bootstrap n=2000 | ci=0.95 | seed=2024
- paired test: paired Wilcoxon signed-rank (scipy) + paired bootstrap CI on per-query metric differences

## Metric set

retrieval: recall, precision, hit, mrr, ndcg
answer: EM, token-F1, semantic-sim (bge-m3 cosine, L2), cites_target, LLM-judge (relevance/faithfulness/groundedness/completeness 1..5)

## Packages

| package | version |
|---|---|
| sentence-transformers | 4.1.0 |
| neo4j | 6.2.0 |
| neo4j-graphrag | 1.19.0 |
| peft | 0.20.0 |
| scipy | 1.17.1 |
| numpy | 2.4.4 |
| pandas | 3.0.3 |
| matplotlib | 3.10.9 |
| sentence_transformers | 4.1.0 |
| ollama | 0.6.2 |
| transformers | 4.57.6 |

## Benchmark
- n=60 | categories: {'article': 58, 'term': 2}
- docs: 16
- leakage: 49 targets are LoRA training positives (see leakage_checks.json)
