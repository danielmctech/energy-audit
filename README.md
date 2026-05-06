# Energy Market Smart Contract Governance Auditor

AI-powered pre-deployment auditor for Ethereum smart contracts operating in the
European energy market. Uses a local LLM to verify regulatory compliance across
EU energy law, REMIT/ACER rules, GDPR, NIS2, and national TSO/DSO frameworks
before any contract is deployed on-chain.

---

## Architecture

The pipeline runs in two stages:

**Stage 1 — LLM pre-deployment auditor**
A local LLM (Qwen2.5-Coder-32B) acts as a semantic bridge between Solidity/Vyper
source code and regulatory requirements. A RAG layer retrieves relevant policy
chunks from a vector store (ChromaDB) built over the EU regulatory corpus. The
auditor returns a structured JSON report of compliance findings per contract.

**Stage 2 — Compliance agent loop**
A LangChain agent orchestrates an iterative fix cycle: it submits a contract to
the Stage 1 auditor, receives violations with fix hints, calls a code-fixer tool
to patch each violation, and re-audits until all HIGH/MEDIUM findings are resolved
or the maximum iteration limit is reached. Output is the fixed contract plus a
full diff changelog traceable to the specific regulation that triggered each change.

```
Smart contract (Solidity)
        │
        ▼
┌───────────────────┐     ┌──────────────────────┐
│  Agent            │────▶│  LLM Auditor          │
│  (LangChain loop) │◀────│  Qwen2.5-Coder-32B    │
└───────────────────┘     │  + DeepSeek-R1-32B    │
        │                 │  + ChromaDB RAG        │
        ▼                 └──────────────────────┘
  Fixed contract
  + compliance report
  + diff changelog
```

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

### 4. Pull the required Ollama models

```bash
ollama pull qwen2.5-coder:32b    # primary  — code auditor + fixer (~20 GB)
ollama pull deepseek-r1:32b      # secondary — compliance reasoning (~20 GB)
```

Create the auditor persona:

```bash
ollama create energy-auditor -f ollama/energy-auditor.Modelfile
```

Verify both models are loaded on GPU:

```bash
ollama run qwen2.5-coder:32b    # type /bye to exit, model stays resident
ollama ps                        # should show 97-100% GPU
```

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
# Edit .env — set OLLAMA_BASE_URL and CHROMA_PERSIST_DIR if needed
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
| `notebooks/01_rag_ingestion.ipynb` | Chunk and embed regulatory corpus into ChromaDB |
| `notebooks/02_retrieval_test.ipynb` | Validate RAG retrieval quality |
| `notebooks/03_auditor_test.ipynb` | Test Stage 1 auditor on sample contracts |
| `notebooks/04_agent_loop.ipynb` | Run full Stage 2 agent loop end-to-end |

---

## Project structure

```
energy-audit/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── .python-version              # pyenv auto-activation (3.11.9)
├── ollama/
│   └── energy-auditor.Modelfile
├── notebooks/
│   ├── 01_rag_ingestion.ipynb
│   ├── 02_retrieval_test.ipynb
│   ├── 03_auditor_test.ipynb
│   └── 04_agent_loop.ipynb
├── src/
│   ├── auditor.py               # Stage 1 — LLM auditor client
│   ├── agent.py                 # Stage 2 — compliance agent loop
│   ├── rag.py                   # RAG retrieval pipeline
│   ├── parser.py                # Solidity AST parser utilities
│   └── report.py                # Audit report formatter
├── data/
│   └── regulations/             # Place regulatory PDF/TXT corpus here
├── contracts/
│   └── examples/                # Sample Solidity contracts for testing
└── outputs/
    └── reports/                 # Generated audit reports (gitignored)
```

---

## Environment variables

Copy `.env.example` to `.env` and edit as needed:

```
OLLAMA_BASE_URL=http://localhost:11434/v1
OLLAMA_AUDITOR_MODEL=energy-auditor
OLLAMA_FIXER_MODEL=qwen2.5-coder:32b
OLLAMA_REASONING_MODEL=deepseek-r1:32b
CHROMA_PERSIST_DIR=./data/chromadb
CHROMA_COLLECTION=eu_energy_regulations
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
MAX_AGENT_ITERATIONS=5
AUDIT_SEVERITY_THRESHOLD=MEDIUM
LOG_LEVEL=INFO
```

---

## License

MIT License — see `LICENSE` for details.
