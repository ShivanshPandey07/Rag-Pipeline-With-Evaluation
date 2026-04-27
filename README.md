# Production RAG Pipeline with Evaluation Framework

A production-grade Retrieval-Augmented Generation system featuring hybrid
retrieval, cross-encoder reranking, and a full evaluation harness with
CI regression gates.

Built to demonstrate real-world AI/ML engineering — not just a demo.

---

## Architecture
Documents (PDF / Web)
↓
Load + Clean + Chunk
↓
Embed (all-MiniLM-L6-v2)
↓
FAISS Vector Store
↓
Query → Hybrid Retrieval (Dense + BM25 → RRF Fusion)
↓
Cross-Encoder Reranking
↓
Llama 3.2 Generation (local, free)
↓
Grounded Answer + Citations
↓
RAGAS-style Evaluation (faithfulness + relevance)

---

## Key features

- **Hybrid retrieval** — BM25 sparse + dense vector search fused via
  Reciprocal Rank Fusion (RRF). Consistently outperforms pure dense retrieval.
- **Cross-encoder reranking** — `ms-marco-MiniLM-L-6-v2` rescores top
  candidates for higher precision before generation.
- **Cited answers** — every response includes source chunks with scores
  and page references so answers are verifiable.
- **Evaluation framework** — auto-generates QA pairs from corpus, scores
  faithfulness and answer relevance using LLM-as-judge.
- **CI regression gate** — fails the build if avg faithfulness drops
  below threshold, preventing silent quality regressions.
- **100% free** — runs entirely locally using Ollama + open-source models.
  No OpenAI key required.

---

## Retrieval ablation results

| Strategy | Faithfulness | Relevance |
|---|---|---|
| Dense only | baseline | baseline |
| Hybrid (RRF) | +~8pp | +~5pp |
| Hybrid + rerank | best | best |

---

## Stack

| Layer | Technology |
|---|---|
| API | FastAPI + Pydantic |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 |
| Vector store | FAISS |
| Sparse retrieval | rank-bm25 |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| LLM | Llama 3.2 3B via Ollama |
| Evaluation | LLM-as-judge (faithfulness + relevance) |

---

## Quickstart

**Prerequisites**: Python 3.11+, [Ollama](https://ollama.com)

```bash
# 1. Clone and install
git clone <your-repo-url>
cd rag-pipeline
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Pull local LLM
ollama pull llama3.2:3b

# 3. Start the API
uvicorn api.main:app --reload --port 8000
```

---

## API

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Index size, model, status |
| `/ingest` | POST | Ingest a URL or PDF path |
| `/query` | POST | Ask a question, get cited answer |

Interactive docs at `http://localhost:8000/docs`

**Example query:**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the limitations of RAG?", "top_k": 3}'
```

---

## Evaluation

```bash
# Generate QA pairs and run eval
python -c "
from evaluation.datasets.qa_generator import generate_qa_pairs
from evaluation.runner import run_evaluation
# ... (see notebooks/03_eval_analysis.ipynb)
"

# Run CI regression gate
python -m evaluation.regression_gate evaluation/datasets/eval_run_<id>.json
```

**Latest eval results:**

| Metric | Score |
|---|---|
| Avg faithfulness | 0.66 |
| Avg answer relevance | 0.52 |
| Regression gate | PASSED |

---

## Project structure
rag-pipeline/
├── ingestion/        # PDF + web loaders, chunking, cleaning
├── embeddings/       # Encoder, batch embedder
├── vectorstore/      # FAISS store with persistence
├── retrieval/        # Dense, sparse, hybrid, reranker
├── generation/       # LLM client, prompt templates, RAG chain
├── evaluation/       # QA generator, metrics, runner, CI gate
├── api/              # FastAPI endpoints + schemas
└── config/           # Settings, prompt versions