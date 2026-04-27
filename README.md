# RAG Pipeline with Evaluation Framework

A production-grade Retrieval-Augmented Generation system with hybrid retrieval,
reranking, and a full RAGAS-based evaluation harness.

## Stack
- FastAPI · LangChain · FAISS · sentence-transformers
- RAGAS evaluation · Prometheus · Docker

## Quickstart
```bash
cp .env.example .env        # add your API keys
pip install -r requirements.txt
uvicorn api.main:app --reload
```

## Project Structure
- `ingestion/` — document loading, chunking, preprocessing
- `retrieval/` — dense, sparse, hybrid retrieval + reranking
- `generation/` — LLM chain, prompt templates
- `evaluation/` — RAGAS metrics, eval runner, CI gate
- `api/` — FastAPI endpoints
- `observability/` — Prometheus metrics, structured logging