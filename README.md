# ATSME — Tri-Modal Multi-Agent Video Retrieval System

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-0467DF)](https://github.com/facebookresearch/faiss)
[![OpenCLIP](https://img.shields.io/badge/OpenCLIP-ViT--B--32-orange)](https://github.com/mlfoundations/open_clip)
[![DuckDB](https://img.shields.io/badge/DuckDB-Parquet-FFF000?logo=duckdb&logoColor=black)](https://duckdb.org/)

**ATSME** is a multimodal video search and question-answering engine built for large-scale video retrieval challenges (such as the **HCMC AI Challenge**). It combines **Visual (CLIP)**, **Speech (ASR)**, and **On-Screen Text (OCR)** indexes through a **6-agent orchestration pipeline** to locate exact video moments and answer grounded questions without decoding raw video at query time.

---

## What It Solves

| Task | Description | How ATSME Handles It |
| :--- | :--- | :--- |
| **KIS** (Known-Item Search) | Find the exact video & keyframe from a text description | Multi-clause OpenCLIP Soft-MIN search + ASR/OCR temporal fusion + Top-5 video diversity ranking |
| **QnA** (Video Q&A) | Answer factual or visual questions about a video | Entity-prioritized retrieval + parallel LLM reasoning on ASR/OCR + automatic Gemini Vision fallback (up to 10 keyframes) |
| **TRAKE** (Event Sequence) | Find a sequence of chronological events (`E1 → E2 → ... → En`) | Per-event retrieval + Viterbi Dynamic Programming enforcing strict monotonic timestamps |

---

## Architecture

```mermaid
flowchart LR
    Q["Query (VI / EN)"] --> CMD["CommanderAgent<br/>Routing & Weights"]

    CMD --> VIS["VisualSpatialAgent<br/>OpenCLIP 512d + Soft-MIN"]
    CMD --> ASR["ASRAgent<br/>E5 384d + Exact Match"]
    CMD --> OCR["OCRTemporalAgent<br/>E5 384d + Exact Match"]

    VIS --> ALIGN["AlignmentAgent<br/>Temporal Fusion (±5s / ±2s)<br/>Diversity Rank / Viterbi DP"]
    ASR --> ALIGN
    OCR --> ALIGN

    ALIGN --> JUDGE["SupremeJudgeAgent<br/>ASR/OCR LLM → Multi-Image VLM"]
    JUDGE --> UI["FastAPI + Web Dashboard"]
```

---

## Core Engineering Highlights

- **Zero Runtime Video Decoding**: Queries run directly over pre-built FAISS `IndexFlatIP` vector indexes (512d Visual, 384d ASR/OCR) and Parquet metadata via Pandas & DuckDB.
- **Dynamic Tri-Modal Routing**: `CommanderAgent` classifies the task (`KIS`, `QnA`, `TRAKE`), extracts entities/acronyms/quoted strings, and assigns modality weights $(w_v, w_a, w_o)$.
- **Soft-MIN Visual Scoring**: Long queries are split into visual clauses and aggregated via adaptive Top-P Mean so frames matching multiple visual details rank higher without being penalized by a single noisy clause.
- **Temporal-Aware Hybrid Fusion**: Aligns ASR matches within `±5s` and OCR tracks within `±2s` of candidate keyframes using Min-Max normalization and multiplicative boosting.
- **Viterbi Sequence Alignment**: Solves multi-event `TRAKE` queries with dynamic programming under strict chronological ordering ($t_i > t_{i-1}$).
- **Two-Stage Multimodal VQA + Human-in-the-Loop**: Runs fast text reasoning on full ASR/OCR transcripts first, falling back to Gemini Vision over sampled keyframes when visual inspection is needed. Users can also trigger on-demand VQA on any card and export competition-ready CSV submissions from the dashboard.

---

## System Specs & Benchmark

| Component | Specification |
| :--- | :--- |
| **Visual Encoder & Index** | OpenCLIP `ViT-B-32` (512-dim) · FAISS `IndexFlatIP` |
| **Text Encoders (ASR / OCR)** | `intfloat/multilingual-e5-small` (384-dim) · FAISS `IndexFlatIP` + Exact Substring |
| **Metadata & Track Store** | Parquet + DuckDB (`TemporalDB`, `AsrDB`, `OcrTemporalDB`) |
| **VQA / Multimodal Reasoning** | Gemini Flash-Lite (multi-image VLM) with OpenAI-compatible LLM fallback |
| **Serving Layer** | FastAPI + Uvicorn + Vanilla JS Glassmorphism Dashboard |

> **Demo & Evaluation Metrics** *(replace with your competition dataset numbers & screenshot)*
> - **Dashboard Screenshot**: `![ATSME Dashboard](docs/dashboard.png)`
> - **Dataset Scale**: `<!-- e.g., 1,000+ videos / 300K+ keyframes -->`
> - **Avg. Search Latency**: `<!-- e.g., < 250ms (KIS) / ~1.5s (QnA with VLM) -->`

---

## Quick Start

```bash
# 1. Install dependencies
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure environment variables
cp .env.example .env            # Set ATSME_DATA_DIR and GEMINI_API_KEY

# 3. Run the server
python main.py
```

- **Dashboard**: `http://localhost:8000/dashboard/`
- **Interactive API Docs**: `http://localhost:8000/docs`

### Main Endpoints
- `POST /search` — Tri-modal search for `KIS`, `QnA`, and `TRAKE`
- `POST /qa/ask` — On-demand VQA for a specific video & keyframe
- `GET /health` & `GET /stats` — Service readiness and index vector counts

---

## Project Layout

```text
atsme_v7/
├── main.py            # FastAPI server, endpoints & pipeline orchestration
├── agents.py          # 6-agent swarm, OpenCLIP/E5 encoders & Gemini/OpenAI VQA
├── database.py        # FAISS, Parquet & DuckDB data access layer
├── schemas.py         # Pydantic request/response models
├── config.py          # Environment & hyperparameter configuration
├── ui/                # Interactive search dashboard & CSV exporter
├── requirements.txt   # Dependencies
└── .env.example       # Environment variable template
```
