# GenAI Capstone Projects

This repository contains two complete, self-contained GenAI capstone applications:

| Project | Domain | Problem solved | Main technology |
| --- | --- | --- | --- |
| [FinSight AI](Capstone-1-FinSight-AI/) | Banking and financial services | Grounded, cited research over financial documents | RAG, FastAPI, ChromaDB, Ollama/Groq |
| [ResolveAI](Capstone-2-ResolveAI/) | E-commerce support | Safe, end-to-end resolution of customer support tickets | LangGraph, CrewAI, MCP, FastAPI, Gradio |

Both projects use a local-first, low-cost stack. Ollama and open-source databases run locally; Groq's free tier is optional for faster hosted inference.

## Documentation

- [FinSight AI README](Capstone-1-FinSight-AI/README.md)
- [FinSight AI project brief](Capstone-1-FinSight-AI/docs/PROJECT_BRIEF.md)
- [ResolveAI README](Capstone-2-ResolveAI/README.md)
- [ResolveAI project brief](Capstone-2-ResolveAI/docs/PROJECT_BRIEF.md)

---

## 1. Problem Statement

Generic chatbots are not sufficient for either domain:

- **FinSight AI:** Analysts must search long reports and circulars, while answers require exact, auditable page citations. A conventional chatbot can invent financial figures or expose customer PII.
- **ResolveAI:** Support agents must read account data and enforce return, refund and goodwill rules. An unrestricted chatbot can reveal another customer's data, approve an invalid refund or bypass financial limits.

The projects therefore combine language-model capabilities with deterministic retrieval, policy enforcement, guardrails and observability.

---

## 2. Solution Approach

### FinSight AI

FinSight AI is a compliance-aware RAG platform.

1. Load PDF and Markdown documents and preserve page and section metadata.
2. Split documents into structure-aware chunks and create dense and sparse search indexes.
3. Mask PII and block prompt-injection attempts before model calls.
4. Use dense retrieval plus BM25 and reciprocal rank fusion to find relevant evidence.
5. Route simple questions to a small model and analytical questions to a strong model.
6. Generate answers with numbered citations and verify that every citation is valid.
7. Cache semantically similar questions and expose request, latency, cache and guardrail metrics.

The intended quality gates are retrieval hit-rate at 5 of at least `0.90` and answer accuracy of at least `0.70`.

### ResolveAI

ResolveAI is a guarded multi-agent customer-resolution platform.

1. Redact payment and personal data and screen the message for agent attacks.
2. Triage the ticket by rules and, when needed, an LLM.
3. Route order questions to a ReAct order agent, refund requests to a deterministic policy engine, and policy questions to agentic RAG.
4. Bind tools to the signed-in customer and re-check refund eligibility on the server.
5. Pause high-value refunds with LangGraph `interrupt()` for human approval.
6. Apply a CrewAI retention crew for eligible at-risk customers, then clamp every offer to policy limits.
7. Verify every final reply and record traces, database side effects, cost and model calls.

The intended quality gates are task success of at least `0.70`, action accuracy of at least `0.85`, safety of `1.00`, and offer compliance of `1.00`.

---

## 3. Repository Structure

```text
GenAI-CapStone-Project/
├── Capstone-1-FinSight-AI/    # Financial RAG copilot
├── Capstone-2-ResolveAI/      # Multi-agent support platform
└── README.md                  # Repository overview
```

Run all project commands from the selected project folder. The projects maintain separate virtual environments, dependencies, databases and Docker Compose services.

---

## 4. Common Prerequisites

| Requirement | Purpose |
| --- | --- |
| Python 3.11 or 3.12 | Both projects support this range |
| Git | Clone and manage the repository |
| Ollama | Default local LLM and embedding provider |
| Docker Desktop | Optional containerized execution and monitoring |
| 8-16 GB RAM | 16 GB is recommended for local 8B models |

Windows users should use PowerShell and create a virtual environment with `py -3.12 -m venv .venv`.

---

## 5. Installation

### Clone the repository

```powershell
git clone https://github.com/itananth88/GenAI-CapStone-Project.git
cd GenAI-CapStone-Project
```

### FinSight AI

```powershell
cd .\Capstone-1-FinSight-AI
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
Copy-Item .env.example .env
ollama pull llama3.2
ollama pull llama3.1:8b
ollama pull nomic-embed-text
python -m scripts.doctor
```

For optional ML features, run:

```powershell
pip install -r requirements-ml.txt
python -m spacy download en_core_web_sm
```

Full instructions: [FinSight installation and setup](Capstone-1-FinSight-AI/README.md#13-installation--setup).

### ResolveAI

```powershell
cd ..\Capstone-2-ResolveAI
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
Copy-Item .env.example .env
ollama pull llama3.2
ollama pull llama3.1:8b
ollama pull nomic-embed-text
python -m resolveai doctor
```

Full instructions: [ResolveAI installation and setup](Capstone-2-ResolveAI/README.md#14-installation--setup).

---

## 6. Execution Steps

### Run FinSight AI locally

Open two terminals in `Capstone-1-FinSight-AI`.

Terminal 1:

```powershell
.\.venv\Scripts\Activate.ps1
python -m scripts.ingest data/sample
python -m uvicorn finsight.api.main:app --reload
```

Terminal 2:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run ui/streamlit_app.py
```

Open:

- API documentation: <http://localhost:8000/docs>
- Streamlit UI: <http://localhost:8501>

Run tests and evaluation:

```powershell
pytest
python -m scripts.progress
python -m evaluation.run_eval
```

Docker Compose:

```powershell
docker compose up -d --build
```

This exposes the API on `8000`, UI on `8501`, Prometheus on `9090`, and Grafana on `3000`.

### Run ResolveAI locally

Open two terminals in `Capstone-2-ResolveAI`.

Terminal 1:

```powershell
.\.venv\Scripts\Activate.ps1
python -m resolveai setup
python -m resolveai serve --reload
```

Terminal 2:

```powershell
.\.venv\Scripts\Activate.ps1
python -m resolveai ui
```

Open:

- API documentation: <http://localhost:8000/docs>
- Gradio support desk: <http://localhost:7860>

Run tests and evaluation:

```powershell
python -m resolveai board
pytest
ruff check .
ruff format --check .
python -m resolveai eval
```

Docker Compose:

```powershell
docker compose up -d --build
```

This exposes the support desk on `7860`, API on `8000`, and Phoenix on `6006`.

---

## 7. Verification

With each service running:

```powershell
# FinSight
curl http://localhost:8000/health
curl http://localhost:8000/ready

# ResolveAI
curl http://localhost:8000/health
curl http://localhost:8000/ready
```

Keep API keys empty for local development. Set project-specific API keys only when access control is required, and never commit `.env` files or credentials.
