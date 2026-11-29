# GenAI Capstone Projects

Hands-on capstone projects for the GenAI programme. Each folder is a complete, self-contained project with its own README, project brief, acceptance tests and CI. The core logic is left as TODOs for you to build.

| # | Capstone | Domain | Curriculum stage |
| --- | --- | --- | --- |
| 1 | [**FinSight AI** - Compliance-Aware Financial Research Copilot](Capstone-1-FinSight-AI/) | BFSI (banking, NBFC, regulatory) | After Module 6 - LLM Application Development |
| 2 | [**ResolveAI** - Autonomous Multi-Agent Customer Resolution Platform](Capstone-2-ResolveAI/) | E-commerce | After Module 7 - Agentic AI & LLMOps |

## Capstone 1 - FinSight AI

Hybrid RAG over annual reports, results and regulatory circulars with page-level citations, PII and prompt-injection guardrails, conversation memory, semantic caching, small/strong model routing, an evaluation quality gate and full LLMOps (Docker, Kubernetes, Prometheus, Grafana). 100% free and open-source stack (Ollama, ChromaDB, FastAPI, Streamlit).

Start here: [`Capstone-1-FinSight-AI/docs/PROJECT_BRIEF.md`](Capstone-1-FinSight-AI/docs/PROJECT_BRIEF.md)

## Capstone 2 - ResolveAI

LangGraph supervisor with order, refund, knowledge and retention agents, human-in-the-loop refund approval, agent-threat screening, MCP tool server, Gradio support desk, OpenTelemetry tracing to Arize Phoenix and a Helm chart. Delivered as a 3-sprint product backlog with 14 stories and 125 acceptance tests. 100% free stack.

Start here: [`Capstone-2-ResolveAI/docs/PROJECT_BRIEF.md`](Capstone-2-ResolveAI/docs/PROJECT_BRIEF.md)

## Getting started

```bash
git clone https://github.com/Skillfyme-R/GenAI-CapStone-Project.git
cd GenAI-CapStone-Project/Capstone-2-ResolveAI     # or Capstone-1-FinSight-AI
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest          # tests fail until you implement the TODOs - make them pass
```

Work in your own copy of this repository. CI for each capstone lives in [`.github/workflows/`](.github/workflows/) and runs only when that capstone's folder changes.
