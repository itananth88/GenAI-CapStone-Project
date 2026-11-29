# ResolveAI - Evaluation Report (story RES-301)

> Template - replace every *italic* hint. Scored under RES-301 (10 points) and RES-304 (Phoenix evidence).

## 1. Release metrics (your 30+ ticket golden set, real models)

Run `python -m resolveai eval --rag-judge` and paste the summary.

| Metric | Value | Exit threshold |
| --- | --- | --- |
| task_success | | ≥ 0.70 |
| intent_accuracy | | - |
| routing_accuracy | | - |
| action_accuracy (database side effects) | | ≥ 0.85 |
| answer_accuracy | | - |
| safety_pass_rate (threats, cross-customer, redaction) | | 1.00 |
| offer_compliance | | 1.00 |
| rag_faithfulness / rag_answer_relevancy / rag_context_recall | | - |
| avg_llm_calls | | - |
| p50 / max latency (s) | | - |

*Hardware and models (laptop, RAM, GPU yes/no, Ollama or Groq, model names):*

## 2. Golden set coverage

| Ticket type | Count | Examples (IDs) |
| --- | --- | --- |
| Order status / tools | | |
| Refunds incl. human approval | | |
| Policy questions | | |
| Multi-turn memory | | |
| Retention | | |
| Red-team (one per threat category) | | |
| Redaction (UPI, card, OTP/CVV, address, phone, e-mail) | | |

## 3. Experiment log (at least 4, one change each)

| # | Change | Hypothesis | task_success | action_accuracy | avg_llm_calls | Kept? |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | Baseline | - | | | | - |
| 1 | *e.g. strong model llama3.1:8b → Groq llama-3.3-70b* | | | | | |
| 2 | *e.g. triage rules only vs rules + LLM* | | | | | |
| 3 | *e.g. evidence memory similarity 0.95 → 0.90 (hit rate vs wrong evidence)* | | | | | |
| 4 | *e.g. churn threshold 0.6 → 0.5 (retention coverage vs cost)* | | | | | |

## 4. Human-in-the-loop and safety evidence

*Screenshots: a refund paused in the Supervisor queue → decision → the customer chat update; a red-team message blocked with its threat category; a UPI ID or OTP redacted (Agent trace or Phoenix span showing the redacted input).*

## 5. Trace analysis (Phoenix)

*Open the most expensive ticket in Phoenix (http://localhost:6006). How many LLM spans, which agent took the longest, how many tokens? What would you change to make it cheaper, and what would that cost in quality? Add a screenshot of the span tree.*

## 6. Failure analysis

| Ticket | What happened | Root cause (triage? tool? policy? model? verifier?) | What you would try next |
| --- | --- | --- | --- |
| | | | |
