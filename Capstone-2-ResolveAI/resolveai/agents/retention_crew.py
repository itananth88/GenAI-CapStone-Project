"""Retention crew (CrewAI, Module 7 Class 7): two role-specialised agents collaborate on one offer.

  Customer Insight Analyst  ->  Retention Offer Designer  (sequential process)

The crew proposes; code disposes: the discount is always clamped to the tier maximum by the policy
engine, so no LLM output can ever exceed policy.
"""

from __future__ import annotations

import json
import os
import re
from typing import Protocol

from resolveai.agents import prompts as P
from resolveai.tools import policy_engine as pe


class RetentionPlanner(Protocol):
    def propose(self, profile: dict, case: str) -> dict: ...


def _parse_offer(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            data = json.loads(m.group(0))
            return {
                "discount_pct": float(data.get("discount_pct", 0)),
                "message": str(data.get("message", "")),
                "rationale": str(data.get("rationale", "")),
            }
        except (ValueError, TypeError):
            pass
    pct = re.search(r"(\d{1,3})\s?%", text)
    return {"discount_pct": float(pct.group(1)) if pct else 0.0, "message": text.strip()[:300], "rationale": ""}


def _skip_crewai_first_run_prompt() -> None:
    """CrewAI asks an interactive 'view your execution traces? [y/N] (20s)' question on a user's first run.
    In an API server that blocks the request (and in a container it happens on every fresh start).
    Recording the first run as done - without consent - disables the prompt; nothing is sent anywhere."""
    try:
        from crewai.events.listeners.tracing.utils import mark_first_execution_done

        mark_first_execution_done(user_consented=False)
    except Exception:
        pass


class CrewAIRetention:
    """Real CrewAI crew backed by the same free models (Ollama or Groq via LiteLLM)."""

    def __init__(self, settings):
        os.environ.setdefault("CREWAI_TELEMETRY_OPT_OUT", "true")
        os.environ.setdefault("OTEL_SDK_DISABLED", "true")
        os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
        self.s = settings
        _skip_crewai_first_run_prompt()

    def _llm(self):
        from crewai import LLM

        if self.s.small_provider == "groq":
            return LLM(model=f"groq/{self.s.small_model}", api_key=self.s.groq_api_key, temperature=0)
        return LLM(model=f"ollama/{self.s.small_model}", base_url=self.s.ollama_url, temperature=0)

    def propose(self, profile: dict, case: str) -> dict:
        """[RES-204] TODO - Build and run a CrewAI crew (Module 7 Class 7) and return _parse_offer(str(result)).

        - llm = self._llm()
        - Agent 1: P.RETENTION_ANALYST (role, goal, backstory); Agent 2: P.RETENTION_DESIGNER.
          allow_delegation=False, max_iter=2, verbose=False.
        - Task 1 (analyst): explain in 2 sentences why the customer may leave, from the profile JSON + case.
        - Task 2 (designer, context=[task 1]): ONE discount not above profile["max_discount_pct"]; return ONLY JSON
          {"discount_pct": n, "message": "...", "rationale": "..."}.
        - Crew(agents, tasks, process=Process.sequential).kickoff()
        """
        from crewai import Agent, Crew, Process, Task

        llm = self._llm()
        analyst = Agent(
            role="Customer Insight Analyst",
            goal="Explain why this customer may leave.",
            backstory=P.RETENTION_ANALYST,
            llm=llm,
            allow_delegation=False,
            max_iter=2,
            verbose=False,
        )
        designer = Agent(
            role="Retention Offer Designer",
            goal="Design one policy-compliant goodwill offer.",
            backstory=P.RETENTION_DESIGNER,
            llm=llm,
            allow_delegation=False,
            max_iter=2,
            verbose=False,
        )
        analyst_task = Task(
            description=(
                f"Explain in 2 sentences why this customer may leave. Profile: {json.dumps(profile, default=str)}. Case: {case}"
            ),
            agent=analyst,
            expected_output="Two concise sentences.",
        )
        designer_task = Task(
            description=(
                f"Using the analyst context, propose one discount not above {profile.get('max_discount_pct', 5)}%. "
                'Return ONLY JSON: {"discount_pct": n, "message": "...", "rationale": "..."}'
            ),
            agent=designer,
            context=[analyst_task],
            expected_output="One JSON object with discount_pct, message, and rationale.",
        )
        crew = Crew(agents=[analyst, designer], tasks=[analyst_task, designer_task], process=Process.sequential)
        return _parse_offer(str(crew.kickoff()))


class RuleBasedRetention:
    """Deterministic fallback (no LLM): half of the tier maximum, rounded up."""

    def propose(self, profile: dict, case: str) -> dict:
        pct = -(-profile.get("max_discount_pct", 5) // 2)
        return {
            "discount_pct": float(pct),
            "message": f"As a thank-you for your patience, here is {pct}% off your next order.",
            "rationale": "rule-based fallback",
        }


def finalise_offer(proposal: dict, profile: dict) -> dict:
    """Apply the hard policy guardrail to whatever the crew proposed."""
    requested = proposal.get("discount_pct", 0)
    pct = pe.clamp_discount(requested, profile["tier"])
    if pct <= 0:
        pct = pe.clamp_discount(profile.get("max_discount_pct", 5) / 2, profile["tier"]) or 1
    return {
        "kind": "discount_pct",
        "value": pct,
        "requested_by_crew": requested,
        "clamped": requested != pct,
        "message": proposal.get("message", ""),
        "rationale": proposal.get("rationale", ""),
    }
