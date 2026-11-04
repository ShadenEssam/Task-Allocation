from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, List

from groq import Groq
from pydantic import BaseModel, Field


class DeadlineMember(BaseModel):
    member_name: str = Field(description="Name of the team member")
    current_workload: int = Field(description="Number of active tasks")
    max_capacity: int = Field(description="Maximum task capacity")
    availability: str = Field(description="Availability level (high, medium, low)")
    estimated_completion_time: str = Field(description="When they can complete the task")
    can_meet_deadline: bool = Field(description="Whether they can meet the deadline")
    urgency_level: str = Field(description="Task urgency classification (critical, high, medium, low)")
    score: float = Field(description="Deadline feasibility score from 0 to 100")
    reason: str = Field(description="Short reason for the score")


class DeadlineAgentResult(BaseModel):
    task_name: str
    task_deadline: str
    task_priority: str
    ranking: List[DeadlineMember]
    explanation: str


class DeadlineAgent:
    """
    Deadline Agent using Groq LLM for deadline feasibility evaluation.

    Responsibility: Evaluate time feasibility, urgency, and member availability
    for completing tasks before their deadlines.

    NOT responsible for:
    - Skill matching
    - Final task assignment
    - Category evaluation (except for time estimation)

    Design:
    - LLM handles: estimated_completion_time, can_meet_deadline, reason, explanation
    - Python handles: score, urgency_level (deterministic, always consistent)

    WHY scores are computed in Python:
    The LLM consistently conflates workload_score (task complexity adjusted)
    with deadline feasibility score, producing near-zero scores for members
    who are actually available. Python uses load_ratio and deadline_days
    directly for reliable, consistent scoring.
    """

    def __init__(self, tools_impl: Any | None = None, model: str = "llama-3.1-8b-instant") -> None:
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.tools_impl = tools_impl
        self.model = model

    def _compute_urgency(self, deadline_days: int, priority_score: int) -> str:
        """Deterministic urgency classification — never delegated to LLM."""
        if deadline_days <= 2 and priority_score >= 3:
            return "critical"
        elif deadline_days <= 4 and priority_score >= 3:
            return "high"
        elif priority_score == 1:
            return "low"
        elif deadline_days <= 6 or priority_score >= 2:
            return "medium"
        else:
            return "low"

    def _compute_deadline_score(
        self,
        load_ratio: float,
        deadline_days: int,
    ) -> float:
        """
        Deterministic deadline feasibility score.

        WHY this is computed in Python instead of by LLM:
        The LLM consistently uses workload_score (which is reduced by task
        complexity factor) as a proxy for deadline score, producing near-zero
        scores even for available members. This function uses load_ratio
        (true availability) and deadline_days directly for reliable scoring.

        Score is based on:
        1. load_ratio  → how overloaded the member is (primary factor)
        2. deadline_days → how tight the deadline is (adjustment factor)

        Score ranges by load_ratio:
        - load_ratio < 0.3  → 65-100  (very available)
        - load_ratio < 0.5  → 50-80   (available)
        - load_ratio < 0.8  → 30-65   (moderately loaded)
        - load_ratio >= 0.8 → 5-30    (overloaded)

        Deadline tightness multiplier:
        - deadline_days <= 2 → multiply by 0.55 (very tight)
        - deadline_days <= 4 → multiply by 0.75 (tight)
        - deadline_days >= 5 → multiply by 1.0  (comfortable)
        """
        # Base score from load_ratio
        if load_ratio >= 0.8:
            base = 5 + (1.0 - load_ratio) * 125   # 5 to 30
        elif load_ratio >= 0.5:
            base = 30 + (0.8 - load_ratio) * 116  # 30 to 65
        elif load_ratio >= 0.3:
            base = 65 + (0.5 - load_ratio) * 75   # 65 to 80
        else:
            base = 80 + (0.3 - load_ratio) * 100  # 80 to 100

        # Deadline tightness adjustment
        if deadline_days <= 2:
            base *= 0.55
        elif deadline_days <= 4:
            base *= 0.75

        return round(min(max(base, 0.0), 100.0), 1)

    def evaluate_task(
        self,
        task: Dict[str, Any],
        workload_results: Dict[str, Any],
    ) -> Dict[str, Any]:

        task_name = str(task.get("task_name", "Unknown")).strip()
        task_deadline_days = task.get("deadline_days", 0)
        task_priority = task.get("priority_score", 0)
        task_category = str(task.get("task_category", task.get("category", ""))).strip().lower()

        simplified_members = []
        for member_name, data in workload_results.items():
            simplified_members.append(
                {
                    "member_name": member_name,
                    "max_capacity": data.get("max_capacity", 5),
                    "current_workload": data.get("active_tasks_count", 0),
                    "load_ratio": data.get("load_ratio", 0),
                    "workload_score": data.get("workload_score", 0),
                }
            )

        # Build workload lookup for Python score computation
        workload_lookup: Dict[str, Dict] = {
            str(member_name).strip().lower(): data
            for member_name, data in workload_results.items()
        }

        prompt = f"""
You are the Deadline Agent in a Smart Task Allocation System.

Your responsibility is ONLY to evaluate time feasibility, urgency, and member availability for completing tasks before their deadlines.

You are NOT responsible for skill matching.
You are NOT responsible for final task assignment.
You do NOT need to compute scores — scores will be computed separately.

Your job is to analyze each task based on its deadline, priority, and current team workload,
then for each member provide:
- estimated_completion_time: realistic estimate considering their workload
- can_meet_deadline: whether they can realistically finish before the deadline
- availability: based on load_ratio
- reason: brief explanation referencing load_ratio and deadline_days

TASK DETAILS:
- Task Name: {task_name}
- Deadline: {task_deadline_days} days from now
- Priority Score: {task_priority} (higher = more urgent)
- Category: {task_category}

TEAM MEMBERS (with workload metrics from Workload Agent):
{json.dumps(simplified_members, ensure_ascii=False, indent=2)}

IMPORTANT CONTEXT:
- Workload values are PRECOMPUTED by a separate Workload Agent — trust them as-is.
- DO NOT recompute workload.
- DO NOT override workload metrics.

FOR EACH MEMBER, RETURN:

- **availability**:
    - "high"   if load_ratio < 0.5
    - "medium" if 0.5 <= load_ratio < 0.8
    - "low"    if load_ratio >= 0.8

- **estimated_completion_time**: "N days" estimate considering their current workload

- **can_meet_deadline**:
    - true  if load_ratio < 0.8 AND deadline_days >= 2
    - false if load_ratio >= 0.8 OR deadline_days < 2

- **urgency_level**: always return "medium" — this will be overridden by the system

- **score**: always return 50 — this will be overridden by the system

- **reason**: brief explanation, e.g.:
    "load_ratio=0.4, deadline={task_deadline_days} days — available and can meet deadline"
    "load_ratio=0.8, overloaded — deadline feasibility low"

RANKING RULES:
- Rank members from most to least available (lowest load_ratio first)
- If load_ratio equal, prefer lower current_workload

IMPORTANT:
- Do NOT evaluate or mention skills
- Do NOT assign the final task
- Return valid JSON only with no markdown

Return ONLY this JSON structure:

{{
  "task_name": "{task_name}",
  "task_deadline": "{task_deadline_days}",
  "task_priority": "{task_priority}",
  "ranking": [
    {{
      "member_name": "string",
      "current_workload": 0,
      "max_capacity": 0,
      "availability": "high|medium|low",
      "estimated_completion_time": "string",
      "can_meet_deadline": true,
      "urgency_level": "medium",
      "score": 50,
      "reason": "string"
    }}
  ],
  "explanation": "string"
}}
"""

        # ── API call with retry logic ──────────────────────────────────────────
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    temperature=0.2,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are a strict JSON generator. Return only valid JSON with no markdown, no explanation, and no extra text."
                        },
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    response_format={"type": "json_object"},
                )
                break  # success — exit retry loop

            except Exception as e:
                error_msg = str(e)
                match = re.search(r'Please try again in (\d+(?:\.\d+)?)s', error_msg)
                wait = float(match.group(1)) + 1.0 if match else 10.0
                print(f"Rate limit hit, waiting {wait:.1f}s before retry {attempt + 1}/{max_retries}...")
                time.sleep(wait)
                if attempt == max_retries - 1:
                    raise

        # ── Parse response ────────────────────────────────────────────────────
        content = response.choices[0].message.content
        parsed = json.loads(content)

        # ── Python overrides — deterministic, always correct ──────────────────
        urgency = self._compute_urgency(task_deadline_days, task_priority)

        for member in parsed.get("ranking", []):
            # Override urgency_level
            member["urgency_level"] = urgency

            # Override score with deterministic Python computation
            name = str(member.get("member_name", "")).strip().lower()
            member_data = workload_lookup.get(name, {})
            load_ratio = float(member_data.get("load_ratio", 0.5))

            member["score"] = self._compute_deadline_score(load_ratio, task_deadline_days)

        return {
            "task_name": parsed.get("task_name", task_name),
            "task_deadline": parsed.get("task_deadline", str(task_deadline_days)),
            "task_priority": parsed.get("task_priority", str(task_priority)),
            "ranking": parsed.get("ranking", []),
            "explanation": parsed.get("explanation", ""),
        }