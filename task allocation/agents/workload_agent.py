from __future__ import annotations

from typing import Any, Dict, List
from groq import Groq
import os
import json
import re
import time


class WorkloadAgent:

    ACTIVE_STATUSES = {"progress", "review"}
    RECENT_TASK_WINDOW = 5

    def __init__(self):
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    def estimate_task_complexity(self, tasks: List[Dict[str, Any]]) -> float:
        task_descriptions = [
            str(t.get("task_name", "")) + " " + str(t.get("description", ""))
            for t in tasks
        ]

        prompt = f"""
You are an expert project manager.

Analyze the following tasks and estimate their OVERALL complexity as a single number.

You MUST return ONLY valid JSON in exactly this format:
{{
  "complexity_factor": 0.0,
  "reason": "short explanation"
}}

Rules:
- complexity_factor must be a SINGLE number between 0 and 1 representing the AVERAGE complexity of ALL tasks combined
- use the exact key name: complexity_factor
- do NOT return a list, do NOT return one object per task
- return ONE object only
- do not add markdown
- do not add extra text

Examples:
- trivial UI change -> 0.1 to 0.2
- documentation -> 0.2 to 0.4
- backend API -> 0.4 to 0.6
- DevOps / deployment -> 0.6 to 0.8
- ML training / system-level work -> 0.7 to 1.0

Tasks:
{json.dumps(task_descriptions, indent=2)}

Return ONLY a single JSON object:

{{
  "complexity_factor": number between 0 and 1,
  "reason": "short explanation"
}}
"""

        # ── API call with retry logic ──────────────────────────────────────────
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model="llama-3.1-8b-instant",
                    temperature=0.2,
                    messages=[
                        {
                            "role": "system",
                            "content": "Return only a single valid JSON object with keys complexity_factor and reason. Never return a list."
                        },
                        {"role": "user", "content": prompt},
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
                    raise  # re-raise after all retries exhausted

        # ── Parse response ────────────────────────────────────────────────────
        content = response.choices[0].message.content
        print("RAW LLM OUTPUT:", content)

        parsed = json.loads(content)

        # Handle if model still returns a list despite instructions
        if isinstance(parsed, list):
            factors = [float(item["complexity_factor"]) for item in parsed]
            return sum(factors) / len(factors)

        return float(parsed["complexity_factor"])

    def evaluate_members(
        self,
        team_members: List[Dict[str, Any]],
        jira_tasks: List[Dict[str, Any]],
    ) -> Dict[str, Any]:

        results: Dict[str, Any] = {}

        for member in team_members:
            member_name = str(member["member_name"]).strip().lower()
            max_capacity = float(member.get("max_capacity", 5))

            assigned_tasks = [
                task for task in jira_tasks
                if str(task.get("task_assignee", "")).strip().lower() == member_name
            ]

            recent_tasks = assigned_tasks[-self.RECENT_TASK_WINDOW:]

            active_tasks = [
                task for task in recent_tasks
                if str(task.get("status", "")).strip().lower() in self.ACTIVE_STATUSES
            ]

            current_workload = len(active_tasks)

            # LLM PART — no fallback, crashes if LLM fails
            complexity_factor = 0.0
            if recent_tasks:
                complexity_factor = self.estimate_task_complexity(recent_tasks)

            # PYTHON PART
            if max_capacity <= 0:
                load_ratio = 1.0
                workload_score = 0.0
            else:
                load_ratio = min(max(current_workload / max_capacity, 0.0), 1.0)
                base_score = (1 - load_ratio) * 100
                final_score = base_score * (1 - complexity_factor)
                workload_score = round(final_score, 2)

            results[member_name] = {
                "member_name": member_name,
                "total_assigned_tasks_count": len(assigned_tasks),
                "recent_tasks_considered": len(recent_tasks),
                "active_tasks_count": current_workload,
                "max_capacity": max_capacity,
                "load_ratio": round(load_ratio, 2),
                "complexity_factor": complexity_factor,
                "workload_score": workload_score,
            }

        return results