from __future__ import annotations

import json
import os
from typing import Any, Dict, List

from groq import Groq
from pydantic import BaseModel, Field


class PriorityTask(BaseModel):
    task_name: str = Field(description="Name of the task")
    category: str = Field(description="Task category")
    priority_score: int = Field(description="Priority score from 1 to 5")
    priority_label: str = Field(description="Priority label: critical, high, medium, low")
    reasoning: str = Field(description="Short reason for the priority score")


class PriorityAgentResult(BaseModel):
    tasks: List[PriorityTask]
    explanation: str


class PriorityAgent:
    """
    Priority Agent using Groq LLM for task priority evaluation.

    Responsibility: Analyze task name and category to assign a priority score
    from 1 to 5 based on business impact, urgency nature, and task criticality.

    NOT responsible for:
    - Deadline evaluation
    - Skill matching
    - Workload evaluation
    - Final task assignment

    Focus: Generating a meaningful priority_score for each task so downstream
    agents (DeadlineAgent, OptimizationAgent) have accurate urgency data.
    """

    def __init__(self, model: str = "llama-3.1-8b-instant") -> None:
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.model = model

    def evaluate_tasks(self, tasks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Evaluate a list of tasks and assign priority scores.

        Args:
            tasks: List of dicts with at least 'task_name' and 'category'.

        Returns:
            Same list of tasks with 'priority_score' and 'priority_label' added.
        """

        simplified_tasks = [
            {
                "task_name": str(t.get("task_name", "")).strip(),
                "category": str(t.get("category", t.get("task_category", ""))).strip(),
            }
            for t in tasks
        ]

        prompt = f"""
You are the Priority Agent in a Smart Task Allocation System.

Your ONLY responsibility is to assign a priority score to each task based on:
- task_name: what the task is about
- category: the domain it belongs to

You are NOT responsible for:
- Deadline evaluation
- Skill matching
- Workload evaluation
- Assigning tasks to members

TASKS TO EVALUATE:
{json.dumps(simplified_tasks, ensure_ascii=False, indent=2)}

PRIORITY SCORING RULES:

Score 5 - CRITICAL:
- Production bugs, crashes, security vulnerabilities
- Anything blocking other teams or the entire system
- Examples: "Fix crash on app startup", "security vulnerability patch"

Score 4 - HIGH:
- Core features needed for release, CI/CD pipelines, authentication
- Things that block other tasks if not done
- Examples: "Build login API endpoint", "Set up CI/CD pipeline", "add forgot password"

Score 3 - MEDIUM:
- Important features but not blocking anything immediately
- New feature development, dashboards, integrations
- Examples: "Create sales dashboard", "implement task dashboard", "add task reminder feature"

Score 2 - LOW:
- Nice-to-have features, documentation, research tasks
- Examples: "Write API documentation", "research ml model", "Train sentiment analysis model"

Score 1 - MINIMAL:
- Planning, backlog grooming, administrative tasks
- Examples: "Plan next sprint backlog", "update readme"

CATEGORY HINTS (use as secondary signal, task_name is primary):
- testing, security → lean higher
- documentation, project management → lean lower
- backend, devops, cloud → context-dependent, use task_name
- ai/ml, data science → usually medium unless critical

IMPORTANT RULES:
- Use task_name as the PRIMARY signal
- Category is a SECONDARY hint only
- Be consistent: same type of task should get same score
- Return valid JSON only, no markdown, no extra text
- Every task in the input MUST appear in the output

Return ONLY this JSON structure:
{{
  "tasks": [
    {{
      "task_name": "string",
      "category": "string",
      "priority_score": 0,
      "priority_label": "critical|high|medium|low|minimal",
      "reasoning": "string"
    }}
  ],
  "explanation": "string"
}}
"""

        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0.1,
            messages=[
                {
                    "role": "system",
                    "content": "You are a strict JSON generator. Return only valid JSON with no markdown, no explanation, and no extra text.",
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            response_format={"type": "json_object"},
        )

        content = response.choices[0].message.content
        parsed = json.loads(content)

        # Build lookup map — crash if LLM returns unexpected structure
        priority_map: Dict[str, Dict] = {}
        for item in parsed["tasks"]:
            name = str(item["task_name"]).strip().lower()
            priority_map[name] = {
                "priority_score": item["priority_score"],
                "priority_label": item["priority_label"],
                "reasoning": item["reasoning"],
            }

        # Build enriched tasks — crash if a task is missing from LLM response
        enriched_tasks = []
        for task in tasks:
            task_name_key = str(task.get("task_name", "")).strip().lower()
            priority_data = priority_map[task_name_key]  # KeyError if LLM missed a task
            enriched_tasks.append({
                **task,
                "priority_score": priority_data["priority_score"],
                "priority_label": priority_data["priority_label"],
                "priority_reasoning": priority_data["reasoning"],
            })

        return enriched_tasks