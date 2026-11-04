from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, List

from groq import Groq
from pydantic import BaseModel, Field


class RankedMember(BaseModel):
    member_name: str = Field(description="Name of the team member")
    inferred_primary_category: str = Field(description="Main inferred category from the member's skills")
    category_match: bool = Field(description="Whether the inferred category matches the task category")
    matched_skills: List[str] = Field(description="Required skills that the member appears to match")
    score: float = Field(description="Skill match score from 0 to 100")
    reason: str = Field(description="Short reason for the score")


class SkillAgentResult(BaseModel):
    task_name: str
    task_category: str
    ranking: List[RankedMember]
    explanation: str


class SkillAgent:
    """
    Fully-agent Skill Agent using Groq.
    The LLM performs:
    - category inference from skills
    - skill-category matching
    - scoring
    - ranking
    - explanation

    Python only prepares input and parses output.
    """

    def __init__(self, tools_impl: Any | None = None, model: str = "llama-3.1-8b-instant") -> None:
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.tools_impl = tools_impl
        self.model = model

    def evaluate_task(
        self,
        task: Dict[str, Any],
        team_members: List[Dict[str, Any]],
    ) -> Dict[str, Any]:

        task_name = str(task["task_name"]).strip()
        task_category = str(task["category"]).strip().lower()

        required_skills: List[str] = []
        if self.tools_impl is not None:
            required_result = self.tools_impl.get_required_skills(task_category)
            required_skills = required_result.get("required_skills", [])

        simplified_members = []
        for member in team_members:
            simplified_members.append(
                {
                    "member_name": member["member_name"],
                    "skills": member["skills"],
                }
            )

        prompt = f"""
You are the Skill Agent in a Smart Task Allocation System.

Your role is ONLY to evaluate skill-task compatibility.
You are NOT the final assignment agent.

Task:
- task_name: {task_name}
- task_category: {task_category}

Required skills for this category:
{json.dumps(required_skills, ensure_ascii=False, indent=2)}

Team members:
{json.dumps(simplified_members, ensure_ascii=False, indent=2)}

Instructions:
1. Infer each member's most likely PRIMARY category from their listed skills.
2. Compare the member's PRIMARY category and skills with the task category.
3. Assign each member a score from 0 to 100 based ONLY on skill/category fit.
4. Rank all members from highest score to lowest score.
5. Return a short explanation of why the top-ranked member received the highest score.

CRITICAL SCORING RULE — PRIMARY CATEGORY vs SKILL OVERLAP:

This is the most important rule. Follow it strictly with no exceptions:

- If a member's PRIMARY inferred category DIRECTLY matches the task category:
  → score 85 to 100

- If a member has some overlapping skills BUT their PRIMARY category is different:
  → score MAXIMUM 50, regardless of how many overlapping skills they have

- If a member has very few or no relevant skills:
  → score 0 to 30

EXAMPLES of this rule:
- Task: database administration
  - Member with skills: postgresql, mysql, mongodb, redis, sql → PRIMARY = database → score 90-100 ✓
  - Member with skills: django, api, postgresql, redis, jwt   → PRIMARY = backend  → score MAX 50 ✗ (has postgresql but primary is backend)

- Task: cloud
  - Member with skills: aws, azure, gcp, docker, kubernetes, serverless → PRIMARY = cloud → score 90-100 ✓
  - Member with skills: docker, kubernetes, jenkins, ci/cd, terraform    → PRIMARY = devops → score MAX 50 ✗ (has docker/k8s but primary is devops)

- Task: backend
  - Member with skills: django, api, node.js, rest, postgresql → PRIMARY = backend → score 90-100 ✓
  - Member with skills: javascript, react, angular, css        → PRIMARY = frontend → score MAX 30 ✗

WHY THIS RULE EXISTS:
Partial skill overlap does NOT make someone the right person for the job.
A backend developer who knows one database tool is NOT a database administrator.
A devops engineer who uses docker is NOT a cloud specialist.
Always prefer the specialist over the generalist for each category.

General scoring guidance:
- 90-100 = primary category match + strong required skill overlap
- 70-89  = primary category match + partial required skill overlap
- 40-50  = different primary category but has 2-3 overlapping skills (MAXIMUM for non-primary)
- 1-30   = weak or indirect match
- 0      = no meaningful match

Additional rules:
- Do NOT mention workload or deadlines.
- Do NOT assign the task.
- Return valid JSON only in this exact structure.

{{
  "task_name": "string",
  "task_category": "string",
  "ranking": [
    {{
      "member_name": "string",
      "inferred_primary_category": "string",
      "category_match": true,
      "matched_skills": ["string"],
      "score": 0,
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
                            "content": "You are a strict JSON generator. Return only valid JSON with no markdown and no extra text."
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
                    raise  # re-raise after all retries exhausted

        # ── Parse response ────────────────────────────────────────────────────
        content = response.choices[0].message.content
        parsed = json.loads(content)

        return {
            "task_name": parsed["task_name"],
            "task_category": parsed["task_category"],
            "required_skills": required_skills,
            "ranking": parsed["ranking"],
            "explanation": parsed["explanation"],
        }