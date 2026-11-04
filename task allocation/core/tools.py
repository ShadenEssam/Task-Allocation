from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List


class SkillAgentTools:
    def __init__(self, mapping_rows: List[Dict[str, Any]]) -> None:
        self.category_to_skills = defaultdict(set)
        self.skill_to_categories = defaultdict(set)

        for row in mapping_rows:
            category = str(row["category"]).strip().lower()
            skill = str(row["skill"]).strip().lower()
            if not category or not skill:
                continue
            self.category_to_skills[category].add(skill)
            self.skill_to_categories[skill].add(category)

    def get_required_skills(self, category: str) -> Dict[str, Any]:
        category = category.strip().lower()
        required_skills = sorted(self.category_to_skills.get(category, set()))
        return {
            "category": category,
            "required_skills": required_skills,
            "required_skills_count": len(required_skills),
        }

    def infer_member_categories(self, member_skills: List[str]) -> List[Dict[str, Any]]:
        category_hits = defaultdict(list)

        for skill in member_skills:
            normalized = skill.strip().lower()
            matched_categories = self.skill_to_categories.get(normalized, set())
            for category in matched_categories:
                category_hits[category].append(normalized)

        inferred = []
        for category, matched_skills in category_hits.items():
            inferred.append(
                {
                    "category": category,
                    "matched_skills": sorted(set(matched_skills)),
                    "hit_count": len(set(matched_skills)),
                }
            )

        inferred.sort(key=lambda item: item["hit_count"], reverse=True)
        return inferred

    def score_member_skills(
        self,
        member_name: str,
        member_skills: List[str],
        required_skills: List[str],
        task_category: str,
    ) -> Dict[str, Any]:
        task_category = task_category.strip().lower()
        member_skill_set = {s.strip().lower() for s in member_skills if s.strip()}
        required_skill_set = {s.strip().lower() for s in required_skills if s.strip()}

        matched_required_skills = sorted(member_skill_set.intersection(required_skill_set))
        inferred_categories = self.infer_member_categories(list(member_skill_set))
        inferred_category_names = [item["category"] for item in inferred_categories]

        category_match = task_category in inferred_category_names
        skill_overlap_score = (
            len(matched_required_skills) / len(required_skill_set) * 100 if required_skill_set else 0.0
        )
        category_bonus = 30.0 if category_match else 0.0
        final_skill_score = round(min(100.0, skill_overlap_score + category_bonus), 2)

        return {
            "member_name": member_name,
            "task_category": task_category,
            "member_skills": sorted(member_skill_set),
            "required_skills": sorted(required_skill_set),
            "matched_required_skills": matched_required_skills,
            "inferred_categories": inferred_categories,
            "category_match": category_match,
            "skill_score": final_skill_score,
        }
