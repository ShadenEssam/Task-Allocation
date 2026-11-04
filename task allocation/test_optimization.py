from core.data_loader import (
    load_tasks,
    load_team_members,
    load_jira_tasks,
    load_skill_category_map,
)

from core.tools import SkillAgentTools
import time

from agents.skill_agent import SkillAgent
from agents.workload_agent import WorkloadAgent
from agents.priority_agent import PriorityAgent
from agents.deadline_agent import DeadlineAgent
from agents.optimization_agent import OptimizationAgent
from dotenv import load_dotenv

load_dotenv()

# =========================================================
# LOAD DATA
# =========================================================

tasks_df = load_tasks("./data/tasks.csv")

team_df = load_team_members("./data/team_members.csv")

jira_df = load_jira_tasks("./data/jira_cleaned_final.csv")

skill_map_df = load_skill_category_map(
    "./data/task_categories_cleaned.csv"
)


# =========================================================
# CONVERT DATAFRAMES TO LIST OF DICTS
# =========================================================

tasks = tasks_df.to_dict(orient="records")

team_members = team_df.to_dict(orient="records")

jira_tasks = jira_df.to_dict(orient="records")

skill_map = skill_map_df.to_dict(orient="records")


# =========================================================
# TOOLS
# =========================================================

tools = SkillAgentTools(skill_map)


# =========================================================
# AGENTS
# =========================================================

skill_agent = SkillAgent(tools_impl=tools)

workload_agent = WorkloadAgent()

priority_agent = PriorityAgent()

deadline_agent = DeadlineAgent()

optimization_agent = OptimizationAgent()


# =========================================================
# RUN AGENTS
# =========================================================

skill_results = []

deadline_results = []

tasks_with_priority = []


    # =========================================================
    # Priority Agent
    # =========================================================

    # Priority Agent — run ONCE
priority_results = priority_agent.evaluate_tasks(tasks)
tasks_with_priority = []

for task, priority_result in zip(tasks, priority_results):
    task["priority_score"] = priority_result.get("priority_score", 0)
    task["priority_label"] = priority_result.get("priority_label", "")
    tasks_with_priority.append(task)


        # -----------------------------
        # Skill Agent
        # -----------------------------

    skill_result = skill_agent.evaluate_task(task=task, team_members=team_members)
    skill_results.append(skill_result)
    time.sleep(5)


# =========================================================
# Workload Agent
# =========================================================

workload_results = workload_agent.evaluate_members(
    team_members=team_members,
    jira_tasks=jira_tasks,
)


# =========================================================
# Deadline Agent
# =========================================================

for task in tasks_with_priority:

    deadline_result = deadline_agent.evaluate_task(
        task=task,
        workload_results=workload_results,
    )

    deadline_results.append(deadline_result)
    time.sleep(5)

# ── TEMPORARY DEBUG ───────────────────────────────────────
for deadline_result in deadline_results:
    task = deadline_result.get("task_name")
    for member in deadline_result.get("ranking", []):
        if member.get("score", 0) == 0.0:
            print(f"ZERO SCORE: {task} → {member.get('member_name')} | reason: {member.get('reason')}")
# ─────────────────────────────────────────────────────────

# =========================================================
# Optimization Agent
# =========================================================

optimization_results = optimization_agent.optimize(
    tasks_with_priority=tasks_with_priority,
    workload_results=workload_results,
    deadline_results=deadline_results,
    skill_results=skill_results,
)


# =========================================================
# PRINT RESULTS
# =========================================================

print("\n==============================")
print("OPTIMIZATION RESULTS")
print("==============================\n")

for assignment in optimization_results["assignments"]:

    print("Task:", assignment["task_name"])

    print("Assigned To:", assignment["assigned_to"])

    print("Category:", assignment["category"])

    print("Priority:", assignment["priority_label"])

    print("Urgency:", assignment["urgency_level"])

    print("Scores:", assignment["scores"])

    print("-----------------------------------")


print("\n==============================")
print("WORKLOAD DISTRIBUTION")
print("==============================\n")

print(optimization_results["workload_distribution"])


print("\n==============================")
print("PSO CONVERGENCE")
print("==============================\n")

print(optimization_results["pso_convergence"])