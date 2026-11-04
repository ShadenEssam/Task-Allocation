import os
import json
import time
from dotenv import load_dotenv
from core.data_loader import load_tasks, load_jira_tasks, load_team_members
from agents.workload_agent import WorkloadAgent
from agents.deadline_agent import DeadlineAgent
from agents.priority_agent import PriorityAgent
from agents.skill_agent import SkillAgent
from agents.optimization_agent import OptimizationAgent

load_dotenv()


def main():
    key = os.getenv("GROQ_API_KEY")
    print("GROQ API KEY:", key[:8] + "..." if key else None)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "data")

    tasks_df = load_tasks(os.path.join(data_dir, "tasks.csv"))
    jira_df = load_jira_tasks(os.path.join(data_dir, "jira_cleaned_final.csv"))
    team_df = load_team_members(os.path.join(data_dir, "team_members.csv"))

    team_members = team_df.to_dict(orient="records")
    jira_tasks = jira_df.to_dict(orient="records")
    tasks = tasks_df.to_dict(orient="records")

    # ── STEP 1: Priority Agent ────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 1: Running Priority Agent...")
    print("="*60)
    priority_agent = PriorityAgent()
    tasks_with_priority = priority_agent.evaluate_tasks(tasks)
    for t in tasks_with_priority:
        print(f"  {t['task_name']:<40} priority={t['priority_score']} ({t['priority_label']})")

    # ── STEP 2: Workload Agent ────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 2: Running Workload Agent...")
    print("="*60)
    workload_agent = WorkloadAgent()
    workload_results = workload_agent.evaluate_members(team_members, jira_tasks)
    for name, data in workload_results.items():
        print(f"  {name:<20} load_ratio={data['load_ratio']} workload_score={data['workload_score']}")

    # ── STEP 3: Deadline Agent ────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 3: Running Deadline Agent...")
    print("="*60)
    deadline_agent = DeadlineAgent(model="llama-3.1-8b-instant")
    deadline_results = []

    for i, task in enumerate(tasks_with_priority):
        task_name = str(task.get("task_name", f"Task {i+1}"))
        print(f"  [{i+1}/{len(tasks_with_priority)}] {task_name}")
        try:
            result = deadline_agent.evaluate_task(
                task=task,
                workload_results=workload_results,
            )
            deadline_results.append(result)
        except Exception as e:
            print(f"  ⚠ Skipped '{task_name}': {e}")
            time.sleep(5)
            continue
        time.sleep(1)

    # ── STEP 4: Skill Agent ───────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 4: Running Skill Agent...")
    print("="*60)
    skill_agent = SkillAgent(model="llama-3.3-70b-versatile")
    skill_results = []

    for i, task in enumerate(tasks_with_priority):
        task_name = str(task.get("task_name", f"Task {i+1}"))
        print(f"  [{i+1}/{len(tasks_with_priority)}] {task_name}")
        try:
            result = skill_agent.evaluate_task(
                task=task,
                team_members=team_members,
            )
            skill_results.append(result)
        except Exception as e:
            print(f"  ⚠ Skipped '{task_name}': {e}")
            time.sleep(5)
            continue
        time.sleep(1)

    # ── STEP 5: Optimization Agent (PSO) ─────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 5: Running Optimization Agent (PSO)...")
    print("="*60)
    optimization_agent = OptimizationAgent(
        n_particles=40,
        n_iterations=100,
        skill_weight=0.45,
        deadline_weight=0.35,
        workload_weight=0.20,
    )

    final_result = optimization_agent.optimize(
        tasks_with_priority=tasks_with_priority,
        workload_results=workload_results,
        deadline_results=deadline_results,
        skill_results=skill_results,
    )

    # ── PRINT FINAL ASSIGNMENTS ───────────────────────────────────────────────
    _print_final_assignments(final_result)

    # ── SAVE ALL RESULTS ──────────────────────────────────────────────────────
    output = {
        "deadline_results": deadline_results,
        "skill_results": skill_results,
        "optimization_result": final_result,
    }
    output_path = os.path.join(base_dir, "final_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nAll results saved to: {output_path}")


def _print_final_assignments(result: dict) -> None:
    assignments = result.get("assignments", [])
    distribution = result.get("workload_distribution", {})
    convergence = result.get("pso_convergence", {})
    weights = result.get("optimization_weights", {})

    print("\n" + "="*120)
    print("FINAL TASK ASSIGNMENTS — PSO OPTIMIZATION RESULT")
    print("="*120)
    print(
        f"{'#':<4} {'Task':<40} {'Category':<22} {'Priority':<10} "
        f"{'Urgency':<10} {'Deadline':<10} {'Assigned To':<20} "
        f"{'Skill':>6} {'Dead':>6} {'Work':>6} {'Total':>7}"
    )
    print("-"*120)

    for i, a in enumerate(assignments, 1):
        scores = a.get("scores", {})
        print(
            f"{i:<4} {a['task_name'][:38]:<40} {a['category'][:20]:<22} "
            f"{a['priority_score']:<10} {a['urgency_level']:<10} "
            f"{a['deadline_days']} days   {a['assigned_to']:<20} "
            f"{scores.get('skill_score', 0):>6.0f} "
            f"{scores.get('deadline_score', 0):>6.0f} "
            f"{scores.get('workload_score', 0):>6.0f} "
            f"{scores.get('combined_score', 0):>7.1f}"
        )

    print("="*120)

    # Workload distribution
    print("\nWORKLOAD DISTRIBUTION:")
    print("-"*50)
    for member, data in sorted(distribution.items(), key=lambda x: -x[1]["tasks_assigned"]):
        bar = "█" * data["tasks_assigned"]
        print(f"  {member:<20} {bar:<15} {data['tasks_assigned']} tasks  (workload_score={data['current_workload_score']})")

    # PSO convergence
    print(f"\nPSO CONVERGENCE:")
    print(f"  Initial fitness : {convergence.get('initial_fitness', 0):.4f}")
    print(f"  Final fitness   : {convergence.get('final_fitness', 0):.4f}")
    print(f"  Improvement     : +{convergence.get('improvement', 0):.4f}")
    print(f"  Iterations      : {convergence.get('iterations', 0)}")

    # Weights used
    print(f"\nOPTIMIZATION WEIGHTS:")
    print(f"  Skill Matching      : {weights.get('skill_matching', 0)*100:.0f}%")
    print(f"  Deadline Feasibility: {weights.get('deadline_feasibility', 0)*100:.0f}%")
    print(f"  Workload Balance    : {weights.get('workload_balance', 0)*100:.0f}%")
    print("="*120)


if __name__ == "__main__":
    main()