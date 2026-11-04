import os
import json
import time
from dotenv import load_dotenv
from core.data_loader import load_tasks, load_jira_tasks, load_team_members
from agents.workload_agent import WorkloadAgent
from agents.deadline_agent import DeadlineAgent
from agents.priority_agent import PriorityAgent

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

    # Step 1: Priority Agent assigns priority_score to tasks.csv tasks
    print("Running Priority Agent...")
    priority_agent = PriorityAgent()
    tasks_with_priority = priority_agent.evaluate_tasks(tasks)
    print(f"Priority evaluated for {len(tasks_with_priority)} tasks.\n")

    # Step 2: Run Workload Agent once
    print("Running Workload Agent...")
    workload_agent = WorkloadAgent()
    workload_results = workload_agent.evaluate_members(team_members, jira_tasks)
    print(f"Workload evaluated for {len(workload_results)} members.\n")

    # Step 3: Run Deadline Agent per task
    agent = DeadlineAgent(model="llama-3.1-8b-instant")
    all_results = []

    for i, task in enumerate(tasks_with_priority):
        task_name = str(task.get("task_name", f"Task {i+1}"))

        print(f"[{i+1}/{len(tasks_with_priority)}] Evaluating: {task_name} | Priority: {task.get('priority_score')} | Deadline: {task.get('deadline_days')} days")

        try:
            result = agent.evaluate_task(
                task=task,
                workload_results=workload_results,
            )
            all_results.append(result)

        except Exception as e:
            print(f"  ⚠ Skipped '{task_name}' due to error: {e}")
            _save_results(all_results)
            time.sleep(5)
            continue

        # Throttle to avoid hitting Groq rate limits
        time.sleep(1)

    # Step 4: Print compact summary table
    _print_summary(all_results)

    # Step 5: Save full results to JSON
    _save_results(all_results)


def _print_summary(all_results: list) -> None:
    print("\n" + "=" * 110)
    print("DEADLINE AGENT SUMMARY REPORT")
    print("=" * 110)
    print(
        f"{'#':<4} {'Status':<7} {'Task':<42} {'Deadline':>9} {'Priority':>9} "
        f"{'Urgency':<10} {'Best Member':<18} {'Score':>6}"
    )
    print("-" * 110)

    for i, result in enumerate(all_results, 1):
        ranking = result.get("ranking", [])
        if not ranking:
            continue

        top = ranking[0]
        status = "✓" if top.get("can_meet_deadline") else "✗"
        urgency = top.get("urgency_level", "unknown")
        score = top.get("score", 0)

        print(
            f"{i:<4} {status:<7} {result['task_name'][:40]:<42} "
            f"{result['task_deadline']:>6} days "
            f"{result['task_priority']:>6}     "
            f"{urgency:<10} {top['member_name']:<18} {score:>6.0f}"
        )

    print("=" * 110)


def _save_results(all_results: list) -> None:
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "deadline_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()