import os
import json

from core.data_loader import load_team_members, load_jira_tasks
from agents.workload_agent import WorkloadAgent
from dotenv import load_dotenv

load_dotenv()


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "data")

    team_path = os.path.join(data_dir, "team_members.csv")
    jira_path = os.path.join(data_dir, "jira_cleaned_final.csv")

    team_df = load_team_members(team_path)
    jira_df = load_jira_tasks(jira_path)

    team_members = team_df.to_dict(orient="records")
    jira_tasks = jira_df.to_dict(orient="records")

    agent = WorkloadAgent()
    results = agent.evaluate_members(team_members, jira_tasks)

    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()