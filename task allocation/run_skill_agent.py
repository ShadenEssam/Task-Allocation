import os
import json
from dotenv import load_dotenv

from core.data_loader import load_tasks, load_team_members, load_skill_category_map
from core.tools import SkillAgentTools
from agents.skill_agent import SkillAgent

load_dotenv()



def main():
    key = os.getenv("GROQ_API_KEY")
    print("GROQ API KEY:", key[:8] + "..." if key else None)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "data")

    tasks_path = os.path.join(data_dir, "tasks.csv")
    team_path = os.path.join(data_dir, "team_members.csv")
    mapping_path = os.path.join(data_dir, "task_categories_cleaned.csv")

    tasks_df = load_tasks(tasks_path)
    team_df = load_team_members(team_path)
    mapping_df = load_skill_category_map(mapping_path)

    tools = SkillAgentTools(mapping_df.to_dict(orient="records"))
    agent = SkillAgent(tools_impl=tools, model="llama-3.3-70b-versatile")

    team_members = team_df.to_dict(orient="records")

    for _, task_row in tasks_df.head(3).iterrows():
        task = task_row.to_dict()
        result = agent.evaluate_task(task, team_members)

        print("=" * 90)
        print(f'Task: {result["task_name"]} | Category: {result["task_category"]}')
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()