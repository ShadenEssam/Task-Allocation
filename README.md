# Smart Task Allocation System

A multi-agent AI platform in Python that assigns tasks to team members based on skills, workload and deadlines. Groq LLM agents score each factor, and Particle Swarm Optimization (PSO) finds the best overall assignment.

## How it works

A pipeline of five agents, each with one job:

1. **Priority agent** scores and labels each task (urgency and importance).
2. **Workload agent** measures each member's current load from Jira task history.
3. **Deadline agent** checks whether a member can meet a task's deadline.
4. **Skill agent** matches task requirements to member skills.
5. **Optimization agent** runs PSO over the three scores to produce a skill-aware, workload-balanced assignment.

The weights for skill, deadline and workload are adjustable (defaults 0.45, 0.35 and 0.20).

## Features

- Streamlit dashboard (`app.py`) with sliders for PSO particles, iterations and score weights
- Plotly charts of scores and assignments
- Command-line runners for each agent and for the full pipeline
- Sample data included (`tasks.csv`, `team_members.csv`, Jira export)

## Tech stack

Python, Groq API, PSO, pandas, Pydantic, Streamlit, Plotly

## Setup

```bash
git clone https://github.com/ShadenEssam/Task-Allocation.git
cd Task-Allocation/"task allocation"
pip install -r requirements.txt streamlit plotly
echo "GROQ_API_KEY=your_key_here" > .env
```

## Run

```bash
# dashboard
streamlit run app.py

# full pipeline in the terminal
python run_optimization_agent.py
```

## Project structure

```
task allocation/
  agents/   priority, workload, deadline, skill, optimization agents
  core/     data loading and shared tools
  data/     sample tasks, team members, Jira export
  app.py    Streamlit UI
  run_*.py  runners for each agent
```

## Author

Shaden Essam
