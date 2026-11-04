from __future__ import annotations

import pandas as pd


def load_tasks(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    df["task_name"] = df["task_name"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip().str.lower()
    return df



def load_skill_category_map(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]

    df = df.rename(columns={
        "task description": "task_description",
        "category": "category",
        "skill": "skill",
    })

    df["category"] = df["category"].astype(str).str.strip().str.lower()
    df["skill"] = df["skill"].astype(str).str.strip().str.lower()

    if "task_description" in df.columns:
        df["task_description"] = df["task_description"].astype(str).str.strip()

    return df

def load_team_members(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]

    df["member_name"] = df["member_name"].astype(str).str.strip().str.lower()

    df["skills"] = df["skills"].fillna("").apply(
        lambda x: [s.strip().lower() for s in str(x).split(",") if s.strip()]
    )

    if "max_capacity" not in df.columns:
        df["max_capacity"] = 5
    else:
        df["max_capacity"] = pd.to_numeric(df["max_capacity"], errors="coerce").fillna(5)

    return df


def load_jira_tasks(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]

    df["task_name"] = df["task_name"].astype(str).str.strip()
    df["task_category"] = df["task_category"].astype(str).str.strip().str.lower()
    df["task_assignee"] = df["task_assignee"].astype(str).str.strip().str.lower()
    df["status"] = df["status"].astype(str).str.strip().str.lower()

    if "priority_score" in df.columns:
        df["priority_score"] = pd.to_numeric(df["priority_score"], errors="coerce").fillna(0)

    if "deadline_days" in df.columns:
        df["deadline_days"] = pd.to_numeric(df["deadline_days"], errors="coerce").fillna(0)

    return df
