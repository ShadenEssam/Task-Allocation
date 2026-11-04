import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import time
import sys
import os

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Task Allocation System",
    page_icon="🤖",
    layout="wide",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .agent-header {
        font-size: 1.3rem;
        font-weight: 600;
        color: #2c3e50;
        border-left: 4px solid #1f77b4;
        padding-left: 0.6rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: #f8f9fa;
        border-radius: 8px;
        padding: 1rem;
        border: 1px solid #e0e0e0;
    }
    .score-high   { color: #27ae60; font-weight: 600; }
    .score-medium { color: #f39c12; font-weight: 600; }
    .score-low    { color: #e74c3c; font-weight: 600; }
    .urgency-critical { background: #fdecea; color: #c0392b; padding: 2px 8px; border-radius: 4px; font-weight: 600; }
    .urgency-high     { background: #fef9e7; color: #d68910; padding: 2px 8px; border-radius: 4px; font-weight: 600; }
    .urgency-medium   { background: #eaf4fb; color: #1a5276; padding: 2px 8px; border-radius: 4px; font-weight: 600; }
    .urgency-low      { background: #eafaf1; color: #1e8449; padding: 2px 8px; border-radius: 4px; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ── Title ─────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🤖 Smart Task Allocation System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Multi-Agent Pipeline with PSO Optimization</div>', unsafe_allow_html=True)
st.divider()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=80)
    st.markdown("### ⚙️ Pipeline Configuration")

    n_particles = st.slider("PSO Particles", 20, 80, 40)
    n_iterations = st.slider("PSO Iterations", 50, 200, 100)
    skill_weight = st.slider("Skill Weight", 0.1, 0.8, 0.45)
    deadline_weight = st.slider("Deadline Weight", 0.1, 0.6, 0.35)
    workload_weight = round(1.0 - skill_weight - deadline_weight, 2)
    st.markdown(f"**Workload Weight (auto):** `{workload_weight}`")

    st.divider()
    st.markdown("### 📁 Data Files")
    st.markdown("- `tasks.csv`")
    st.markdown("- `team_members.csv`")
    st.markdown("- `jira_cleaned_final.csv`")
    st.markdown("- `task_categories_cleaned.csv`")

    run_btn = st.button("🚀 Run Pipeline", type="primary", use_container_width=True)

# ── Session state ─────────────────────────────────────────────────────────────
if "results" not in st.session_state:
    st.session_state.results = None

# ── Run pipeline ──────────────────────────────────────────────────────────────
if run_btn:
    try:
        # Add project root to path
        project_root = os.path.dirname(os.path.abspath(__file__))
        if project_root not in sys.path:
            sys.path.insert(0, project_root)

        from core.data_loader import (
            load_tasks,
            load_team_members,
            load_jira_tasks,
            load_skill_category_map,
        )
        from core.tools import SkillAgentTools
        from agents.skill_agent import SkillAgent
        from agents.workload_agent import WorkloadAgent
        from agents.priority_agent import PriorityAgent
        from agents.deadline_agent import DeadlineAgent
        from agents.optimization_agent import OptimizationAgent
        from dotenv import load_dotenv
        load_dotenv()

        # ── Load data ─────────────────────────────────────────────────────────
        with st.status("⏳ Running pipeline...", expanded=True) as status:

            st.write("📂 Loading data...")
            tasks_df     = load_tasks("./data/tasks.csv")
            team_df      = load_team_members("./data/team_members.csv")
            jira_df      = load_jira_tasks("./data/jira_cleaned_final.csv")
            skill_map_df = load_skill_category_map("./data/task_categories_cleaned.csv")

            tasks        = tasks_df.to_dict(orient="records")
            team_members = team_df.to_dict(orient="records")
            jira_tasks   = jira_df.to_dict(orient="records")
            skill_map    = skill_map_df.to_dict(orient="records")

            # ── Agents ────────────────────────────────────────────────────────
            tools              = SkillAgentTools(skill_map)
            skill_agent        = SkillAgent(tools_impl=tools)
            workload_agent     = WorkloadAgent()
            priority_agent     = PriorityAgent()
            deadline_agent     = DeadlineAgent()
            optimization_agent = OptimizationAgent(
                n_particles=n_particles,
                n_iterations=n_iterations,
                skill_weight=skill_weight,
                deadline_weight=deadline_weight,
                workload_weight=workload_weight,
            )

            # ── Priority Agent ────────────────────────────────────────────────
            st.write("🎯 Running Priority Agent...")
            priority_results  = priority_agent.evaluate_tasks(tasks)
            tasks_with_priority = []
            skill_results       = []

            for task, priority_result in zip(tasks, priority_results):
                task["priority_score"] = priority_result.get("priority_score", 0)
                task["priority_label"] = priority_result.get("priority_label", "")
                tasks_with_priority.append(task)

                # ── Skill Agent ───────────────────────────────────────────────
                st.write(f"🔍 Skill Agent: {task['task_name']}...")
                skill_result = skill_agent.evaluate_task(task=task, team_members=team_members)
                skill_results.append(skill_result)
                time.sleep(5)

            # ── Workload Agent ────────────────────────────────────────────────
            st.write("⚖️ Running Workload Agent...")
            workload_results = workload_agent.evaluate_members(
                team_members=team_members,
                jira_tasks=jira_tasks,
            )

            # ── Deadline Agent ────────────────────────────────────────────────
            deadline_results = []
            for task in tasks_with_priority:
                st.write(f"⏰ Deadline Agent: {task['task_name']}...")
                deadline_result = deadline_agent.evaluate_task(
                    task=task,
                    workload_results=workload_results,
                )
                deadline_results.append(deadline_result)
                time.sleep(5)

            # ── Optimization Agent ────────────────────────────────────────────
            st.write("🧬 Running PSO Optimization...")
            optimization_results = optimization_agent.optimize(
                tasks_with_priority=tasks_with_priority,
                workload_results=workload_results,
                deadline_results=deadline_results,
                skill_results=skill_results,
            )

            status.update(label="✅ Pipeline complete!", state="complete")

        # Store in session state
        st.session_state.results = {
            "priority":     priority_results,
            "skill":        skill_results,
            "workload":     workload_results,
            "deadline":     deadline_results,
            "optimization": optimization_results,
            "tasks":        tasks_with_priority,
            "team_members": team_members,
        }
        st.rerun()

    except Exception as e:
        st.error(f"❌ Pipeline failed: {e}")
        st.exception(e)

# ── Display results ───────────────────────────────────────────────────────────
if st.session_state.results:
    r = st.session_state.results

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🎯 Priority Agent",
        "🔍 Skill Agent",
        "⚖️ Workload Agent",
        "⏰ Deadline Agent",
        "🧬 Optimization",
    ])

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 1 — PRIORITY AGENT
    # ══════════════════════════════════════════════════════════════════════════
    with tab1:
        st.markdown('<div class="agent-header">🎯 Priority Agent Results</div>', unsafe_allow_html=True)
        st.caption("Assigns priority scores to tasks based on business impact and urgency.")

        rows = []
        for task in r["tasks"]:
            rows.append({
                "Task": task.get("task_name", ""),
                "Category": task.get("category", ""),
                "Priority Score": task.get("priority_score", 0),
                "Priority Label": task.get("priority_label", "").upper(),
                "Deadline (days)": task.get("deadline_days", 0),
            })

        df = pd.DataFrame(rows)

        # Color map for priority
        color_map = {
            "CRITICAL": "#e74c3c",
            "HIGH":     "#e67e22",
            "MEDIUM":   "#3498db",
            "LOW":      "#27ae60",
            "MINIMAL":  "#95a5a6",
        }

        col1, col2 = st.columns([2, 1])

        with col1:
            st.dataframe(
                df.style.apply(
                    lambda row: [
                        f"background-color: {color_map.get(row['Priority Label'], '#fff')}22"
                    ] * len(row),
                    axis=1,
                ),
                use_container_width=True,
                hide_index=True,
            )

        with col2:
            fig = px.bar(
                df,
                x="Priority Score",
                y="Task",
                orientation="h",
                color="Priority Label",
                color_discrete_map=color_map,
                title="Priority Scores",
            )
            fig.update_layout(height=350, showlegend=False)
            st.plotly_chart(fig, use_container_width=True, key="priority_bar")

        # Summary metrics
        st.divider()
        cols = st.columns(5)
        for i, label in enumerate(["CRITICAL", "HIGH", "MEDIUM", "LOW", "MINIMAL"]):
            count = len(df[df["Priority Label"] == label])
            cols[i].metric(label, count)

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 2 — SKILL AGENT
    # ══════════════════════════════════════════════════════════════════════════
    with tab2:
        st.markdown('<div class="agent-header">🔍 Skill Agent Results</div>', unsafe_allow_html=True)
        st.caption("Evaluates skill-task compatibility and ranks team members per task.")

        for result in r["skill"]:
            with st.expander(f"📋 {result['task_name']} — `{result['task_category']}`"):
                st.markdown(f"**Required Skills:** `{', '.join(result.get('required_skills', []))}`")
                st.markdown(f"*{result.get('explanation', '')}*")

                ranking = result.get("ranking", [])
                if ranking:
                    df_rank = pd.DataFrame([{
                        "Rank": i + 1,
                        "Member": m["member_name"],
                        "Primary Category": m.get("inferred_primary_category", ""),
                        "Category Match": "✅" if m.get("category_match") else "❌",
                        "Matched Skills": ", ".join(m.get("matched_skills", [])),
                        "Score": m["score"],
                        "Reason": m.get("reason", ""),
                    } for i, m in enumerate(ranking)])

                    col1, col2 = st.columns([2, 1])
                    with col1:
                        st.dataframe(df_rank, use_container_width=True, hide_index=True)
                    with col2:
                        fig = px.bar(
                            df_rank,
                            x="Score",
                            y="Member",
                            orientation="h",
                            color="Score",
                            color_continuous_scale="Blues",
                            title="Skill Scores",
                        )
                        fig.update_layout(height=300, showlegend=False)
                        st.plotly_chart(fig, use_container_width=True, key=f"skill_bar_{result['task_name']}")

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 3 — WORKLOAD AGENT
    # ══════════════════════════════════════════════════════════════════════════
    with tab3:
        st.markdown('<div class="agent-header">⚖️ Workload Agent Results</div>', unsafe_allow_html=True)
        st.caption("Evaluates current workload and availability of each team member.")

        workload = r["workload"]
        rows = []
        for name, data in workload.items():
            rows.append({
                "Member": name.title(),
                "Active Tasks": data.get("active_tasks_count", 0),
                "Max Capacity": int(data.get("max_capacity", 5)),
                "Load Ratio": round(data.get("load_ratio", 0), 2),
                "Complexity Factor": round(data.get("complexity_factor", 0), 2),
                "Workload Score": round(data.get("workload_score", 0), 1),
            })

        df_w = pd.DataFrame(rows).sort_values("Workload Score", ascending=False)

        col1, col2 = st.columns([1, 1])

        with col1:
            st.dataframe(df_w, use_container_width=True, hide_index=True)

        with col2:
            fig = go.Figure()
            fig.add_trace(go.Bar(
                name="Workload Score",
                x=df_w["Member"],
                y=df_w["Workload Score"],
                marker_color="#3498db",
            ))
            fig.add_trace(go.Bar(
                name="Load Ratio × 100",
                x=df_w["Member"],
                y=df_w["Load Ratio"] * 100,
                marker_color="#e74c3c",
            ))
            fig.update_layout(
                barmode="group",
                title="Workload Score vs Load Ratio",
                height=350,
                xaxis_tickangle=-30,
            )
            st.plotly_chart(fig, use_container_width=True,  key="workload_grouped_bar")

        # Load ratio gauge per member
        st.divider()
        st.markdown("**Load Ratio per Member**")
        cols = st.columns(len(rows))
        for i, row in enumerate(rows):
            with cols[i]:
                ratio = row["Load Ratio"]
                color = "🟢" if ratio < 0.5 else "🟡" if ratio < 0.8 else "🔴"
                st.metric(
                    label=row["Member"].split()[0],
                    value=f"{ratio:.0%}",
                    delta=f"{color}",
                )

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 4 — DEADLINE AGENT
    # ══════════════════════════════════════════════════════════════════════════
    with tab4:
        st.markdown('<div class="agent-header">⏰ Deadline Agent Results</div>', unsafe_allow_html=True)
        st.caption("Evaluates deadline feasibility and urgency per task and member.")

        urgency_colors = {
            "critical": "#e74c3c",
            "high":     "#e67e22",
            "medium":   "#3498db",
            "low":      "#27ae60",
        }

        for result in r["deadline"]:
            urgency = result["ranking"][0]["urgency_level"] if result.get("ranking") else "medium"
            color   = urgency_colors.get(urgency, "#3498db")

            with st.expander(
                f"📋 {result['task_name']} — "
                f"Deadline: {result['task_deadline']} days — "
                f"Urgency: {urgency.upper()}"
            ):
                st.markdown(f"*{result.get('explanation', '')}*")

                ranking = result.get("ranking", [])
                if ranking:
                    df_d = pd.DataFrame([{
                        "Member": m["member_name"].title(),
                        "Availability": m.get("availability", ""),
                        "Current Workload": m.get("current_workload", 0),
                        "Max Capacity": m.get("max_capacity", 0),
                        "Est. Completion": m.get("estimated_completion_time", ""),
                        "Can Meet Deadline": "✅" if m.get("can_meet_deadline") else "❌",
                        "Score": m.get("score", 0),
                        "Reason": m.get("reason", ""),
                    } for m in ranking])

                    col1, col2 = st.columns([2, 1])
                    with col1:
                        st.dataframe(df_d, use_container_width=True, hide_index=True)
                    with col2:
                        fig = px.bar(
                            df_d,
                            x="Score",
                            y="Member",
                            orientation="h",
                            color="Score",
                            color_continuous_scale="RdYlGn",
                            range_color=[0, 100],
                            title="Deadline Scores",
                        )
                        fig.update_layout(height=300, showlegend=False)
                        st.plotly_chart(fig, use_container_width=True, key=f"deadline_bar_{result['task_name']}")

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 5 — OPTIMIZATION RESULTS
    # ══════════════════════════════════════════════════════════════════════════
    with tab5:
        st.markdown('<div class="agent-header">🧬 PSO Optimization Results</div>', unsafe_allow_html=True)
        st.caption("Final task-member assignments optimized by Particle Swarm Optimization.")

        opt = r["optimization"]
        assignments = opt.get("assignments", [])
        workload_dist = opt.get("workload_distribution", {})
        convergence = opt.get("pso_convergence", {})
        weights = opt.get("optimization_weights", {})

        # ── PSO Convergence metrics ───────────────────────────────────────────
        st.markdown("#### 📈 PSO Convergence")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Initial Fitness", f"{convergence.get('initial_fitness', 0):.4f}")
        c2.metric("Final Fitness",   f"{convergence.get('final_fitness', 0):.4f}")
        c3.metric("Improvement",     f"{convergence.get('improvement', 0):.4f}",
                  delta=f"+{convergence.get('improvement', 0)*100:.2f}%")
        c4.metric("Iterations",      convergence.get("iterations", 0))

        # Weights
        st.markdown("#### ⚖️ Optimization Weights")
        wc1, wc2, wc3 = st.columns(3)
        wc1.metric("Skill Matching",      f"{weights.get('skill_matching', 0)*100:.0f}%")
        wc2.metric("Deadline Feasibility",f"{weights.get('deadline_feasibility', 0)*100:.0f}%")
        wc3.metric("Workload Balance",    f"{weights.get('workload_balance', 0)*100:.0f}%")

        st.divider()

        # ── Assignments table ─────────────────────────────────────────────────
        st.markdown("#### 📋 Final Task Assignments")

        df_assignments = pd.DataFrame([{
            "Task": a["task_name"],
            "Category": a["category"],
            "Assigned To": a["assigned_to"].title(),
            "Priority": a["priority_label"].upper(),
            "Urgency": a["urgency_level"].upper(),
            "Skill Score": a["scores"]["skill_score"],
            "Deadline Score": a["scores"]["deadline_score"],
            "Workload Score": a["scores"]["workload_score"],
            "Combined Score": a["scores"]["combined_score"],
        } for a in assignments])

        st.dataframe(df_assignments, use_container_width=True, hide_index=True)

        st.divider()

        # ── Score breakdown chart ─────────────────────────────────────────────
        st.markdown("#### 📊 Score Breakdown per Task")
        fig = go.Figure()
        tasks_names = [a["task_name"] for a in assignments]
        fig.add_trace(go.Bar(name="Skill",    x=tasks_names, y=[a["scores"]["skill_score"]    for a in assignments], marker_color="#3498db"))
        fig.add_trace(go.Bar(name="Deadline", x=tasks_names, y=[a["scores"]["deadline_score"] for a in assignments], marker_color="#e67e22"))
        fig.add_trace(go.Bar(name="Workload", x=tasks_names, y=[a["scores"]["workload_score"] for a in assignments], marker_color="#27ae60"))
        fig.update_layout(barmode="group", height=380, xaxis_tickangle=-30, title="Score Breakdown by Task")
        st.plotly_chart(fig, use_container_width=True, key="opt_score_breakdown")

        st.divider()

        # ── Workload distribution ─────────────────────────────────────────────
        st.markdown("#### 👥 Workload Distribution")
        col1, col2 = st.columns([1, 1])

        with col1:
            df_wd = pd.DataFrame([{
                "Member": m.title(),
                "Tasks Assigned": d["tasks_assigned"],
                "Workload Score": d["current_workload_score"],
            } for m, d in workload_dist.items()])
            st.dataframe(df_wd, use_container_width=True, hide_index=True)

        with col2:
            fig2 = px.pie(
                df_wd,
                names="Member",
                values="Tasks Assigned",
                title="Task Distribution",
                hole=0.4,
            )
            fig2.update_layout(height=320)
            st.plotly_chart(fig2, use_container_width=True,key="opt_pie")

        # ── Combined score chart ──────────────────────────────────────────────
        st.markdown("#### 🏆 Combined Score per Assignment")
        fig3 = px.bar(
            df_assignments.sort_values("Combined Score", ascending=True),
            x="Combined Score",
            y="Task",
            orientation="h",
            color="Combined Score",
            color_continuous_scale="Blues",
            range_color=[0, 100],
            title="Final Combined Score per Task",
        )
        fig3.update_layout(height=380)
        st.plotly_chart(fig3, use_container_width=True,key="opt_combined_score")

else:
    # ── Empty state ───────────────────────────────────────────────────────────
    st.info("👈 Configure the pipeline in the sidebar and click **Run Pipeline** to start.")

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.markdown("### 🎯\n**Priority**\nAgent")
    col2.markdown("### 🔍\n**Skill**\nAgent")
    col3.markdown("### ⚖️\n**Workload**\nAgent")
    col4.markdown("### ⏰\n**Deadline**\nAgent")
    col5.markdown("### 🧬\n**PSO**\nOptimizer")