from __future__ import annotations

import random
from typing import Any, Dict, List, Tuple


# ==============================================================================
# PSO CORE
# ==============================================================================

class Particle:
    """Single PSO particle representing one possible task-member assignment."""

    def __init__(
        self,
        n_tasks: int,
        n_members: int,
        skill_matrix: List[List[float]] = None,
    ):
        self.n_tasks = n_tasks
        self.n_members = n_members

        # ── Skill-biased initialization ───────────────────────────────────────
        # WHY: pure random init causes all particles to collapse to the same
        # assignment after repair (best skilled member wins every time),
        # leaving PSO nothing to explore → improvement = 0.0.
        #
        # WITH skill-biased init: particles start spread across skilled members,
        # giving PSO a diverse but valid population to evolve from.
        # ─────────────────────────────────────────────────────────────────────
        self.position: List[float] = []

        for t in range(n_tasks):
            if skill_matrix is not None:
                scores = skill_matrix[t]
                total = sum(scores)
                if total > 0:
                    weights = [s / total for s in scores]
                    chosen = random.choices(range(n_members), weights=weights)[0]
                    self.position.append(float(chosen) + random.uniform(0, 0.99))
                else:
                    self.position.append(random.uniform(0, n_members))
            else:
                self.position.append(random.uniform(0, n_members))

        self.velocity: List[float] = [
            random.uniform(-1, 1) for _ in range(n_tasks)
        ]

        self.best_position: List[float] = self.position[:]
        self.best_fitness: float = -float("inf")

    def decode(self) -> List[int]:
        """Convert continuous position to discrete member indices."""
        return [
            min(int(abs(p)) % self.n_members, self.n_members - 1)
            for p in self.position
        ]


def _encode_assignment(assignment: List[int]) -> List[float]:
    """
    Encode a repaired discrete assignment back to continuous positions.

    WHY THIS EXISTS:
    Without this, PSO stores the UNREPAIRED position as personal/global best.
    This means particles learn from a position that does NOT represent
    the actual good solution — they learn from the broken version instead.

    With encoding: after repair produces a good assignment,
    we convert it back to a valid continuous position so PSO
    learns from the ACTUAL solution that scored well.

    Example:
        assignment = [2, 0, 5]  ← repaired, valid, high fitness
        encoded    = [2.1, 0.1, 5.1]  ← stored as best_position
        PSO learns from this instead of the original broken position
    """
    return [float(a) + 0.1 for a in assignment]


class PSO:
    """
    Particle Swarm Optimization for task allocation.

    Optimizes THREE objectives simultaneously:
    1. Maximize Skill Match        → right person for the job
    2. Minimize Workload Imbalance → fair distribution
    3. Minimize Deadline Violations → urgent tasks to available members

    Key design decisions:
    - Skill-biased initialization  : particles start near skilled members
    - Probabilistic repair operator: maintains exploration diversity
    - Repaired position encoding   : PSO learns from actual valid solutions
    - True initial fitness tracking: convergence measurement is accurate
    - Overload penalty             : discourages assigning too many tasks to one member
    - Random mutation (5%)         : prevents stagnation in discrete space
    - Global best pre-initialized  : avoids IndexError on first iteration
    """

    def __init__(
        self,
        n_particles: int = 40,
        n_iterations: int = 100,
        w: float = 0.7,
        c1: float = 1.5,
        c2: float = 1.5,
        skill_weight: float = 0.45,
        deadline_weight: float = 0.35,
        workload_weight: float = 0.20,
        mutation_rate: float = 0.05,     # reduced from 0.1 — too high causes random search
        overload_penalty: float = 0.10,
    ):
        self.n_particles = n_particles
        self.n_iterations = n_iterations
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.skill_weight = skill_weight
        self.deadline_weight = deadline_weight
        self.workload_weight = workload_weight
        self.mutation_rate = mutation_rate
        self.overload_penalty = overload_penalty

    # ──────────────────────────────────────────────────────────────────────────
    # PROBABILISTIC REPAIR OPERATOR
    # ──────────────────────────────────────────────────────────────────────────

    def _repair(
        self,
        assignment: List[int],
        skill_matrix: List[List[float]],
    ) -> List[int]:
        """
        Probabilistic repair operator.

        WHY PROBABILISTIC instead of deterministic (always best member):
        - Deterministic repair snaps ALL particles to the same best member
        - This kills exploration — swarm collapses to one solution immediately
        - Probabilistic repair picks from skilled members weighted by score
        - Skilled members are preferred but not always chosen → maintains diversity

        If ALL members have 0 skill for a task (data gap):
        - Keep original assignment — PSO cannot fix missing data
        """
        repaired = assignment[:]
        n_members = len(skill_matrix[0]) if skill_matrix else 0

        for t, m in enumerate(repaired):
            if skill_matrix[t][m] == 0.0:
                valid_members = [
                    i for i in range(n_members)
                    if skill_matrix[t][i] > 0.0
                ]
                if valid_members:
                    scores = [skill_matrix[t][i] for i in valid_members]
                    total = sum(scores)
                    weights = [s / total for s in scores]
                    repaired[t] = random.choices(valid_members, weights=weights)[0]

        return repaired

    # ──────────────────────────────────────────────────────────────────────────
    # FITNESS FUNCTION
    # ──────────────────────────────────────────────────────────────────────────

    def _fitness(
        self,
        assignment: List[int],
        tasks: List[str],
        members: List[str],
        skill_matrix: List[List[float]],
        deadline_matrix: List[List[float]],
        workload_scores: List[float],
        urgency_levels: List[str],
    ) -> float:
        """Compute fitness of an assignment. Higher = better."""

        n_tasks = len(tasks)
        n_members = len(members)

        # ── 1. Skill score ────────────────────────────────────────────────────
        skill_score = sum(
            skill_matrix[t][assignment[t]] for t in range(n_tasks)
        ) / (n_tasks * 100)

        # ── 2. Deadline score ─────────────────────────────────────────────────
        URGENCY_MULTIPLIER = {
            "critical": 2.0,
            "high": 1.5,
            "medium": 1.0,
            "low": 0.8,
        }
        deadline_total = 0.0
        for t in range(n_tasks):
            m = assignment[t]
            base = deadline_matrix[t][m] / 100
            multiplier = URGENCY_MULTIPLIER.get(urgency_levels[t], 1.0)
            deadline_total += base * multiplier

        max_deadline = sum(URGENCY_MULTIPLIER.get(u, 1.0) for u in urgency_levels)
        deadline_score = deadline_total / max_deadline if max_deadline > 0 else 0.0

        # ── 3. Workload score with overload penalty ───────────────────────────
        task_counts = [0] * n_members
        for m in assignment:
            task_counts[m] += 1

        workload_penalty = 0.0
        for t in range(n_tasks):
            m = assignment[t]
            availability = workload_scores[m] / 100
            workload_penalty += availability

        workload_score = workload_penalty / n_tasks

        # Fairness: penalize uneven distribution
        if n_tasks > 0:
            avg = n_tasks / n_members
            variance = sum((c - avg) ** 2 for c in task_counts) / n_members
            max_variance = n_tasks ** 2
            fairness = 1.0 - (variance / max_variance) if max_variance > 0 else 1.0
        else:
            fairness = 1.0

        workload_combined = (workload_score * 0.6) + (fairness * 0.4)

        # ── Overload penalty ──────────────────────────────────────────────────
        # WHY: without this, a highly skilled member always wins regardless
        # of how many tasks they already have.
        if n_tasks > 0:
            avg = n_tasks / n_members
            for count in task_counts:
                if count > avg:
                    workload_combined -= self.overload_penalty * (count - avg)

        workload_combined = max(0.0, min(1.0, workload_combined))

        # ── Final weighted fitness ────────────────────────────────────────────
        return (
            self.skill_weight * skill_score
            + self.deadline_weight * deadline_score
            + self.workload_weight * workload_combined
        )

    # ──────────────────────────────────────────────────────────────────────────
    # MAIN OPTIMIZE
    # ──────────────────────────────────────────────────────────────────────────

    def optimize(
        self,
        tasks: List[str],
        members: List[str],
        skill_matrix: List[List[float]],
        deadline_matrix: List[List[float]],
        workload_scores: List[float],
        urgency_levels: List[str],
    ) -> Tuple[List[int], float, List[float]]:
        """
        Run PSO and return best assignment.

        Returns:
            best_assignment : List of member indices per task
            best_fitness    : Final fitness score
            fitness_history : Fitness per iteration (for convergence analysis)
        """
        n_tasks = len(tasks)
        n_members = len(members)

        # ── Initialize particles with skill-biased positions ──────────────────
        particles = [
            Particle(n_tasks, n_members, skill_matrix=skill_matrix)
            for _ in range(self.n_particles)
        ]

        # ── Initialize global best from first particle ────────────────────────
        # Done BEFORE the loop to avoid IndexError on global_best_position[d]
        first_raw = particles[0].decode()
        first_assignment = self._repair(first_raw, skill_matrix)
        global_best_fitness: float = self._fitness(
            first_assignment, tasks, members,
            skill_matrix, deadline_matrix, workload_scores, urgency_levels,
        )
        # ── FIX: store ENCODED repaired position, not raw position ────────────
        # WHY: PSO must learn from the actual valid solution, not the broken one
        global_best_position: List[float] = _encode_assignment(first_assignment)

        # ── FIX: record TRUE initial fitness before any iteration ─────────────
        # WHY: fitness_history[0] used to be after iteration 1, not before it.
        # This made improvement appear smaller than it actually was.
        fitness_history: List[float] = [global_best_fitness]

        for iteration in range(self.n_iterations):

            # ── Evaluate all particles ────────────────────────────────────────
            for particle in particles:
                raw_assignment = particle.decode()
                assignment = self._repair(raw_assignment, skill_matrix)

                fitness = self._fitness(
                    assignment, tasks, members,
                    skill_matrix, deadline_matrix, workload_scores, urgency_levels,
                )

                # ── FIX: store encoded repaired position as personal best ──────
                # WHY: particle must learn from the valid repaired solution,
                # not from the unrepaired position that may have been broken
                if fitness > particle.best_fitness:
                    particle.best_fitness = fitness
                    particle.best_position = _encode_assignment(assignment)

                # ── FIX: store encoded repaired position as global best ────────
                if fitness > global_best_fitness:
                    global_best_fitness = fitness
                    global_best_position = _encode_assignment(assignment)

            # ── Update velocities and positions ───────────────────────────────
            for particle in particles:
                for d in range(n_tasks):
                    r1 = random.random()
                    r2 = random.random()

                    cognitive = self.c1 * r1 * (
                        particle.best_position[d] - particle.position[d]
                    )
                    social = self.c2 * r2 * (
                        global_best_position[d] - particle.position[d]
                    )

                    particle.velocity[d] = (
                        self.w * particle.velocity[d] + cognitive + social
                    )
                    particle.velocity[d] = max(
                        -n_members, min(n_members, particle.velocity[d])
                    )

                    particle.position[d] += particle.velocity[d]

                    # ── Random mutation (5%) ──────────────────────────────────
                    # WHY: PSO in discrete spaces suffers from stagnation.
                    # Small random reset kicks particles out of local optima.
                    # Kept at 5% (not 10%) — too high causes random search behavior.
                    if random.random() < self.mutation_rate:
                        particle.position[d] = random.uniform(0, n_members)

                    particle.position[d] = max(
                        0, min(n_members - 0.001, particle.position[d])
                    )

            fitness_history.append(global_best_fitness)

        # ── Decode and repair final best solution ─────────────────────────────
        best_particle = Particle(n_tasks, n_members)
        best_particle.position = global_best_position
        best_assignment = self._repair(best_particle.decode(), skill_matrix)

        return best_assignment, global_best_fitness, fitness_history


# ==============================================================================
# OPTIMIZATION AGENT
# ==============================================================================

class OptimizationAgent:
    """
    Optimization Agent — Final decision maker in the Smart Task Allocation System.

    Responsibility:
    - Receive outputs from Priority, Workload, Deadline, and Skill Agents
    - Build score matrices
    - Run PSO to find optimal assignment
    - Return final task-member assignments with full justification

    Optimizes:
    - Maximize Skill Matching      (weight: 45%)
    - Minimize Deadline Violations (weight: 35%)
    - Minimize Workload Imbalance  (weight: 20%)
    """

    def __init__(
        self,
        n_particles: int = 40,
        n_iterations: int = 100,
        skill_weight: float = 0.45,
        deadline_weight: float = 0.35,
        workload_weight: float = 0.20,
        mutation_rate: float = 0.05,
        overload_penalty: float = 0.15,
    ):
        self.pso = PSO(
            n_particles=n_particles,
            n_iterations=n_iterations,
            skill_weight=skill_weight,
            deadline_weight=deadline_weight,
            workload_weight=workload_weight,
            mutation_rate=mutation_rate,
            overload_penalty=overload_penalty,
        )

    def optimize(
        self,
        tasks_with_priority: List[Dict[str, Any]],
        workload_results: Dict[str, Any],
        deadline_results: List[Dict[str, Any]],
        skill_results: List[Dict[str, Any]],
    ) -> Dict[str, Any]:

        # ── Extract members ───────────────────────────────────────────────────
        members = list(workload_results.keys())
        n_members = len(members)
        n_tasks = len(tasks_with_priority)

        if n_members == 0 or n_tasks == 0:
            return {"error": "No members or tasks provided"}

        # ── Task names ────────────────────────────────────────────────────────
        task_names = [
            str(t.get("task_name", f"Task {i}"))
            for i, t in enumerate(tasks_with_priority)
        ]

        # ── Build lookup maps ─────────────────────────────────────────────────
        deadline_map: Dict[str, Dict] = {
            str(r.get("task_name", "")).strip().lower(): r
            for r in deadline_results
        }
        skill_map: Dict[str, Dict] = {
            str(r.get("task_name", "")).strip().lower(): r
            for r in skill_results
        }

        # ── Workload scores vector ────────────────────────────────────────────
        workload_scores: List[float] = [
            float(workload_results[m].get("workload_score", 0.0))
            for m in members
        ]

        # ── Urgency levels per task ───────────────────────────────────────────
        urgency_levels: List[str] = []
        for task_name in task_names:
            d_result = deadline_map.get(task_name.strip().lower(), {})
            ranking = d_result.get("ranking", [])
            urgency = ranking[0].get("urgency_level", "medium") if ranking else "medium"
            urgency_levels.append(urgency)

        # ── Build skill matrix [n_tasks x n_members] ─────────────────────────
        skill_matrix: List[List[float]] = []
        for task_name in task_names:
            s_result = skill_map.get(task_name.strip().lower(), {})
            ranking = s_result.get("ranking", [])
            member_skill: Dict[str, float] = {
                str(r.get("member_name", "")).strip().lower(): float(r.get("score", 0.0))
                for r in ranking
            }
            row = [member_skill.get(m.strip().lower(), 0.0) for m in members]
            skill_matrix.append(row)

        # ── Build deadline matrix [n_tasks x n_members] ──────────────────────
        deadline_matrix: List[List[float]] = []
        for task_name in task_names:
            d_result = deadline_map.get(task_name.strip().lower(), {})
            ranking = d_result.get("ranking", [])
            member_deadline: Dict[str, float] = {
                str(r.get("member_name", "")).strip().lower(): float(r.get("score", 0.0))
                for r in ranking
            }
            row = [member_deadline.get(m.strip().lower(), 0.0) for m in members]
            deadline_matrix.append(row)

        # ── Run PSO ───────────────────────────────────────────────────────────
        best_assignment, best_fitness, fitness_history = self.pso.optimize(
            tasks=task_names,
            members=members,
            skill_matrix=skill_matrix,
            deadline_matrix=deadline_matrix,
            workload_scores=workload_scores,
            urgency_levels=urgency_levels,
        )

        # ── Build results ─────────────────────────────────────────────────────
        assignments = []
        member_task_count: Dict[str, int] = {m: 0 for m in members}

        for t, member_idx in enumerate(best_assignment):
            task_name = task_names[t]
            assigned_member = members[member_idx]
            member_task_count[assigned_member] += 1

            task_info = tasks_with_priority[t]
            s_score = skill_matrix[t][member_idx]
            d_score = deadline_matrix[t][member_idx]
            w_score = workload_scores[member_idx]
            urgency = urgency_levels[t]

            combined = (
                self.pso.skill_weight * (s_score / 100)
                + self.pso.deadline_weight * (d_score / 100)
                + self.pso.workload_weight * (w_score / 100)
            ) * 100

            assignments.append({
                "task_name": task_name,
                "category": str(task_info.get("category", "")),
                "priority_score": task_info.get("priority_score", 0),
                "priority_label": task_info.get("priority_label", ""),
                "deadline_days": task_info.get("deadline_days", 0),
                "urgency_level": urgency,
                "assigned_to": assigned_member,
                "scores": {
                    "skill_score": round(s_score, 1),
                    "deadline_score": round(d_score, 1),
                    "workload_score": round(w_score, 1),
                    "combined_score": round(combined, 1),
                },
                "weights_used": {
                    "skill": self.pso.skill_weight,
                    "deadline": self.pso.deadline_weight,
                    "workload": self.pso.workload_weight,
                },
            })

        # ── Workload distribution summary ─────────────────────────────────────
        workload_distribution = {
            m: {
                "tasks_assigned": member_task_count[m],
                "current_workload_score": round(workload_scores[members.index(m)], 1),
            }
            for m in members
        }

        # ── PSO convergence info (higher precision) ───────────────────────────
        convergence = {
            "initial_fitness": round(fitness_history[0], 8),
            "final_fitness": round(best_fitness, 8),
            "improvement": round(best_fitness - fitness_history[0], 8),
            "iterations": len(fitness_history) - 1,  # exclude the pre-loop initial
        }

        return {
            "assignments": assignments,
            "workload_distribution": workload_distribution,
            "pso_convergence": convergence,
            "optimization_weights": {
                "skill_matching": self.pso.skill_weight,
                "deadline_feasibility": self.pso.deadline_weight,
                "workload_balance": self.pso.workload_weight,
            },
        }