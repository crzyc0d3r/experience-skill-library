"""The end-to-end experiment.

Four stages, each measured against the one before it:

    0. baseline     no library at all
    1. collect      roll out training tasks with randomised strategy switches
    2. distil       compress those trajectories into a hierarchical library
    3. evolve       mine residual validation failures for what distillation
                    could not see, then re-measure

Everything is seeded, so the numbers printed here reproduce exactly.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from agent.policy import BEHAVIOUR_NAMES, Behaviours, Trajectory, rollout
from envs.household import Task, generate_tasks
from skillbank.distill import AttributionDistiller
from skillbank.evolve import behaviours_from_context, evaluate, evolve, success_rate
from skillbank.retrieval import SkillRetriever
from skillbank.schema import SkillBank
from skillbank.tokens import ContextComparison, compare_context_cost


@dataclass
class PipelineResult:
    baseline_rate: float
    distilled_rate: float
    evolved_rate: float
    bank: SkillBank
    library_growth: List[int] = field(default_factory=list)
    evolution_history: List = field(default_factory=list)
    context: Optional[ContextComparison] = None
    training_trajectories: List[Trajectory] = field(default_factory=list)

    @property
    def absolute_gain(self) -> float:
        return self.evolved_rate - self.baseline_rate

    @property
    def relative_gain(self) -> float:
        if self.baseline_rate == 0:
            return float("inf")
        return (self.evolved_rate - self.baseline_rate) / self.baseline_rate


def collect_trajectories(
    tasks: Sequence[Task], seed: int = 0, samples_per_task: int = 3
) -> List[Trajectory]:
    """Roll out each task several times with randomly toggled strategy switches.

    The randomisation is the whole point: the distiller can only measure the
    lift of a switch if it has seen episodes both with and without it.  This is
    the offline stand-in for sampling rollouts from a stochastic policy.
    """
    rng = random.Random(seed)
    out: List[Trajectory] = []
    for task in tasks:
        for _ in range(samples_per_task):
            flags = {name: rng.random() < 0.5 for name in BEHAVIOUR_NAMES}
            out.append(rollout(task, Behaviours(**flags)))
    return out


def run(
    n_train: int = 120,
    n_validation: int = 60,
    seed: int = 7,
    retrieval_mode: str = "template",
    rounds: int = 2,
    max_steps: int = 12,
) -> PipelineResult:
    train_tasks = generate_tasks(n_train, seed=seed, max_steps=max_steps)
    validation_tasks = generate_tasks(n_validation, seed=seed + 1000, max_steps=max_steps)

    # -- 0. baseline: no skills at all ---------------------------------
    baseline = evaluate(validation_tasks, lambda task: Behaviours())
    baseline_rate = success_rate(baseline)

    # -- 1. collect experience -----------------------------------------
    training = collect_trajectories(train_tasks, seed=seed)

    # -- 2. distil ------------------------------------------------------
    bank = AttributionDistiller().distil(training)
    growth = [len(bank)]

    def behaviours_for(task: Task) -> Behaviours:
        retriever = SkillRetriever(bank, mode=retrieval_mode)
        context = retriever.retrieve(task.description, category=task.category)
        return behaviours_from_context(context.skills)

    distilled = evaluate(validation_tasks, behaviours_for)
    distilled_rate = success_rate(distilled)

    # -- 3. evolve ------------------------------------------------------
    history = evolve(
        bank,
        validation_tasks,
        behaviours_for,
        rounds=rounds,
        evidence_pool=training,
    )
    growth.extend(record.library_size for record in history)

    evolved = evaluate(validation_tasks, behaviours_for)
    evolved_rate = success_rate(evolved)

    # -- context accounting ---------------------------------------------
    sample_task = validation_tasks[0]
    retriever = SkillRetriever(bank, mode=retrieval_mode)
    retrieved = retriever.retrieve(sample_task.description, category=sample_task.category)
    same_category = [t for t in training if t.category == sample_task.category][:10]
    context = compare_context_cost(retrieved, same_category)

    return PipelineResult(
        baseline_rate=baseline_rate,
        distilled_rate=distilled_rate,
        evolved_rate=evolved_rate,
        bank=bank,
        library_growth=growth,
        evolution_history=history,
        context=context,
        training_trajectories=training,
    )


def format_report(result: PipelineResult) -> str:
    counts = result.bank.counts()
    lines = [
        "stage                       validation success rate",
        "--------------------------------------------------",
        f"0  no library                       {result.baseline_rate:6.1%}",
        f"1  distilled skills                 {result.distilled_rate:6.1%}",
        f"2  + recursive evolution            {result.evolved_rate:6.1%}",
        "",
        f"absolute gain: {result.absolute_gain:+.1%}   relative gain: {result.relative_gain:+.1%}",
        "",
        "library",
        "-------",
        f"  general skills        {counts['general']}",
        f"  task-specific skills  {counts['task_specific']}",
        f"  lessons from failure  {counts['mistakes']}",
        f"  total entries         {counts['total']}   (growth: "
        + " -> ".join(str(n) for n in result.library_growth)
        + ")",
    ]
    if result.context:
        lines += ["", "context cost for one task", "-------------------------", result.context.as_table()]
    if result.evolution_history:
        lines += ["", "evolution rounds", "----------------"]
        for record in result.evolution_history:
            added = ", ".join(record.skills_added) or "none"
            lines.append(
                f"  round {record.round_index}: success {record.validation_success_rate:6.1%}"
                f"  failures {record.failures:3d}  new skills: {added}"
            )
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover
    print(format_report(run()))
