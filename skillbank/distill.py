"""Turn raw trajectories into skills and mistakes.

This is the step that replaces "store every trajectory and hope retrieval finds
the useful one".  A trajectory is long, mostly redundant, and specific to one
episode; a skill is one sentence that generalises.

Two distillers are provided behind a common interface:

* `AttributionDistiller` (default) -- measures, for every strategy switch, the
  success rate of episodes where it was on against episodes where it was off.
  A switch whose lift clears a threshold *everywhere* becomes a general skill;
  a switch that only pays off inside one category becomes a task-specific
  skill; a switch whose absence dominates the failures becomes a mistake.
  Deterministic, offline, and auditable -- every emitted skill carries the
  counts that produced it in its `support` field.

* `LLMDistiller` -- the same contract, but delegating the summarisation to a
  chat model.  It is a thin, optional adapter: it reads its key from the
  `SKILL_DISTILLER_API_KEY` environment variable and is never exercised by the
  test suite.  Use it when you want prose skills written in the model's words
  rather than templated from statistics.

Both return a `SkillBank`, so the rest of the pipeline does not care which ran.
"""

from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Protocol, Sequence

from agent.policy import BEHAVIOUR_DESCRIPTIONS, BEHAVIOUR_NAMES, Trajectory

from .schema import Mistake, Skill, SkillBank

#: Minimum success-rate difference (on-minus-off) for a switch to earn a skill.
DEFAULT_LIFT_THRESHOLD = 0.08
#: Minimum episodes on each side of the comparison before a lift is trusted.
DEFAULT_MIN_SUPPORT = 8
#: A switch whose *global* lift clears this is promoted to a general skill.
GENERAL_LIFT_THRESHOLD = 0.10


class Distiller(Protocol):
    def distil(self, trajectories: Sequence[Trajectory]) -> SkillBank: ...


@dataclass
class _Cell:
    on_success: int = 0
    on_total: int = 0
    off_success: int = 0
    off_total: int = 0

    def observe(self, active: bool, success: bool) -> None:
        if active:
            self.on_total += 1
            self.on_success += int(success)
        else:
            self.off_total += 1
            self.off_success += int(success)

    @property
    def on_rate(self) -> float:
        return self.on_success / self.on_total if self.on_total else 0.0

    @property
    def off_rate(self) -> float:
        return self.off_success / self.off_total if self.off_total else 0.0

    @property
    def lift(self) -> float:
        return self.on_rate - self.off_rate

    @property
    def trustworthy(self) -> bool:
        return self.on_total >= DEFAULT_MIN_SUPPORT and self.off_total >= DEFAULT_MIN_SUPPORT

    def as_support(self) -> Dict[str, float]:
        return {
            "on_success_rate": round(self.on_rate, 3),
            "off_success_rate": round(self.off_rate, 3),
            "lift": round(self.lift, 3),
            "episodes_on": self.on_total,
            "episodes_off": self.off_total,
        }


class AttributionDistiller:
    """Statistical credit assignment over the strategy switches."""

    def __init__(
        self,
        lift_threshold: float = DEFAULT_LIFT_THRESHOLD,
        general_threshold: float = GENERAL_LIFT_THRESHOLD,
    ) -> None:
        self.lift_threshold = lift_threshold
        self.general_threshold = general_threshold

    # -- statistics ------------------------------------------------------

    @staticmethod
    def _tabulate(
        trajectories: Sequence[Trajectory],
    ) -> tuple[Dict[str, _Cell], Dict[str, Dict[str, _Cell]]]:
        overall: Dict[str, _Cell] = defaultdict(_Cell)
        per_category: Dict[str, Dict[str, _Cell]] = defaultdict(lambda: defaultdict(_Cell))
        for traj in trajectories:
            for name in BEHAVIOUR_NAMES:
                active = bool(traj.behaviours.get(name))
                overall[name].observe(active, traj.success)
                per_category[traj.category][name].observe(active, traj.success)
        return dict(overall), {k: dict(v) for k, v in per_category.items()}

    # -- distillation ----------------------------------------------------

    def distil(self, trajectories: Sequence[Trajectory]) -> SkillBank:
        bank = SkillBank()
        if not trajectories:
            return bank

        overall, per_category = self._tabulate(trajectories)
        promoted: set = set()

        # 1. Successes that generalise everywhere -> general skills.
        for name in BEHAVIOUR_NAMES:
            cell = overall.get(name)
            if cell is None or not cell.trustworthy:
                continue
            if cell.lift < self.general_threshold:
                continue
            bank.add_skill(
                Skill(
                    skill_id=bank.next_id("gen"),
                    title=_title_for(name),
                    principle=BEHAVIOUR_DESCRIPTIONS[name],
                    when_to_apply="Every task, regardless of category.",
                    behaviour=name,
                    support=cell.as_support(),
                )
            )
            promoted.add(name)

        # 2. Switches that only pay off inside a category -> task-specific.
        for category in sorted(per_category):
            for name in BEHAVIOUR_NAMES:
                if name in promoted:
                    continue
                cell = per_category[category].get(name)
                if cell is None or not cell.trustworthy:
                    continue
                if cell.lift < self.lift_threshold:
                    continue
                bank.add_skill(
                    Skill(
                        skill_id=bank.next_id(_prefix(category)),
                        title=_title_for(name),
                        principle=BEHAVIOUR_DESCRIPTIONS[name],
                        when_to_apply=f"Tasks in the '{category}' family.",
                        behaviour=name,
                        support=cell.as_support(),
                    ),
                    category=category,
                )

        # 3. Failures -> lessons, grouped by the signature the policy recorded.
        failures = [t for t in trajectories if not t.success and t.failure_signature]
        signature_counts: Dict[str, int] = defaultdict(int)
        for traj in failures:
            signature_counts[traj.failure_signature] += 1
        for signature, count in sorted(signature_counts.items(), key=lambda kv: -kv[1]):
            if count < 2:
                continue
            lesson = FAILURE_LESSONS.get(signature)
            if lesson is None:
                continue
            bank.add_mistake(
                Mistake(
                    mistake_id=bank.next_id("mis"),
                    description=lesson["description"],
                    why_it_happens=lesson["why"],
                    how_to_avoid=lesson["avoid"],
                    support={"episodes": count, "share_of_failures": round(count / len(failures), 3)},
                )
            )

        bank.metadata = {
            "distiller": "attribution",
            "trajectories_analysed": len(trajectories),
            "successes": sum(1 for t in trajectories if t.success),
            "failures": len(trajectories) - sum(1 for t in trajectories if t.success),
            "lift_threshold": self.lift_threshold,
            "general_threshold": self.general_threshold,
            "task_distribution": {
                cat: sum(1 for t in trajectories if t.category == cat) for cat in sorted(per_category)
            },
        }
        return bank


class LLMDistiller:
    """Optional adapter that asks a chat model to write the skills.

    Nothing in this repository requires it, and no key is bundled.  Set
    `SKILL_DISTILLER_API_KEY` in your environment and pass a `call_model`
    callable that takes a prompt string and returns the model's reply.
    """

    PROMPT_TEMPLATE = (
        "You are compiling a reusable skill library for an agent.\n"
        "Below are {n} trajectories, each marked SUCCESS or FAILURE.\n"
        "Write at most {max_skills} skills. Turn successes into strategic "
        "patterns and failures into concise lessons.\n"
        "Reply as JSON matching this schema: "
        '{{"general_skills": [{{"title": ..., "principle": ..., "when_to_apply": ...}}], '
        '"common_mistakes": [{{"description": ..., "why_it_happens": ..., "how_to_avoid": ...}}]}}\n\n'
        "{body}"
    )

    def __init__(self, call_model=None, max_skills: int = 12) -> None:
        self.call_model = call_model
        self.max_skills = max_skills

    def build_prompt(self, trajectories: Sequence[Trajectory]) -> str:
        body = "\n\n".join(_render_trajectory(t) for t in trajectories)
        return self.PROMPT_TEMPLATE.format(
            n=len(trajectories), max_skills=self.max_skills, body=body
        )

    def distil(self, trajectories: Sequence[Trajectory]) -> SkillBank:
        if self.call_model is None:
            raise RuntimeError(
                "LLMDistiller needs a `call_model` callable. Provide one and set "
                "SKILL_DISTILLER_API_KEY in your environment."
            )
        if not os.environ.get("SKILL_DISTILLER_API_KEY"):
            raise RuntimeError("SKILL_DISTILLER_API_KEY is not set.")
        import json

        raw = json.loads(self.call_model(self.build_prompt(trajectories)))
        bank = SkillBank()
        for entry in raw.get("general_skills", []):
            bank.add_skill(
                Skill(
                    skill_id=bank.next_id("gen"),
                    title=entry["title"],
                    principle=entry["principle"],
                    when_to_apply=entry.get("when_to_apply", ""),
                )
            )
        for entry in raw.get("common_mistakes", []):
            bank.add_mistake(
                Mistake(
                    mistake_id=bank.next_id("mis"),
                    description=entry["description"],
                    why_it_happens=entry.get("why_it_happens", ""),
                    how_to_avoid=entry.get("how_to_avoid", ""),
                )
            )
        bank.metadata = {"distiller": "llm", "trajectories_analysed": len(trajectories)}
        return bank


# --------------------------------------------------------------------------
# Templates
# --------------------------------------------------------------------------

_TITLES: Dict[str, str] = {
    "systematic_search": "Systematic Exploration",
    "open_containers": "Open Before Concluding Absent",
    "preconditions_first": "Satisfy Preconditions While Holding",
    "respect_inventory": "Check Your Hands First",
    "use_location_prior": "Search Likely Places First",
}

FAILURE_LESSONS: Dict[str, Dict[str, str]] = {
    "never_opened_container": {
        "description": "Concluding an object is absent without opening closed containers.",
        "why": "Closed cabinets, drawers, fridges and microwaves hide their contents entirely.",
        "avoid": "Open every closed container you stand at before moving on.",
    },
    "object_never_found": {
        "description": "Exhausting the step budget before locating the target object.",
        "why": "An unordered sweep revisits locations it has already cleared.",
        "avoid": "Track which locations you have inspected and search likely places first.",
    },
    "found_but_undelivered": {
        "description": "Holding the target object when the episode ends.",
        "why": "Too many steps were spent searching, leaving none for the delivery leg.",
        "avoid": "Budget for the return trip: find the object in the first half of the episode.",
    },
    "precondition_never_applied": {
        "description": "Delivering an object that still needs cleaning, heating or cooling.",
        "why": "The delivery step was taken before the state change, forcing a costly retake.",
        "avoid": "Apply every required state change while the object is still in hand.",
    },
    "budget_lost_to_invalid_actions": {
        "description": "Spending the budget on actions that cannot apply.",
        "why": "Taking with full hands, or processing away from the right station, still costs a step.",
        "avoid": "Verify the preconditions of an action before issuing it.",
    },
}


def _title_for(behaviour: str) -> str:
    return _TITLES.get(behaviour, behaviour.replace("_", " ").title())


def _prefix(category: str) -> str:
    return category.split("_")[0][:3]


def _render_trajectory(traj: Trajectory, max_steps: int = 12) -> str:
    head = (
        f"### {traj.task_id} [{traj.category}] "
        f"{'SUCCESS' if traj.success else 'FAILURE'} in {traj.steps} steps"
    )
    lines = [f"  {a} -> {o}" for a, o in traj.transitions[:max_steps]]
    if len(traj.transitions) > max_steps:
        lines.append(f"  ... {len(traj.transitions) - max_steps} more steps")
    return "\n".join([head, *lines])


def render_trajectories(trajectories: Sequence[Trajectory], max_steps: int = 12) -> str:
    """Public helper -- also used by the context-cost comparison."""
    return "\n\n".join(_render_trajectory(t, max_steps) for t in trajectories)
