"""Recursive skill evolution.

Distillation is a one-shot compression of the trajectories you already have.
It cannot invent knowledge those trajectories do not contain.  Evolution closes
that gap: run the current library on a held-out validation split, group whatever
still fails, and mine the *successful* episodes for information that the
attribution analysis structurally could not see.

The attribution distiller can only answer "does switch X help?".  It cannot
answer "where should the agent look first?", because that is not a binary
switch -- it is an ordering, and the evidence for it lives in the `found_at`
field of successful trajectories rather than in their success flag.

So the evolution step mines exactly that: per category, the empirical
distribution of where the target object was actually found, emitted as a
task-specific skill carrying an ordered location list as its payload.  The
policy reads that payload through `Behaviours.location_prior`.

Because the library co-evolves with the policy, the loop can be run more than
once: each round re-evaluates with the enlarged library, so a skill added in
round *n* changes which failures round *n+1* sees.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

from agent.policy import Behaviours, Trajectory, rollout
from envs.household import Task

from .schema import Mistake, Skill, SkillBank

#: How many successful episodes a category needs before its location prior is
#: trusted enough to become a skill.
MIN_EVIDENCE = 4


@dataclass
class EvolutionRound:
    """What one pass of the loop changed."""

    round_index: int
    validation_success_rate: float
    failures: int
    failure_signatures: Dict[str, int]
    skills_added: List[str] = field(default_factory=list)
    mistakes_added: List[str] = field(default_factory=list)
    library_size: int = 0


def behaviours_from_context(skills: Sequence[Skill], base: Optional[Behaviours] = None) -> Behaviours:
    """Translate retrieved skills into the policy's strategy switches.

    This is the seam where "text in the prompt" becomes "a different policy".
    With a real LLM agent this function disappears -- the model reads the text
    and behaves differently on its own.
    """
    base = base or Behaviours()
    flags = base.as_flags()
    prior = dict(base.location_prior)
    for skill in skills:
        if skill.behaviour:
            flags[skill.behaviour] = True
        if skill.payload:
            category = skill.support.get("category")
            if category:
                prior[category] = list(skill.payload)
                # A prior is useless unless the agent is told to trust it.
                flags["use_location_prior"] = True
    return Behaviours(**flags, location_prior=prior)


def evaluate(
    tasks: Sequence[Task],
    behaviours_for: Callable[[Task], Behaviours],
) -> List[Trajectory]:
    """Roll out every task with whatever behaviours the caller derives for it."""
    return [rollout(task, behaviours_for(task)) for task in tasks]


def success_rate(trajectories: Sequence[Trajectory]) -> float:
    if not trajectories:
        return 0.0
    return sum(1 for t in trajectories if t.success) / len(trajectories)


def mine_location_priors(trajectories: Sequence[Trajectory]) -> Dict[str, List[str]]:
    """Per category, order locations by how often the target was found there."""
    tally: Dict[str, Counter] = defaultdict(Counter)
    for traj in trajectories:
        if traj.success and traj.found_at:
            tally[traj.category][traj.found_at] += 1
    priors: Dict[str, List[str]] = {}
    for category, counter in tally.items():
        if sum(counter.values()) < MIN_EVIDENCE:
            continue
        priors[category] = [loc for loc, _ in counter.most_common()]
    return priors


def evolve(
    bank: SkillBank,
    validation_tasks: Sequence[Task],
    behaviours_for: Callable[[Task], Behaviours],
    rounds: int = 2,
    evidence_pool: Optional[Sequence[Trajectory]] = None,
) -> List[EvolutionRound]:
    """Run the co-evolution loop, mutating `bank` in place.

    `behaviours_for` must read from `bank`, so that skills added in one round
    are visible to the next.  `evidence_pool` supplies extra successful
    trajectories to mine (typically the training rollouts); validation
    trajectories are always added to it.
    """
    history: List[EvolutionRound] = []
    pool: List[Trajectory] = list(evidence_pool or [])

    for index in range(rounds):
        trajectories = evaluate(validation_tasks, behaviours_for)
        pool.extend(trajectories)
        failures = [t for t in trajectories if not t.success]
        signatures = Counter(t.failure_signature for t in failures if t.failure_signature)

        record = EvolutionRound(
            round_index=index,
            validation_success_rate=success_rate(trajectories),
            failures=len(failures),
            failure_signatures=dict(signatures),
        )

        # -- mine new task-specific knowledge from what did work --------
        for category, ordering in sorted(mine_location_priors(pool).items()):
            skill = Skill(
                skill_id=bank.next_id("dyn"),
                title=f"Learned Search Order ({category})",
                principle=(
                    "For this task family the target object is most often found at: "
                    + ", ".join(ordering)
                    + ". Sweep those locations in that order first."
                ),
                when_to_apply=f"At the start of any '{category}' task, before searching.",
                behaviour="use_location_prior",
                payload=ordering,
                support={"category": category, "evidence_episodes": len(pool)},
            )
            if bank.add_skill(skill, category=category):
                record.skills_added.append(skill.skill_id)

        # -- turn residual failures into lessons ------------------------
        for signature, count in signatures.most_common():
            if count < 2:
                continue
            mistake = Mistake(
                mistake_id=bank.next_id("dyn"),
                description=f"Validation failures still dominated by '{signature}'.",
                why_it_happens=(
                    "The current library does not yet cover this situation; it survived "
                    f"round {index} on {count} of {len(validation_tasks)} validation tasks."
                ),
                how_to_avoid="Collect more episodes of this category and redistil.",
                support={"round": index, "episodes": count},
            )
            if bank.add_mistake(mistake):
                record.mistakes_added.append(mistake.mistake_id)

        record.library_size = len(bank)
        history.append(record)

        if not failures:
            break

    return history
