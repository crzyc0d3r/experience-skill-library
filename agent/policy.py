"""A skill-conditioned agent policy.

In the research this project reimplements, skills are text injected into an
LLM's prompt and the LLM's behaviour shifts accordingly.  Running that here
would make every experiment cost money, take minutes, and be non-reproducible,
so the same causal chain is modelled explicitly instead:

    retrieved skills  ->  Behaviours (a set of boolean strategy switches)
                      ->  the planner's action choice

`Behaviours` is the policy's entire conditioning surface.  Nothing else about
the agent changes between runs.  That keeps the experiment honest: when success
rate moves, it moved because a retrieved skill flipped a switch, and the
attribution analysis in `skillbank.distill` can measure exactly which switch
was responsible.

Swapping in a real LLM means replacing `_plan_itinerary` and the search loop
with prompt calls and leaving the rest of the file alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

from envs.household import CLOSED_CONTAINERS, LOCATIONS, STATION, Household, Task

#: The strategy switches a skill can flip.  Each one corresponds to a mistake a
#: naive agent actually makes in `envs.household`.
BEHAVIOUR_NAMES: Tuple[str, ...] = (
    "systematic_search",
    "open_containers",
    "preconditions_first",
    "respect_inventory",
    "use_location_prior",
)

BEHAVIOUR_DESCRIPTIONS: Dict[str, str] = {
    "systematic_search": (
        "Visit each plausible location at most once before revisiting any of them."
    ),
    "open_containers": (
        "Open a closed container and look inside before concluding the object is absent."
    ),
    "preconditions_first": (
        "Apply every required state change while still holding the object, "
        "before travelling to the delivery receptacle."
    ),
    "respect_inventory": (
        "Check what you are already holding before attempting to pick anything up."
    ),
    "use_location_prior": (
        "Search the locations where this kind of object is usually found first."
    ),
}


@dataclass(frozen=True)
class Behaviours:
    """The switches the planner reads.  All off = the naive baseline agent."""

    systematic_search: bool = False
    open_containers: bool = False
    preconditions_first: bool = False
    respect_inventory: bool = False
    use_location_prior: bool = False
    #: category -> ordered locations, learned by the evolution step.
    location_prior: Dict[str, Sequence[str]] = field(default_factory=dict)

    def as_flags(self) -> Dict[str, bool]:
        return {name: bool(getattr(self, name)) for name in BEHAVIOUR_NAMES}

    def with_flags(self, **kwargs: bool) -> "Behaviours":
        return replace(self, **kwargs)


@dataclass
class Trajectory:
    """One episode, recorded in the shape the distiller consumes."""

    task_id: str
    category: str
    target_object: str
    success: bool
    steps: int
    wasted_steps: int
    #: Which switches were active for this episode.
    behaviours: Dict[str, bool]
    #: (action, observation) pairs.
    transitions: List[Tuple[str, str]]
    #: Where the target object was actually found, when it was found at all.
    found_at: Optional[str] = None
    #: Short machine-readable reason the episode ended the way it did.
    failure_signature: Optional[str] = None


#: Default search order when no prior is available: a fixed, arbitrary sweep.
_DEFAULT_ORDER: Tuple[str, ...] = tuple(loc for loc in LOCATIONS if loc != "desklamp")

#: A weak, generic prior over where small items tend to live.  This is what
#: `use_location_prior` buys before the evolution step learns anything better.
_GENERIC_PRIOR: Tuple[str, ...] = (
    "countertop",
    "diningtable",
    "cabinet",
    "fridge",
    "sinkbasin",
    "shelf",
    "drawer",
    "microwave",
    "garbagecan",
)

#: Verb used at each station.
_STATION_VERB: Dict[str, str] = {
    "sinkbasin": "clean",
    "microwave": "heat",
    "fridge": "cool",
    "desklamp": "examine",
}


def _search_order(task: Task, behaviours: Behaviours) -> List[str]:
    """Produce the order in which the agent will sweep locations."""
    if behaviours.use_location_prior:
        learned = behaviours.location_prior.get(task.category)
        base = list(learned) if learned else list(_GENERIC_PRIOR)
        base += [loc for loc in _DEFAULT_ORDER if loc not in base]
    else:
        base = list(_DEFAULT_ORDER)
    # Keep only real, searchable locations, preserving order and uniqueness.
    seen: set = set()
    out: List[str] = []
    for loc in base:
        if loc in LOCATIONS and loc != "desklamp" and loc not in seen:
            seen.add(loc)
            out.append(loc)
    return out


def _forgetful_order(n: int) -> List[int]:
    """Index sequence for an agent that keeps second-guessing itself.

    A searcher with no memory of where it has been does not sweep cleanly; it
    advances, doubts itself, and walks back to re-check the place it just left:

        0, 1, 0, 2, 1, 3, 2, 4, ...

    Every one of those backtracks is a `goto` that costs a step and reveals
    nothing new.  `systematic_search` is exactly the switch that removes them.
    """
    sequence: List[int] = []
    for i in range(n):
        sequence.append(i)
        if i >= 1:
            sequence.append(i - 1)
    return sequence


def _plan_itinerary(task: Task, behaviours: Behaviours) -> List[Tuple[str, Optional[str]]]:
    """What the agent intends to do once it is holding the target object.

    This is where `preconditions_first` earns its keep.  An agent that applies
    the state change while the object is in hand walks one leg:

        process -> deliver

    An agent that does not think about preconditions delivers first, discovers
    the goal is still unmet, and has to walk three:

        deliver -> retake -> process -> deliver

    Under a step budget those two extra legs are often the whole difference
    between success and timeout.
    """
    station = STATION[task.category]
    if task.category == "examine":
        return [("process", "desklamp")]
    if station is None:
        return [("deliver", task.receptacle)]
    if behaviours.preconditions_first:
        return [("process", station), ("deliver", task.receptacle)]
    return [
        ("deliver", task.receptacle),
        ("retake", task.receptacle),
        ("process", station),
        ("deliver", task.receptacle),
    ]


def rollout(task: Task, behaviours: Behaviours) -> Trajectory:
    """Run one episode to completion and return its trajectory."""
    env = Household(task=task)
    transitions: List[Tuple[str, str]] = []
    wasted = 0
    found_at: Optional[str] = None

    def act(verb: str, arg: Optional[str]) -> bool:
        """Apply an action, record it, and report whether the episode is over."""
        nonlocal wasted
        result = env.step((verb, arg))
        transitions.append((f"{verb}({arg})" if arg else f"{verb}()", result.observation))
        if result.wasted:
            wasted += 1
        return result.done

    # ---------------- phase 1: find the object -------------------------
    sweep = _search_order(task, behaviours)
    itinerary = (
        list(range(len(sweep))) if behaviours.systematic_search else _forgetful_order(len(sweep))
    )
    cursor = 0
    # Hard ceiling: the step budget bounds real progress, this bounds the
    # bookkeeping iterations that do not issue an action.
    guard = task.max_steps * 4 + len(itinerary) * 4

    while not env.out_of_budget and env.holding != task.target_object and guard > 0:
        guard -= 1
        location = sweep[itinerary[cursor % len(itinerary)]]
        cursor += 1

        if env.agent_location != location:
            if act("goto", location):
                break

        if location in CLOSED_CONTAINERS and location not in env.opened:
            if not behaviours.open_containers:
                continue  # never looks inside, so never finds what is in there
            if act("open", location):
                break

        visible = env.visible_objects(location)

        if task.target_object in visible:
            found_at = location
            if env.holding is not None:
                # Hands are full of something grabbed by mistake earlier.
                if act("put", env.agent_location):
                    break
            if act("take", task.target_object):
                break
        elif visible and env.holding is None and not behaviours.respect_inventory:
            # Grab-then-check: an agent that does not track what it is carrying
            # picks up the first thing it sees and has to unload it later.
            if act("take", visible[0]):
                break

    # ---------------- phase 2: process and deliver ---------------------
    if env.holding == task.target_object and not env.out_of_budget:
        for leg, where in _plan_itinerary(task, behaviours):
            if env.out_of_budget or env.goal_satisfied():
                break
            if where is None:
                continue

            if leg == "retake":
                if env.holding == task.target_object:
                    continue  # nothing was put down; skip the recovery leg
                spot = env.placed.get(task.target_object)
                if spot is None:
                    break
                if env.agent_location != spot and act("goto", spot):
                    break
                if act("take", task.target_object):
                    break
                continue

            if env.agent_location != where and act("goto", where):
                break
            if where in CLOSED_CONTAINERS and where not in env.opened:
                if act("open", where):
                    break

            if leg == "process":
                if act(_STATION_VERB[where], None if where == "desklamp" else task.target_object):
                    break
            else:  # deliver
                if act("put", where):
                    break

    success = env.goal_satisfied()
    signature = None if success else _classify_failure(env, task, behaviours, found_at, wasted)

    return Trajectory(
        task_id=task.task_id,
        category=task.category,
        target_object=task.target_object,
        success=success,
        steps=env.steps,
        wasted_steps=wasted,
        behaviours=behaviours.as_flags(),
        transitions=transitions,
        found_at=found_at,
        failure_signature=signature,
    )


def _classify_failure(
    env: Household,
    task: Task,
    behaviours: Behaviours,
    found_at: Optional[str],
    wasted: int,
) -> str:
    """Give the failure a short, stable name the evolution step can group on."""
    if found_at is None:
        hidden = task.start_location in CLOSED_CONTAINERS
        if hidden and not behaviours.open_containers:
            return "never_opened_container"
        return "object_never_found"
    if wasted > max(env.steps // 3, 1):
        return "budget_lost_to_invalid_actions"
    if env.holding == task.target_object:
        return "found_but_undelivered"
    return "precondition_never_applied"
