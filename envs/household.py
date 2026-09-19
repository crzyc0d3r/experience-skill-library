"""A small, fully deterministic household environment.

The point of this module is to give the agent a task family where *strategy*
matters more than raw action choice: objects are hidden in closed containers,
some goals require a state change (clean / heat / cool) before the object can
be delivered, and every episode runs under a hard step budget.  An agent that
searches badly does not fail because it picked an illegal action -- it fails
because it ran out of steps.

That property is what makes the skill library measurable: a skill is useful
exactly when it changes the search strategy enough to finish inside the budget.

No randomness leaks into the dynamics.  `Task` instances are generated from a
seeded `random.Random`, and from then on the environment is a pure function of
(task, action sequence).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# --------------------------------------------------------------------------
# World layout
# --------------------------------------------------------------------------

#: Every location the agent can stand at.
LOCATIONS: Tuple[str, ...] = (
    "countertop",
    "diningtable",
    "shelf",
    "cabinet",
    "drawer",
    "fridge",
    "microwave",
    "sinkbasin",
    "garbagecan",
    "desklamp",
)

#: Locations whose contents are invisible (and unreachable) until opened.
CLOSED_CONTAINERS: Tuple[str, ...] = ("cabinet", "drawer", "fridge", "microwave")

#: Locations that can act as a delivery target for a goal.
RECEPTACLES: Tuple[str, ...] = ("countertop", "diningtable", "shelf", "cabinet", "garbagecan")

#: Objects that can be the subject of a task, with the locations they may spawn
#: in.  The spawn sets are deliberately uneven -- that asymmetry is the signal
#: the evolution step later mines out of successful trajectories.
OBJECT_HOMES: Dict[str, Tuple[str, ...]] = {
    "mug": ("cabinet", "countertop", "sinkbasin"),
    "apple": ("fridge", "diningtable", "countertop"),
    "tomato": ("fridge", "countertop", "sinkbasin"),
    "plate": ("cabinet", "shelf", "diningtable"),
    "knife": ("drawer", "countertop", "sinkbasin"),
    "lettuce": ("fridge", "sinkbasin", "countertop"),
    "potato": ("fridge", "garbagecan", "countertop"),
    "bowl": ("cabinet", "shelf", "sinkbasin"),
    "egg": ("fridge", "microwave", "countertop"),
}

#: Task categories.  `examine` is the odd one out: it has no receptacle, the
#: goal is to hold the object at the lamp.
CATEGORIES: Tuple[str, ...] = ("pick_and_place", "clean", "heat", "cool", "examine")

#: Which station satisfies the state-change requirement of each category.
STATION: Dict[str, Optional[str]] = {
    "pick_and_place": None,
    "clean": "sinkbasin",
    "heat": "microwave",
    "cool": "fridge",
    "examine": "desklamp",
}


# --------------------------------------------------------------------------
# Task
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Task:
    """One episode's goal plus the world state it starts from."""

    task_id: str
    category: str
    target_object: str
    receptacle: Optional[str]
    #: object name -> starting location
    placement: Dict[str, str]
    max_steps: int = 12

    @property
    def description(self) -> str:
        if self.category == "examine":
            return f"look at the {self.target_object} under the desklamp"
        adjective = {
            "pick_and_place": "",
            "clean": "clean ",
            "heat": "hot ",
            "cool": "cool ",
        }[self.category]
        return f"put a {adjective}{self.target_object} on the {self.receptacle}"

    @property
    def start_location(self) -> str:
        """Where the target object actually is (ground truth, not given to the agent)."""
        return self.placement[self.target_object]


def generate_tasks(n: int, seed: int = 0, max_steps: int = 12) -> List[Task]:
    """Generate `n` reproducible tasks spread across all categories."""
    rng = random.Random(seed)
    tasks: List[Task] = []
    for i in range(n):
        category = CATEGORIES[i % len(CATEGORIES)]
        target = rng.choice(sorted(OBJECT_HOMES))
        # Distractor objects populate the world so search is not trivial.
        placement: Dict[str, str] = {}
        for obj, homes in OBJECT_HOMES.items():
            placement[obj] = rng.choice(homes)
        # The target's home is drawn from its own spawn set (already done above),
        # but for `cool` tasks we avoid the degenerate case where the object
        # starts inside the fridge *and* the fridge is the station.
        if category == "cool" and placement[target] == "fridge":
            alternatives = [h for h in OBJECT_HOMES[target] if h != "fridge"]
            if alternatives:
                placement[target] = rng.choice(alternatives)
        receptacle: Optional[str]
        if category == "examine":
            receptacle = None
        else:
            candidates = [r for r in RECEPTACLES if r != placement[target]]
            receptacle = rng.choice(candidates)
        tasks.append(
            Task(
                task_id=f"task_{i:04d}",
                category=category,
                target_object=target,
                receptacle=receptacle,
                placement=placement,
                max_steps=max_steps,
            )
        )
    return tasks


# --------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------


@dataclass
class StepResult:
    observation: str
    success: bool
    done: bool
    #: True when the action could not be applied (illegal / no-op).
    wasted: bool = False


@dataclass
class Household:
    """Deterministic simulator.

    The agent interacts through `step(action)` where `action` is a tuple of
    `(verb, argument)`.  Illegal actions still consume a step and are flagged
    `wasted=True` -- that is what makes sloppy strategies expensive.
    """

    task: Task
    agent_location: str = "countertop"
    holding: Optional[str] = None
    opened: set = field(default_factory=set)
    #: object -> set of applied state changes ("clean", "hot", "cool", "examined")
    states: Dict[str, set] = field(default_factory=dict)
    placed: Dict[str, str] = field(default_factory=dict)
    steps: int = 0
    _succeeded: bool = False

    def __post_init__(self) -> None:
        self.placed = dict(self.task.placement)
        self.states = {obj: set() for obj in self.task.placement}

    # -- queries ---------------------------------------------------------

    @property
    def out_of_budget(self) -> bool:
        return self.steps >= self.task.max_steps

    def visible_objects(self, location: str) -> List[str]:
        """Objects the agent can see at `location`, honouring closed containers."""
        if location in CLOSED_CONTAINERS and location not in self.opened:
            return []
        return sorted(obj for obj, loc in self.placed.items() if loc == location)

    def goal_satisfied(self) -> bool:
        task = self.task
        obj = task.target_object
        if task.category == "examine":
            return "examined" in self.states[obj]
        if self.placed.get(obj) != task.receptacle:
            return False
        required = {"clean": "clean", "heat": "hot", "cool": "cool"}.get(task.category)
        if required is None:
            return True
        return required in self.states[obj]

    # -- dynamics --------------------------------------------------------

    def step(self, action: Tuple[str, Optional[str]]) -> StepResult:
        verb, arg = action
        self.steps += 1
        wasted = False

        if verb == "goto":
            if arg in LOCATIONS:
                self.agent_location = arg
                obs = f"You arrive at the {arg}."
            else:
                wasted, obs = True, f"There is no {arg}."
        elif verb == "open":
            if arg == self.agent_location and arg in CLOSED_CONTAINERS and arg not in self.opened:
                self.opened.add(arg)
                found = self.visible_objects(arg)
                obs = f"You open the {arg}. You see: {', '.join(found) if found else 'nothing'}."
            else:
                wasted, obs = True, f"You cannot open the {arg}."
        elif verb == "take":
            if self.holding is not None:
                wasted, obs = True, f"Your hands are full (holding the {self.holding})."
            elif arg in self.visible_objects(self.agent_location):
                self.holding = arg
                self.placed.pop(arg, None)
                obs = f"You pick up the {arg}."
            else:
                wasted, obs = True, f"You do not see a {arg} here."
        elif verb == "put":
            if self.holding is None:
                wasted, obs = True, "You are not holding anything."
            elif arg != self.agent_location:
                wasted, obs = True, f"You are not at the {arg}."
            else:
                self.placed[self.holding] = arg
                obs = f"You put the {self.holding} on the {arg}."
                self.holding = None
        elif verb in ("clean", "heat", "cool"):
            station = {"clean": "sinkbasin", "heat": "microwave", "cool": "fridge"}[verb]
            new_state = {"clean": "clean", "heat": "hot", "cool": "cool"}[verb]
            blocked = station in CLOSED_CONTAINERS and station not in self.opened
            if self.holding is None:
                wasted, obs = True, "You have nothing to process."
            elif self.agent_location != station:
                wasted, obs = True, f"You need to be at the {station}."
            elif blocked:
                wasted, obs = True, f"The {station} is closed."
            else:
                self.states[self.holding].add(new_state)
                obs = f"You {verb} the {self.holding}."
        elif verb == "examine":
            if self.holding is None:
                wasted, obs = True, "You have nothing to examine."
            elif self.agent_location != "desklamp":
                wasted, obs = True, "You need to be at the desklamp."
            else:
                self.states[self.holding].add("examined")
                obs = f"You look at the {self.holding} under the desklamp."
        else:
            wasted, obs = True, f"Unknown action '{verb}'."

        if self.goal_satisfied():
            self._succeeded = True

        done = self._succeeded or self.out_of_budget
        return StepResult(observation=obs, success=self._succeeded, done=done, wasted=wasted)
