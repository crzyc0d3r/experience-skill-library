"""The policy must terminate, and each switch must do what it claims."""

from agent.policy import BEHAVIOUR_NAMES, Behaviours, rollout
from envs.household import generate_tasks

ALL_ON = Behaviours(**{name: True for name in BEHAVIOUR_NAMES})
ALL_OFF = Behaviours()


def test_every_rollout_terminates_within_budget():
    for task in generate_tasks(60, seed=5):
        for behaviours in (ALL_OFF, ALL_ON):
            traj = rollout(task, behaviours)
            assert traj.steps <= task.max_steps


def test_rollouts_are_deterministic():
    task = generate_tasks(5, seed=2)[3]
    first = rollout(task, ALL_ON)
    second = rollout(task, ALL_ON)
    assert first.transitions == second.transitions
    assert first.success == second.success


def test_skills_beat_the_naive_baseline():
    tasks = generate_tasks(80, seed=9)
    naive = sum(rollout(t, ALL_OFF).success for t in tasks)
    skilled = sum(rollout(t, ALL_ON).success for t in tasks)
    assert skilled > naive


def test_open_containers_is_required_to_find_hidden_objects():
    hidden = [
        t
        for t in generate_tasks(120, seed=4)
        if t.start_location in ("cabinet", "drawer", "fridge", "microwave")
    ]
    assert hidden, "expected at least some objects to spawn inside containers"
    without = ALL_ON.with_flags(open_containers=False)
    for task in hidden[:15]:
        traj = rollout(task, without)
        assert traj.found_at is None
        assert traj.failure_signature == "never_opened_container"


def test_preconditions_first_shortens_the_route():
    # For a clean/heat/cool task, delivering before processing forces a retake.
    tasks = [t for t in generate_tasks(60, seed=6) if t.category in ("clean", "heat", "cool")]
    eager = ALL_ON
    sloppy = ALL_ON.with_flags(preconditions_first=False)
    eager_steps = [rollout(t, eager).steps for t in tasks]
    sloppy_steps = [rollout(t, sloppy).steps for t in tasks]
    assert sum(eager_steps) < sum(sloppy_steps)


def test_behaviour_flags_are_recorded_on_the_trajectory():
    task = generate_tasks(1, seed=0)[0]
    traj = rollout(task, ALL_ON.with_flags(systematic_search=False))
    assert traj.behaviours["systematic_search"] is False
    assert traj.behaviours["open_containers"] is True
    assert set(traj.behaviours) == set(BEHAVIOUR_NAMES)


def test_failures_always_carry_a_signature():
    for task in generate_tasks(80, seed=8):
        traj = rollout(task, ALL_OFF)
        if not traj.success:
            assert traj.failure_signature


def test_location_prior_changes_the_search_order():
    task = next(t for t in generate_tasks(40, seed=12) if t.start_location == "garbagecan")
    prior = Behaviours(
        systematic_search=True,
        open_containers=True,
        preconditions_first=True,
        respect_inventory=True,
        use_location_prior=True,
        location_prior={task.category: ["garbagecan"]},
    )
    traj = rollout(task, prior)
    # With the right prior the object is found on the first location visited.
    assert traj.found_at == "garbagecan"
    assert traj.transitions[0][0] == "goto(garbagecan)"
