"""The environment has to be deterministic and actually punish bad strategy."""

from envs.household import (
    CLOSED_CONTAINERS,
    Household,
    Task,
    generate_tasks,
)


def _task(**overrides) -> Task:
    base = dict(
        task_id="t",
        category="pick_and_place",
        target_object="mug",
        receptacle="shelf",
        placement={"mug": "cabinet", "apple": "countertop"},
        max_steps=20,
    )
    base.update(overrides)
    return Task(**base)


def test_task_generation_is_reproducible():
    a = generate_tasks(25, seed=3)
    b = generate_tasks(25, seed=3)
    assert [t.description for t in a] == [t.description for t in b]
    assert [t.start_location for t in a] == [t.start_location for t in b]


def test_task_generation_covers_every_category():
    tasks = generate_tasks(25, seed=1)
    assert {t.category for t in tasks} == {
        "pick_and_place",
        "clean",
        "heat",
        "cool",
        "examine",
    }


def test_cool_tasks_never_start_in_the_fridge():
    # Otherwise the object would already be where the cooling station is and
    # the category would be trivial.
    for task in generate_tasks(120, seed=11):
        if task.category == "cool":
            assert task.start_location != "fridge"


def test_closed_containers_hide_their_contents():
    env = Household(task=_task())
    env.step(("goto", "cabinet"))
    assert "cabinet" in CLOSED_CONTAINERS
    assert env.visible_objects("cabinet") == []
    env.step(("open", "cabinet"))
    assert "mug" in env.visible_objects("cabinet")


def test_taking_with_full_hands_is_wasted_but_still_costs_a_step():
    env = Household(task=_task())
    env.step(("goto", "countertop"))
    env.step(("take", "apple"))
    before = env.steps
    result = env.step(("take", "mug"))
    assert result.wasted is True
    assert env.steps == before + 1
    assert env.holding == "apple"


def test_pick_and_place_goal():
    env = Household(task=_task())
    for action in [
        ("goto", "cabinet"),
        ("open", "cabinet"),
        ("take", "mug"),
        ("goto", "shelf"),
        ("put", "shelf"),
    ]:
        env.step(action)
    assert env.goal_satisfied() is True


def test_clean_goal_requires_the_state_change():
    task = _task(category="clean", receptacle="shelf")
    env = Household(task=task)
    for action in [
        ("goto", "cabinet"),
        ("open", "cabinet"),
        ("take", "mug"),
        ("goto", "shelf"),
        ("put", "shelf"),
    ]:
        env.step(action)
    assert env.goal_satisfied() is False, "delivered, but never cleaned"

    for action in [("take", "mug"), ("goto", "sinkbasin"), ("clean", "mug"), ("goto", "shelf"), ("put", "shelf")]:
        env.step(action)
    assert env.goal_satisfied() is True


def test_processing_away_from_the_station_is_rejected():
    env = Household(task=_task(category="clean"))
    env.step(("goto", "cabinet"))
    env.step(("open", "cabinet"))
    env.step(("take", "mug"))
    result = env.step(("clean", "mug"))
    assert result.wasted is True
    assert "clean" not in env.states["mug"]


def test_examine_needs_the_desklamp():
    env = Household(task=_task(category="examine", receptacle=None))
    env.step(("goto", "cabinet"))
    env.step(("open", "cabinet"))
    env.step(("take", "mug"))
    assert env.step(("examine", None)).wasted is True
    env.step(("goto", "desklamp"))
    env.step(("examine", None))
    assert env.goal_satisfied() is True


def test_budget_is_enforced():
    env = Household(task=_task(max_steps=3))
    for _ in range(3):
        result = env.step(("goto", "shelf"))
    assert result.done is True
    assert env.out_of_budget is True
    assert env.goal_satisfied() is False
