"""Schema, distillation, retrieval and evolution."""

import json

import pytest

from agent.policy import BEHAVIOUR_NAMES, Behaviours, rollout
from envs.household import generate_tasks
from experiments.run_pipeline import collect_trajectories
from skillbank.distill import AttributionDistiller, LLMDistiller, render_trajectories
from skillbank.evolve import behaviours_from_context, evaluate, mine_location_priors, success_rate
from skillbank.retrieval import SkillRetriever, TfIdfIndex, detect_category
from skillbank.schema import Mistake, Skill, SkillBank
from skillbank.tokens import compare_context_cost, estimate_tokens


@pytest.fixture(scope="module")
def trajectories():
    return collect_trajectories(generate_tasks(100, seed=21), seed=21, samples_per_task=3)


@pytest.fixture(scope="module")
def bank(trajectories):
    return AttributionDistiller().distil(trajectories)


# -- schema ----------------------------------------------------------------


def test_bank_round_trips_through_json(bank, tmp_path):
    path = tmp_path / "bank.json"
    bank.save(path)
    restored = SkillBank.load(path)
    assert restored.counts() == bank.counts()
    assert json.dumps(restored.to_json(), sort_keys=True) == json.dumps(
        bank.to_json(), sort_keys=True
    )


def test_duplicate_titles_are_rejected():
    empty = SkillBank()
    skill = Skill(skill_id="gen_001", title="Systematic Exploration", principle="p", when_to_apply="w")
    assert empty.add_skill(skill) is True
    assert empty.add_skill(skill) is False
    assert len(empty.general_skills) == 1


def test_a_title_can_repeat_across_categories():
    empty = SkillBank()
    skill = Skill(skill_id="a_001", title="Same Title", principle="p", when_to_apply="w")
    assert empty.add_skill(skill, category="clean") is True
    assert empty.add_skill(skill, category="heat") is True
    assert empty.counts()["task_specific"] == 2


def test_next_id_skips_used_numbers():
    empty = SkillBank()
    empty.add_skill(Skill(skill_id="gen_001", title="A", principle="p", when_to_apply="w"))
    empty.add_skill(Skill(skill_id="gen_002", title="B", principle="p", when_to_apply="w"))
    assert empty.next_id("gen") == "gen_003"
    assert empty.next_id("dyn") == "dyn_001"


def test_duplicate_mistakes_are_rejected():
    empty = SkillBank()
    mistake = Mistake(mistake_id="mis_001", description="d", why_it_happens="w", how_to_avoid="a")
    assert empty.add_mistake(mistake) is True
    assert empty.add_mistake(mistake) is False


# -- distillation ----------------------------------------------------------


def test_distillation_produces_a_non_empty_hierarchy(bank):
    counts = bank.counts()
    assert counts["general"] >= 1
    assert counts["task_specific"] >= 1
    assert counts["mistakes"] >= 1


def test_every_distilled_skill_carries_its_evidence(bank):
    for skill in bank.all_skills():
        assert skill.support, f"{skill.skill_id} has no support"
        assert "lift" in skill.support
        assert skill.support["lift"] >= 0


def test_skills_map_onto_real_behaviour_switches(bank):
    for skill in bank.all_skills():
        assert skill.behaviour in BEHAVIOUR_NAMES


def test_general_skills_clear_the_higher_threshold(bank):
    for skill in bank.general_skills:
        assert skill.support["lift"] >= AttributionDistiller().general_threshold


def test_a_switch_is_never_both_general_and_task_specific(bank):
    general = {s.behaviour for s in bank.general_skills}
    for skills in bank.task_specific_skills.values():
        for skill in skills:
            assert skill.behaviour not in general


def test_metadata_records_the_analysis(bank, trajectories):
    assert bank.metadata["distiller"] == "attribution"
    assert bank.metadata["trajectories_analysed"] == len(trajectories)
    assert bank.metadata["successes"] + bank.metadata["failures"] == len(trajectories)


def test_empty_input_yields_an_empty_bank():
    assert len(AttributionDistiller().distil([])) == 0


def test_llm_distiller_refuses_without_a_backend(trajectories):
    with pytest.raises(RuntimeError):
        LLMDistiller().distil(trajectories[:2])


def test_llm_distiller_builds_a_prompt_containing_the_trajectories(trajectories):
    prompt = LLMDistiller().build_prompt(trajectories[:2])
    assert trajectories[0].task_id in prompt
    assert "JSON" in prompt


# -- retrieval -------------------------------------------------------------


@pytest.mark.parametrize(
    "description,expected",
    [
        ("put a clean mug on the shelf", "clean"),
        ("put a hot apple on the diningtable", "heat"),
        ("put a cool tomato on the countertop", "cool"),
        ("look at the knife under the desklamp", "examine"),
        ("put a plate on the shelf", "pick_and_place"),
    ],
)
def test_category_detection(description, expected):
    assert detect_category(description) == expected


def test_unknown_text_has_no_category():
    assert detect_category("sing a song about databases") is None


def test_template_mode_returns_the_category_slice(bank):
    retriever = SkillRetriever(bank, mode="template")
    context = retriever.retrieve("put a clean mug on the shelf")
    assert context.category == "clean"
    expected = bank.task_specific_skills.get("clean", [])
    for skill in expected:
        assert skill in context.skills


def test_lexical_mode_respects_top_k(bank):
    retriever = SkillRetriever(bank, mode="lexical", top_k=3)
    context = retriever.retrieve("put a clean mug on the shelf")
    assert len(context.skills) <= 3


def test_lexical_mode_ranks_the_matching_skill_first():
    index = TfIdfIndex(
        [
            "open closed containers before concluding the object is absent",
            "check your hands before picking anything up",
            "search likely places first",
        ]
    )
    scores = index.similarities("the cabinet is closed, should I open it")
    assert scores.index(max(scores)) == 0


def test_embedding_mode_needs_a_backend(bank):
    with pytest.raises(ValueError):
        SkillRetriever(bank, mode="embedding")


def test_invalid_mode_is_rejected(bank):
    with pytest.raises(ValueError):
        SkillRetriever(bank, mode="telepathy")


def test_retrieved_context_renders_as_prompt_text(bank):
    context = SkillRetriever(bank, mode="template").retrieve("put a clean mug on the shelf")
    text = context.as_prompt_text()
    assert "SKILLS" in text
    if context.mistakes:
        assert "LESSONS" in text


# -- evolution -------------------------------------------------------------


def test_behaviours_from_context_flips_the_right_switches(bank):
    context = SkillRetriever(bank, mode="template").retrieve("put a clean mug on the shelf")
    behaviours = behaviours_from_context(context.skills)
    for skill in context.skills:
        if skill.behaviour:
            assert getattr(behaviours, skill.behaviour) is True


def test_a_payload_skill_installs_a_location_prior():
    skill = Skill(
        skill_id="dyn_001",
        title="Learned Search Order (clean)",
        principle="p",
        when_to_apply="w",
        behaviour="use_location_prior",
        payload=["sinkbasin", "fridge"],
        support={"category": "clean"},
    )
    behaviours = behaviours_from_context([skill])
    assert behaviours.use_location_prior is True
    assert behaviours.location_prior["clean"] == ["sinkbasin", "fridge"]


def test_mined_priors_point_at_real_locations(trajectories):
    priors = mine_location_priors(trajectories)
    assert priors, "expected at least one category with enough evidence"
    for category, ordering in priors.items():
        assert ordering
        assert len(ordering) == len(set(ordering))


def test_mined_priors_ignore_failures():
    tasks = generate_tasks(20, seed=31)
    failures = [rollout(t, Behaviours()) for t in tasks]
    only_failures = [t for t in failures if not t.success]
    assert mine_location_priors(only_failures) == {}


def test_success_rate_of_an_empty_list_is_zero():
    assert success_rate([]) == 0.0


def test_evaluate_runs_every_task():
    tasks = generate_tasks(12, seed=13)
    results = evaluate(tasks, lambda task: Behaviours())
    assert len(results) == len(tasks)


# -- token accounting ------------------------------------------------------


def test_skill_context_is_cheaper_than_raw_trajectories(bank, trajectories):
    context = SkillRetriever(bank, mode="template").retrieve("put a clean mug on the shelf")
    comparison = compare_context_cost(context, trajectories[:10])
    assert comparison.raw_trajectory_tokens > comparison.skill_context_tokens
    assert comparison.compression_ratio > 1.0
    assert comparison.tokens_saved > 0


def test_token_estimate_scales_with_length():
    assert estimate_tokens("a" * 400) > estimate_tokens("a" * 40)


def test_rendered_trajectories_are_truncated(trajectories):
    rendered = render_trajectories(trajectories[:1], max_steps=2)
    assert "more steps" in rendered or len(trajectories[0].transitions) <= 2
