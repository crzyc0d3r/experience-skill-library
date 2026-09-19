"""The claim the whole repo exists to support, tested end to end."""

import pytest

from experiments.run_pipeline import format_report, run


@pytest.fixture(scope="module")
def result():
    return run(n_train=80, n_validation=40, seed=7)


def test_each_stage_improves_on_the_one_before(result):
    assert result.distilled_rate > result.baseline_rate
    assert result.evolved_rate >= result.distilled_rate


def test_the_gain_is_substantial(result):
    assert result.absolute_gain >= 0.10


def test_the_library_grows_across_evolution_rounds(result):
    assert result.library_growth[-1] >= result.library_growth[0]
    assert len(result.library_growth) >= 2


def test_evolution_adds_learned_search_orders(result):
    dynamic = [s for s in result.bank.all_skills() if s.skill_id.startswith("dyn_")]
    assert dynamic, "evolution produced no new skills"
    assert all(s.payload for s in dynamic)


def test_skills_cost_less_context_than_the_trajectories_they_replace(result):
    assert result.context is not None
    assert result.context.compression_ratio > 1.0


def test_the_run_is_reproducible():
    first = run(n_train=40, n_validation=20, seed=3)
    second = run(n_train=40, n_validation=20, seed=3)
    assert first.baseline_rate == second.baseline_rate
    assert first.evolved_rate == second.evolved_rate
    assert first.bank.counts() == second.bank.counts()


def test_lexical_retrieval_also_beats_the_baseline():
    result = run(n_train=60, n_validation=30, seed=5, retrieval_mode="lexical")
    assert result.evolved_rate > result.baseline_rate


def test_report_mentions_every_stage(result):
    report = format_report(result)
    for fragment in ("no library", "distilled skills", "recursive evolution", "library"):
        assert fragment in report
