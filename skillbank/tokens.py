"""Context accounting.

The claim worth testing is not just "skills improve success" but "skills improve
success *while using less context than storing the trajectories*".  Those are
separable: a library that helps but costs more tokens than raw retrieval has not
earned its place.

`estimate_tokens` is a cheap heuristic (~4 characters per token), which is
accurate enough for a ratio between two bodies of English text produced by the
same pipeline.  Swap in a real tokenizer if you need absolute numbers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from agent.policy import Trajectory

from .distill import render_trajectories
from .retrieval import RetrievedContext

#: Average characters per token for ordinary English prose.
CHARS_PER_TOKEN = 4.0


def estimate_tokens(text: str) -> int:
    return int(len(text) / CHARS_PER_TOKEN + 0.5)


@dataclass
class ContextComparison:
    raw_trajectory_tokens: int
    skill_context_tokens: int
    trajectories_in_baseline: int
    skills_injected: int

    @property
    def compression_ratio(self) -> float:
        if self.skill_context_tokens == 0:
            return float("inf")
        return self.raw_trajectory_tokens / self.skill_context_tokens

    @property
    def tokens_saved(self) -> int:
        return self.raw_trajectory_tokens - self.skill_context_tokens

    def as_table(self) -> str:
        rows = [
            ("raw trajectory memory", f"{self.raw_trajectory_tokens:>8,} tok",
             f"{self.trajectories_in_baseline} trajectories"),
            ("distilled skill context", f"{self.skill_context_tokens:>8,} tok",
             f"{self.skills_injected} skills"),
            ("compression", f"{self.compression_ratio:>8.1f}x",
             f"{self.tokens_saved:,} tokens saved"),
        ]
        width = max(len(r[0]) for r in rows)
        return "\n".join(f"{name:<{width}}  {value}  {note}" for name, value, note in rows)


def compare_context_cost(
    retrieved: RetrievedContext,
    baseline_trajectories: Sequence[Trajectory],
    max_steps_per_trajectory: int = 12,
) -> ContextComparison:
    """Skill context vs. the raw trajectories a memory system would have stored."""
    raw = render_trajectories(baseline_trajectories, max_steps=max_steps_per_trajectory)
    return ContextComparison(
        raw_trajectory_tokens=estimate_tokens(raw),
        skill_context_tokens=estimate_tokens(retrieved.as_prompt_text()),
        trajectories_in_baseline=len(baseline_trajectories),
        skills_injected=len(retrieved.skills) + len(retrieved.mistakes),
    )
