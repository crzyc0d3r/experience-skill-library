"""The skill library: data model and JSON persistence.

The library is deliberately *hierarchical* rather than a flat list:

    general_skills        strategy that holds for every task category
    task_specific_skills  heuristics that only pay off inside one category
    common_mistakes       failure lessons, kept separately so they can be
                          injected as warnings rather than as instructions

Keeping the three apart is what makes retrieval cheap.  A flat list forces you
to rank the whole library on every query; a hierarchy lets you take all of the
one category that matters plus the top few universal rules.

The on-disk JSON shape matches the one used by the upstream project
(https://github.com/aiming-lab/SkillRL) so libraries can be exchanged between
the two.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


@dataclass
class Skill:
    """One reusable behavioural pattern distilled from experience."""

    skill_id: str
    title: str
    principle: str
    when_to_apply: str
    #: Which policy switch this skill flips, when it maps to one.
    behaviour: Optional[str] = None
    #: An ordered location list, for skills that carry a learned prior.
    payload: Optional[List[str]] = None
    #: Evidence the distiller recorded when it emitted this skill.
    support: Dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> Dict[str, Any]:
        out = asdict(self)
        return {k: v for k, v in out.items() if v not in (None, {}, [])}

    @classmethod
    def from_json(cls, raw: Dict[str, Any]) -> "Skill":
        return cls(
            skill_id=raw["skill_id"],
            title=raw["title"],
            principle=raw["principle"],
            when_to_apply=raw.get("when_to_apply", ""),
            behaviour=raw.get("behaviour"),
            payload=raw.get("payload"),
            support=raw.get("support", {}),
        )

    def as_prompt_text(self) -> str:
        return f"[{self.skill_id}] {self.title}: {self.principle} (Apply when: {self.when_to_apply})"


@dataclass
class Mistake:
    """A lesson distilled from failed trajectories."""

    mistake_id: str
    description: str
    why_it_happens: str
    how_to_avoid: str
    support: Dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> Dict[str, Any]:
        out = asdict(self)
        return {k: v for k, v in out.items() if v not in (None, {}, [])}

    @classmethod
    def from_json(cls, raw: Dict[str, Any]) -> "Mistake":
        return cls(
            mistake_id=raw["mistake_id"],
            description=raw["description"],
            why_it_happens=raw.get("why_it_happens", ""),
            how_to_avoid=raw.get("how_to_avoid", ""),
            support=raw.get("support", {}),
        )

    def as_prompt_text(self) -> str:
        return f"[{self.mistake_id}] Avoid: {self.description} -- {self.how_to_avoid}"


@dataclass
class SkillBank:
    """The hierarchical library itself."""

    general_skills: List[Skill] = field(default_factory=list)
    task_specific_skills: Dict[str, List[Skill]] = field(default_factory=dict)
    common_mistakes: List[Mistake] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    # -- size ------------------------------------------------------------

    def __len__(self) -> int:
        return (
            len(self.general_skills)
            + sum(len(v) for v in self.task_specific_skills.values())
            + len(self.common_mistakes)
        )

    def counts(self) -> Dict[str, int]:
        return {
            "general": len(self.general_skills),
            "task_specific": sum(len(v) for v in self.task_specific_skills.values()),
            "mistakes": len(self.common_mistakes),
            "total": len(self),
        }

    # -- mutation --------------------------------------------------------

    def _existing_titles(self, category: Optional[str]) -> set:
        pool: Iterable[Skill] = (
            self.general_skills if category is None else self.task_specific_skills.get(category, [])
        )
        return {s.title for s in pool}

    def add_skill(self, skill: Skill, category: Optional[str] = None) -> bool:
        """Add a skill unless an identically titled one is already present.

        Returns True when the library actually grew.  Deduplication by title is
        what keeps the recursive evolution loop from inflating the library with
        restatements of the same rule on every round.
        """
        if skill.title in self._existing_titles(category):
            return False
        if category is None:
            self.general_skills.append(skill)
        else:
            self.task_specific_skills.setdefault(category, []).append(skill)
        return True

    def add_mistake(self, mistake: Mistake) -> bool:
        if mistake.description in {m.description for m in self.common_mistakes}:
            return False
        self.common_mistakes.append(mistake)
        return True

    def next_id(self, prefix: str) -> str:
        """Allocate the next free id for a prefix, e.g. `gen` -> `gen_003`."""
        used = set()
        for skill in self.all_skills():
            if skill.skill_id.startswith(f"{prefix}_"):
                tail = skill.skill_id.split("_")[-1]
                if tail.isdigit():
                    used.add(int(tail))
        for mistake in self.common_mistakes:
            if mistake.mistake_id.startswith(f"{prefix}_"):
                tail = mistake.mistake_id.split("_")[-1]
                if tail.isdigit():
                    used.add(int(tail))
        nxt = 1
        while nxt in used:
            nxt += 1
        return f"{prefix}_{nxt:03d}"

    def all_skills(self) -> List[Skill]:
        out = list(self.general_skills)
        for skills in self.task_specific_skills.values():
            out.extend(skills)
        return out

    # -- persistence -----------------------------------------------------

    def to_json(self) -> Dict[str, Any]:
        return {
            "general_skills": [s.to_json() for s in self.general_skills],
            "task_specific_skills": {
                cat: [s.to_json() for s in skills]
                for cat, skills in sorted(self.task_specific_skills.items())
            },
            "common_mistakes": [m.to_json() for m in self.common_mistakes],
            "metadata": self.metadata,
        }

    @classmethod
    def from_json(cls, raw: Dict[str, Any]) -> "SkillBank":
        return cls(
            general_skills=[Skill.from_json(s) for s in raw.get("general_skills", [])],
            task_specific_skills={
                cat: [Skill.from_json(s) for s in skills]
                for cat, skills in raw.get("task_specific_skills", {}).items()
            },
            common_mistakes=[Mistake.from_json(m) for m in raw.get("common_mistakes", [])],
            metadata=raw.get("metadata", {}),
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "SkillBank":
        return cls.from_json(json.loads(Path(path).read_text(encoding="utf-8")))
