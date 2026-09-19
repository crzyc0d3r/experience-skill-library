"""Selecting which skills to put in front of the agent.

Injecting the whole library defeats the purpose -- the reason to distil
trajectories into skills is context economy, and a library that grows without
bound reintroduces exactly the problem it was meant to fix.  So retrieval takes
a task description and returns a short, relevant slice.

Two modes, matching the upstream project's `template` and `embedding` options:

* ``template`` -- classify the task into a category by keyword, return every
  task-specific skill for that category plus the first `top_k` general skills.
  Zero dependencies, zero latency, and exactly right when the category set is
  small and known.

* ``lexical`` -- rank *all* skills against the task description by TF-IDF
  cosine similarity and take the top `k`.  The upstream project uses a neural
  sentence embedder here; TF-IDF is implemented from scratch below so the repo
  stays offline and dependency-free, and `EmbeddingBackend` documents where a
  real encoder plugs in.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .schema import Mistake, Skill, SkillBank

_TOKEN_RE = re.compile(r"[a-z0-9_]+")

#: Keyword rules for `template` mode.  Order matters: the first hit wins.
CATEGORY_KEYWORDS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("clean", ("clean", "rinse", "wash")),
    ("heat", ("hot", "heat", "warm", "microwave")),
    ("cool", ("cool", "cold", "chill", "fridge")),
    ("examine", ("examine", "look at", "desklamp", "inspect")),
    ("pick_and_place", ("put", "place", "move", "bring")),
)


def detect_category(task_description: str) -> Optional[str]:
    """Infer the task family from free text."""
    text = task_description.lower()
    for category, keywords in CATEGORY_KEYWORDS:
        if any(word in text for word in keywords):
            return category
    return None


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


class TfIdfIndex:
    """A minimal TF-IDF vector space over skill texts.

    Written out rather than pulled from scikit-learn so the repo installs with
    nothing at all.  Cosine similarity over L2-normalised TF-IDF vectors.
    """

    def __init__(self, documents: Sequence[str]) -> None:
        self.documents = list(documents)
        tokenized = [_tokenize(doc) for doc in self.documents]
        n_docs = max(len(tokenized), 1)
        df: Counter = Counter()
        for tokens in tokenized:
            df.update(set(tokens))
        self.idf: Dict[str, float] = {
            term: math.log((1 + n_docs) / (1 + count)) + 1.0 for term, count in df.items()
        }
        self.vectors = [self._vectorize(tokens) for tokens in tokenized]

    def _vectorize(self, tokens: Sequence[str]) -> Dict[str, float]:
        if not tokens:
            return {}
        counts = Counter(tokens)
        vec = {term: (count / len(tokens)) * self.idf.get(term, 1.0) for term, count in counts.items()}
        norm = math.sqrt(sum(value * value for value in vec.values())) or 1.0
        return {term: value / norm for term, value in vec.items()}

    def similarities(self, query: str) -> List[float]:
        qvec = self._vectorize(_tokenize(query))
        out = []
        for vec in self.vectors:
            if len(qvec) > len(vec):
                small, large = vec, qvec
            else:
                small, large = qvec, vec
            out.append(sum(value * large.get(term, 0.0) for term, value in small.items()))
        return out


class EmbeddingBackend:
    """Placeholder for a neural retriever.

    The upstream project encodes skills with a sentence-transformer and ranks by
    cosine similarity.  Doing the same here would pull in torch and a model
    download, so this class documents the seam instead: give it an `encode`
    callable that maps a list of strings to a list of vectors and
    `SkillRetriever` will use it in place of TF-IDF.
    """

    def __init__(self, encode=None, model_name: str = "Qwen/Qwen3-Embedding-0.6B") -> None:
        self.encode = encode
        self.model_name = model_name

    def available(self) -> bool:
        return self.encode is not None

    def rank(self, query: str, documents: Sequence[str]) -> List[float]:
        if self.encode is None:
            raise RuntimeError(
                "No encoder configured. Pass `encode=` to EmbeddingBackend, or use "
                "retrieval_mode='lexical'."
            )
        vectors = self.encode(list(documents))
        qvec = self.encode([query])[0]

        def cosine(a, b) -> float:
            dot = sum(x * y for x, y in zip(a, b))
            na = math.sqrt(sum(x * x for x in a)) or 1.0
            nb = math.sqrt(sum(y * y for y in b)) or 1.0
            return dot / (na * nb)

        return [cosine(qvec, vec) for vec in vectors]


@dataclass
class RetrievedContext:
    """What gets handed to the agent for one task."""

    skills: List[Skill]
    mistakes: List[Mistake]
    category: Optional[str]
    mode: str

    def as_prompt_text(self) -> str:
        blocks: List[str] = []
        if self.skills:
            blocks.append("SKILLS\n" + "\n".join(s.as_prompt_text() for s in self.skills))
        if self.mistakes:
            blocks.append("LESSONS\n" + "\n".join(m.as_prompt_text() for m in self.mistakes))
        return "\n\n".join(blocks)


class SkillRetriever:
    """Picks the slice of the library that is relevant to one task."""

    def __init__(
        self,
        bank: SkillBank,
        mode: str = "template",
        top_k: int = 4,
        max_mistakes: int = 3,
        embedding_backend: Optional[EmbeddingBackend] = None,
    ) -> None:
        if mode not in ("template", "lexical", "embedding"):
            raise ValueError(f"mode must be template/lexical/embedding, got '{mode}'")
        if mode == "embedding" and (embedding_backend is None or not embedding_backend.available()):
            raise ValueError("mode='embedding' requires a configured EmbeddingBackend")
        self.bank = bank
        self.mode = mode
        self.top_k = top_k
        self.max_mistakes = max_mistakes
        self.embedding_backend = embedding_backend
        self._flat: List[Skill] = bank.all_skills()
        self._index = (
            TfIdfIndex([_skill_document(s) for s in self._flat]) if mode == "lexical" else None
        )

    def retrieve(self, task_description: str, category: Optional[str] = None) -> RetrievedContext:
        category = category or detect_category(task_description)

        if self.mode == "template":
            skills = list(self.bank.task_specific_skills.get(category, [])) if category else []
            skills += self.bank.general_skills[: self.top_k]
        else:
            if not self._flat:
                skills = []
            else:
                documents = [_skill_document(s) for s in self._flat]
                if self.mode == "lexical":
                    scores = self._index.similarities(task_description)
                else:
                    scores = self.embedding_backend.rank(task_description, documents)
                ranked = sorted(zip(scores, range(len(self._flat))), key=lambda pair: (-pair[0], pair[1]))
                skills = [self._flat[idx] for _, idx in ranked[: self.top_k]]

        return RetrievedContext(
            skills=skills,
            mistakes=self.bank.common_mistakes[: self.max_mistakes],
            category=category,
            mode=self.mode,
        )


def _skill_document(skill: Skill) -> str:
    return " ".join([skill.title, skill.principle, skill.when_to_apply])
