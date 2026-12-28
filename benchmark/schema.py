from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from model.LLMBackend import VLLMLLM


@dataclass(frozen=True)
class DataSample:
    id: str
    # Samples sharing a group_id reuse one loaded history.
    group_id: str
    # Input history context: one {role, content, time} list per session.
    history: list[list[dict]]
    # Clean question, used for retrieval.
    question: str
    # Question with benchmark-specific instructions/options.
    query: str
    answer: str
    type: str
    # Evaluation-side reference evidence snippets; empty when unannotated.
    golden_snippets: list[str] = field(default_factory=list)
    # Extra benchmark-specific fields, e.g. BEAM rubrics or LongMemEval dates.
    meta_dict: dict = field(default_factory=dict)


@dataclass
class Prediction:
    # The sample this prediction answers (source of id / question / answer).
    sample: DataSample
    # Raw model output.
    output: str
    # Judged score in [0, 1].
    score: float = 0.0
    # The answer-phase LLM input (construct_prompt output).
    answer_prompt: str | None = None

    @property
    def id(self) -> str:
        return self.sample.id

    @property
    def answer(self) -> str:
        return self.sample.answer


class BenchmarkAdapter(Protocol):
    name: str
    judge_llm: VLLMLLM

    # Load benchmark rows into the unified DataSample format.
    def load(self) -> list[DataSample]:
        ...

    # Judge predictions in place, writing each one's score onto its .score field.
    def judge(self, predictions: list[Prediction], *, workers: int) -> None:
        ...