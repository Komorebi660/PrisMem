from __future__ import annotations

import random
import re
from datetime import datetime, timedelta
from pathlib import Path
from datasets import load_dataset

from model.LLMBackend import LLMBackendError, VLLMLLM

from .schema import DataSample, Prediction
from .utils import build_history, judge_prompts


class AMAAdapter:
    name = "ama"
    judge_llm: VLLMLLM

    def load(self) -> list[DataSample]:
        dataset = load_dataset(
            "AMA-bench/AMA-bench",
            split="test",
            cache_dir=str(Path("benchmark/data")),
        )
        by_domain: dict[str, list[dict]] = {}
        for episode in dataset:
            by_domain.setdefault(episode["domain"], []).append(episode)

        samples = []
        rng = random.Random(42)
        for domain in sorted(by_domain):
            episodes = sorted(by_domain[domain], key=lambda episode: str(episode["episode_id"]))
            rng.shuffle(episodes)
            development_count = round(len(episodes) * 0.7)
            train_count = round(development_count * 4 / 7)

            for index, episode in enumerate(episodes):
                if index < train_count:
                    split = "train"
                elif index < development_count:
                    split = "validation"
                else:
                    split = "test"

                group_id = f"ama/{episode['episode_id']}"
                messages = []
                for turn in episode["trajectory"]:
                    for role, field in (("user", "action"), ("assistant", "observation")):
                        content = f"[Turn {turn['turn_idx']} {field}]\n{turn[field] or ''}"
                        messages.append({"role": role, "content": content})

                history = build_history(
                    [{"date": datetime(2000, 1, 1), "messages": messages}],
                    step=timedelta(seconds=1),
                )
                metadata = {
                    "episode_id": episode["episode_id"],
                    "domain": domain,
                    "task": episode["task"],
                    "task_type": episode["task_type"],
                    "split": split,
                }

                for qa in episode["qa_pairs"]:
                    query = (
                        f"Task: {episode['task']}\n\n{qa['question']}\n\n"
                        "Answer only from the provided history. Be direct and concise."
                    )
                    samples.append(DataSample(
                        id=f"{group_id}/{qa['question_uuid']}",
                        group_id=group_id,
                        history=history,
                        question=qa["question"],
                        query=query,
                        answer=qa["answer"],
                        type=qa["type"],
                        meta_dict=metadata,
                    ))

        return samples

    def judge(self, predictions: list[Prediction], *, workers: int) -> None:
        prompts = [
            (
                "Evaluate whether the predicted answer correctly answers the question using the golden answer as reference.\n\n"
                f"Task description: {pred.sample.meta_dict['task']}\n"
                f"Task type: {pred.sample.meta_dict['task_type']}\n"
                f"Episode ID: {pred.sample.meta_dict['episode_id']}\n"
                f"Question: {pred.sample.question}\n"
                f"Golden answer: {pred.answer}\n"
                f"Predicted answer: {pred.output}\n\n"
                "Check factual correctness, completeness of the key information, and relevance to the question. "
                "Equivalent wording is acceptable. Reply only yes if the predicted answer is correct, or no otherwise."
            )
            for pred in predictions
        ]

        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "ama_judgment",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {"decision": {"type": "string", "enum": ["yes", "no"]}},
                    "required": ["decision"],
                    "additionalProperties": False,
                },
            },
        }
        responses = judge_prompts(
            self.judge_llm,
            prompts,
            workers=workers,
            max_out_tokens=32,
            response_format=response_format,
        )

        scores = []
        for response in responses:
            cleaned = re.sub(r"<think>.*?</think>", "", response, flags=re.IGNORECASE | re.DOTALL)
            decisions = re.findall(r"\b(yes|no)\b", cleaned.lower())
            if not decisions:
                raise LLMBackendError(f"AMA judge returned no yes/no decision: {cleaned}")
            scores.append(float(decisions[-1] == "yes"))

        for prediction, score in zip(predictions, scores):
            prediction.score = score
