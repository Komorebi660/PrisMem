from __future__ import annotations

import json
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Iterator
import requests

from model.LLMBackend import VLLMLLM

from .schema import DataSample, Prediction
from .utils import build_history, judge_prompts


class LongMemEvalAdapter:
    name = "longmemeval"
    judge_llm: VLLMLLM

    def __init__(self, variant: str = "s", data_dir: str | Path = "benchmark/data/longmemeval") -> None:
        self.variant = variant
        self.data_dir = Path(data_dir)

    def load(self) -> list[DataSample]:
        data_path = self._ensure_data_file()

        # S supplies the development pool; M uses a 200-question test subset
        # (34 per type across 5 types + all 30 single-session-preference questions).
        if self.variant == "s":
            rows = _iter_json_array(data_path)
        else:
            by_type: dict[str, list[str]] = {}
            for row in _iter_json_array(data_path):
                by_type.setdefault(str(row["question_type"]), []).append(str(row["question_id"]))

            chosen = set()
            for question_type, ids in by_type.items():
                count = min(34, len(ids))
                chosen.update(random.Random(f"42:{question_type}").sample(sorted(ids), count))

            rows = (
                row for row in _iter_json_array(data_path)
                if str(row["question_id"]) in chosen
            )

        samples = []
        for row in rows:
            sessions = []
            for date_text, _, turns in zip(
                row["haystack_dates"],
                row["haystack_session_ids"],
                row["haystack_sessions"],
            ):
                text = str(date_text)
                date_format = "%Y/%m/%d (%a) %H:%M" if "(" in text else "%Y/%m/%d"
                try:
                    parsed_date = datetime.strptime(text, date_format)
                except ValueError as error:
                    raise ValueError(f"Unsupported LongMemEval timestamp: {text!r}") from error
                sessions.append({"date": parsed_date, "messages": turns})

            sessions.sort(key=lambda session: session["date"])

            golden_snippets = []
            for session in sessions:
                for turn in session["messages"]:
                    if turn.get("has_answer"):
                        golden_snippets.append(str(turn["content"]))

            question_id = str(row["question_id"])
            sample_id = f"longmemeval/{self.variant}/{question_id}"
            question = str(row["question"])
            question_date = str(row["question_date"])
            query = (
                f"Current Date: {question_date}\n"
                f"Question: {question}\n"
                "Answer based only on the available conversation history."
            )
            samples.append(DataSample(
                id=sample_id,
                group_id=sample_id,
                history=build_history(sessions),
                question=question,
                query=query,
                answer=str(row["answer"]),
                type=str(row["question_type"]),
                golden_snippets=golden_snippets,
                meta_dict={
                    "question_id": question_id,
                    "question_date": question_date,
                    "abstention": question_id.endswith("_abs"),
                    "answer_session_ids": [str(value) for value in row.get("answer_session_ids", [])],
                    "dataset_variant": self.variant,
                },
            ))

        samples.sort(key=lambda sample: sample.id)
        return samples

    def _ensure_data_file(self) -> Path:
        filename, expected_size = {
            "s": ("longmemeval_s_cleaned.json", 277_383_467),
            "m": ("longmemeval_m_cleaned.json", 2_737_100_077),
        }[self.variant]
        self.data_dir.mkdir(parents=True, exist_ok=True)
        data_path = self.data_dir / filename
        if data_path.exists():
            if data_path.stat().st_size == expected_size:
                return data_path
            data_path.unlink(missing_ok=True)

        partial_path = data_path.with_name(f".{data_path.name}.{os.getpid()}.part")
        try:
            with requests.get(
                f"https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/{filename}",
                stream=True, timeout=(10, 120),
            ) as response:
                response.raise_for_status()
                with partial_path.open("wb") as file:
                    for chunk in response.iter_content(chunk_size=8 * 1024 * 1024):
                        if chunk:
                            file.write(chunk)
            actual_size = partial_path.stat().st_size
            if actual_size != expected_size:
                raise RuntimeError(
                    f"Downloaded {filename} has {actual_size} bytes; expected {expected_size}"
                )
            partial_path.replace(data_path)
        except BaseException:
            partial_path.unlink(missing_ok=True)
            raise
        return data_path

    def judge(self, predictions: list[Prediction], *, workers: int) -> None:
        responses = judge_prompts(self.judge_llm, map(_judge_prompt, predictions), workers=workers, max_out_tokens=32)
        for prediction, response in zip(predictions, responses):
            prediction.score = float("yes" in response.lower())


def _iter_json_array(path: Path, chunk_size: int = 1024 * 1024) -> Iterator[dict]:
    """Yield one object at a time from a top-level JSON array."""
    decoder = json.JSONDecoder()
    buffer = ""
    position = 0
    started = False
    finished = False

    with path.open(encoding="utf-8") as file:
        while not finished:
            chunk = file.read(chunk_size)
            if not chunk and position >= len(buffer):
                break
            buffer = buffer[position:] + chunk
            position = 0

            while True:
                while position < len(buffer) and buffer[position].isspace():
                    position += 1
                if not started:
                    if position >= len(buffer):
                        break
                    if buffer[position] != "[":
                        raise ValueError(f"{path} must contain a top-level JSON array")
                    started = True
                    position += 1
                    continue
                while position < len(buffer) and (
                    buffer[position].isspace() or buffer[position] == ","
                ):
                    position += 1
                if position >= len(buffer):
                    break
                if buffer[position] == "]":
                    finished = True
                    position += 1
                    break
                try:
                    value, position = decoder.raw_decode(buffer, position)
                except json.JSONDecodeError:
                    if chunk:
                        break
                    raise
                if not isinstance(value, dict):
                    raise ValueError(f"{path} contains a non-object array item")
                yield value

    if not finished:
        raise ValueError(f"{path} contains an incomplete JSON array")


def _judge_prompt(prediction: Prediction) -> str:
    sample = prediction.sample
    if sample.meta_dict["abstention"]:
        template = (
            "I will give you an unanswerable question, an explanation, and a response from a model. "
            "Please answer yes if the model correctly identifies the question as unanswerable. The "
            "model could say that the information is incomplete, or some other information is given "
            "but the asked information is not.\n\nQuestion: {}\n\nExplanation: {}\n\nModel "
            "Response: {}\n\nDoes the model correctly identify the question as unanswerable? "
            "Answer yes or no only."
        )
    elif sample.type in {"single-session-user", "single-session-assistant", "multi-session"}:
        template = (
            "I will give you a question, a correct answer, and a response from a model. Please answer "
            "yes if the response contains the correct answer. Otherwise, answer no. If the response "
            "is equivalent to the correct answer or contains all the intermediate steps to get the "
            "correct answer, you should also answer yes. If the response only contains a subset of "
            "the information required by the answer, answer no.\n\nQuestion: {}\n\nCorrect Answer: "
            "{}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
        )
    elif sample.type == "temporal-reasoning":
        template = (
            "I will give you a question, a correct answer, and a response from a model. Please answer "
            "yes if the response contains the correct answer. Otherwise, answer no. If the response "
            "is equivalent to the correct answer or contains all the intermediate steps to get the "
            "correct answer, you should also answer yes. If the response only contains a subset of "
            "the information required by the answer, answer no. In addition, do not penalize "
            "off-by-one errors for the number of days. If the question asks for the number of "
            "days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days "
            "when the answer is 18), the model's response is still correct.\n\nQuestion: {}\n\n"
            "Correct Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes "
            "or no only."
        )
    elif sample.type == "knowledge-update":
        template = (
            "I will give you a question, a correct answer, and a response from a model. Please answer "
            "yes if the response contains the correct answer. Otherwise, answer no. If the response "
            "contains some previous information along with an updated answer, the response should be "
            "considered as correct as long as the updated answer is the required answer.\n\nQuestion: "
            "{}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer "
            "yes or no only."
        )
    elif sample.type == "single-session-preference":
        template = (
            "I will give you a question, a rubric for desired personalized response, and a response "
            "from a model. Please answer yes if the response satisfies the desired response. "
            "Otherwise, answer no. The model does not need to reflect all the points in the rubric. "
            "The response is correct as long as it recalls and utilizes the user's personal "
            "information correctly.\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: {}\n\nIs the "
            "model response correct? Answer yes or no only."
        )
    else:
        raise ValueError(f"Unsupported LongMemEval question type: {sample.type}")
    return template.format(sample.question, sample.answer, prediction.output)