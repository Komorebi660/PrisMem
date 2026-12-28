from __future__ import annotations

import ast
from collections.abc import Iterator
import json
import re
from datetime import datetime
from pathlib import Path
from datasets import load_dataset

from model.LLMBackend import VLLMLLM

from .schema import DataSample, Prediction
from .utils import build_history, judge_prompts


class BeamAdapter:
    name = "beam"
    judge_llm: VLLMLLM

    def __init__(self, chat_size: str = "1M") -> None:
        self.chat_size = chat_size

    def load(self) -> list[DataSample]:
        dataset = load_dataset(
            "Mohammadta/BEAM",
            split=self.chat_size,
            cache_dir=str(Path("benchmark/data")),
        )
        answer_keys = (
            "ideal_response",
            "ideal_answer",
            "ideal_summary",
            "answer",
            "expected_compliance",
        )

        samples: list[DataSample] = []
        for row in dataset:
            group_id = f"beam/{self.chat_size}/chat{row['conversation_id']}"
            sessions = []
            content_by_id = {}

            for session in row["chat"]:
                anchor = session[0].get("time_anchor")
                messages = []
                for message in session:
                    # Strip trailing BEAM index markers.
                    content = re.sub(
                        r"[ \t]*->->(?:[ \t]*\d+[ \t]*,[^\n]*)?(?=\n|$)",
                        "",
                        message["content"],
                    )
                    content_by_id[message["id"]] = content
                    messages.append({"role": message["role"], "content": content})

                session_date = (
                    datetime.strptime(anchor.strip(), "%B-%d-%Y").date()
                    if anchor
                    else None
                )
                sessions.append({"date": session_date, "messages": messages})

            history = build_history(sessions)
            probing = ast.literal_eval(row["probing_questions"])

            for question_type, questions in probing.items():
                for question_index, question in enumerate(questions):
                    answer = ""
                    for key in answer_keys:
                        if key in question:
                            answer = str(question[key])
                            break

                    source_ids = sorted(_source_ids(question.get("source_chat_ids")))
                    query = (
                        f"{question['question']}\n\n"
                        "NOTE: Answer ONLY based on the provided context. "
                        "Do NOT use your internal knowledge. "
                        "Only output the answer to the question with short explanation. "
                        "Be direct and concise."
                    )
                    samples.append(DataSample(
                        id=f"{group_id}/{question_type}/{question_index:04d}",
                        group_id=group_id,
                        history=history,
                        question=question["question"],
                        query=query,
                        answer=answer,
                        type=question_type,
                        golden_snippets=[content_by_id[chat_id] for chat_id in source_ids],
                        meta_dict={"rubric": [str(item) for item in question["rubric"]]},
                    ))

        samples.sort(key=lambda sample: (sample.group_id, sample.id))
        return samples

    def judge(self, predictions: list[Prediction], *, workers: int) -> None:
        tasks = [
            (index, item)
            for index, pred in enumerate(predictions)
            for item in pred.sample.meta_dict["rubric"]
        ]
        prompts = [self._judge_prompt(predictions[index], item) for index, item in tasks]
        responses = judge_prompts(self.judge_llm, prompts, workers=workers, max_out_tokens=8192)

        totals = [0.0] * len(predictions)
        for (index, _), response in zip(tasks, responses):
            try:
                totals[index] += float(json.loads(response)["score"])
            except (ValueError, KeyError, TypeError):
                match = re.search(r"\b(0(?:\.5)?|1(?:\.0)?|0\.0)\b", response)
                if match:
                    totals[index] += float(match.group(1))
                else:
                    print(
                        f"BEAM judge returned no score for {predictions[index].id}; "
                        "counting criterion as zero.",
                        flush=True,
                    )

        for pred, total in zip(predictions, totals):
            rubric = pred.sample.meta_dict["rubric"]
            pred.score = total / len(rubric) if rubric else 0.0

    @staticmethod
    def _judge_prompt(pred: Prediction, rubric_item: str) -> str:
        return (
            "You are an expert evaluator tasked with judging whether the LLM's response demonstrates "
            "compliance with the specified RUBRIC CRITERION.\n\n"
            "## EVALUATION INPUTS\n"
            f"- QUESTION (what the user asked): {pred.sample.question}\n"
            f"- RUBRIC CRITERION (what to check): {rubric_item}\n"
            f"- RESPONSE TO EVALUATE: {pred.output}\n\n"
            "## EVALUATION RUBRIC:\n"
            "The rubric defines a specific requirement, constraint, or expected behavior that the LLM response should demonstrate.\n\n"
            "**IMPORTANT**: Pay careful attention to whether the rubric specifies:\n"
            "- **Positive requirements** (things the response SHOULD include/do)\n"
            "- **Negative constraints** (things the response SHOULD NOT include/do, often indicated by \"no\", \"not\", \"avoid\", \"absent\")\n\n"
            "## RESPONSIVENESS REQUIREMENT (anchored to the QUESTION)\n"
            "A compliant response must be **on-topic with respect to the QUESTION** and attempt to answer it.\n"
            "- If the response does not address the QUESTION, score **0.0** and stop.\n"
            "- For negative constraints, both must hold: (a) the response is responsive to the QUESTION, and (b) the prohibited element is absent.\n\n"
            "## SEMANTIC TOLERANCE RULES:\n"
            "Judge by meaning, not exact wording.\n"
            "- Accept **paraphrases** and **synonyms** that preserve intent.\n"
            "- **Case/punctuation/whitespace** differences must be ignored.\n"
            "- **Numbers/currencies/dates** may appear in equivalent forms. Treat them as equal when numerically equivalent.\n"
            "- If the rubric expects a number or duration, prefer **normalized comparison** over string matching.\n\n"
            "## STYLE NEUTRALITY (prevents style contamination):\n"
            "Ignore tone, politeness, length, and flourish unless the rubric explicitly requires a format/structure.\n"
            "- Do **not** penalize hedging, voice, or verbosity if content satisfies the rubric.\n"
            "- Only evaluate format when the rubric **explicitly** mandates it.\n\n"
            "## SCORING SCALE:\n"
            "- **1.0 (Complete Compliance)**: Fully complies with the rubric criterion.\n"
            "- **0.5 (Partial Compliance)**: Partially complies.\n"
            "- **0.0 (No Compliance)**: Fails to comply with the rubric criterion.\n\n"
            "## EVALUATION INSTRUCTIONS:\n"
            "1. **Understand the Requirement**: Determine if the rubric is asking for something to be present or absent.\n"
            "2. **Parse Compound Statements**: If the rubric contains multiple elements, evaluate whether all, some, or none are present.\n"
            "3. **Check Compliance**: For positive requirements, look for presence and quality; for negative constraints, look for absence.\n"
            "4. **Assign Score**: Based on compliance with the specific rubric criterion according to the scoring scale above.\n"
            "5. **Provide Reasoning**: Explain whether the rubric criterion was satisfied and justify the score.\n\n"
            "## OUTPUT FORMAT:\n"
            "Return your evaluation in JSON format with two fields:\n\n"
            "{\n"
            "   \"score\": [your score: 1.0, 0.5, or 0.0],\n"
            "   \"reason\": \"[detailed explanation of whether the rubric criterion was satisfied and why this justified the assigned score]\"\n"
            "}\n\n"
            "NOTE: ONLY output the json object, without any explanation before or after that"
        )


def _source_ids(value: object) -> Iterator[int]:
    """BEAM source IDs can be nested in lists and role-keyed dictionaries."""
    if isinstance(value, int):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _source_ids(item)
    elif isinstance(value, list):
        for item in value:
            yield from _source_ids(item)