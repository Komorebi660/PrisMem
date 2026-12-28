from __future__ import annotations

import json
import random
from dataclasses import replace
from datetime import date, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Iterable

from common import TokenBatcher, blocks, extract_json, generate_json, parallel_map, write_json
from model.LLMBackend import VLLMLLM

from .schema import DataSample

BENCHMARK_DIR = Path(__file__).resolve().parent


def judge_prompts(
    judge_llm: VLLMLLM,
    prompts: Iterable[str],
    *,
    workers: int,
    max_out_tokens: int | None = None,
    response_format: dict | None = None,
) -> list[str]:
    """Judge prompts concurrently and return responses in input order."""
    run = partial(
        judge_llm.run,
        temperature=0,
        max_out_tokens=max_out_tokens,
        response_format=response_format,
    )
    return parallel_map(run, prompts, max_workers=workers)


def build_history(sessions: list[dict], step: timedelta | None = None) -> list[list[dict]]:
    """Convert raw sessions into timestamped message lists.

    When ``step`` is provided, messages are spaced apart by ``step``; otherwise
    every message in a session shares that session's timestamp.
    """
    # Backfill missing session dates from the next dated session.
    days: list[date | datetime | None] = [None] * len(sessions)
    inherited: date | datetime | None = None
    for index in range(len(sessions) - 1, -1, -1):
        inherited = sessions[index]["date"] or inherited
        days[index] = inherited

    history: list[list[dict]] = []
    sent = 0
    for session, day in zip(sessions, days):
        if isinstance(day, datetime):
            start = day
        else:
            start = datetime.combine(day, datetime.min.time())

        messages = []
        for offset, message in enumerate(session["messages"]):
            timestamp = start + step * (sent + offset) if step else start
            messages.append({
                "role": str(message["role"]).lower(),
                "content": str(message["content"]),
                "time": timestamp,
            })

        history.append(messages)
        sent += len(messages)

    return history


def _sorted_beam_group_ids(samples: list[DataSample]) -> list[str]:
    group_ids = {sample.group_id for sample in samples}
    return sorted(group_ids, key=lambda group_id: int(group_id.rsplit("chat", 1)[1]))


def split_evolution_samples(
    samples: list[DataSample],
    benchmark: str,
) -> tuple[list[DataSample], list[DataSample]]:
    """Separate the development pool from the fixed held-out questions."""
    if benchmark == "beam":
        held_out_groups = set(_sorted_beam_group_ids(samples)[14:])
        dev = [sample for sample in samples if sample.group_id not in held_out_groups]
        held_out = [sample for sample in samples if sample.group_id in held_out_groups]
        return dev, held_out

    if benchmark == "ama":
        dev = [sample for sample in samples if sample.meta_dict["split"] != "test"]
        held_out = [sample for sample in samples if sample.meta_dict["split"] == "test"]
        return dev, held_out

    ids_by_type: dict[str, list[str]] = {}
    for sample in samples:
        ids_by_type.setdefault(sample.type, []).append(sample.id)

    test_ids = set()
    for question_type, sample_ids in ids_by_type.items():
        size = 10 if question_type == "single-session-preference" else 38
        sampled = random.Random(f"42:{question_type}").sample(sorted(sample_ids), size)
        test_ids.update(sampled)

    dev = [sample for sample in samples if sample.id not in test_ids]
    held_out = [sample for sample in samples if sample.id in test_ids]
    return dev, held_out


def load_development_data(
    samples: list[DataSample],
    *,
    benchmark: str,
    capabilities: dict[str, str],
    path: Path | None,
    llm,
    workers: int,
) -> tuple[list[DataSample], list[DataSample], dict]:
    """Return training samples, validation samples and their capability labels."""
    if benchmark == "ama":
        samples = _load_ama_evidence(samples, llm, workers)
        train = [sample for sample in samples if sample.meta_dict["split"] == "train"]
        val = [sample for sample in samples if sample.meta_dict["split"] == "validation"]
    elif benchmark == "beam":
        validation_groups = set(_sorted_beam_group_ids(samples)[:6])
        train = [sample for sample in samples if sample.group_id not in validation_groups]
        val = [sample for sample in samples if sample.group_id in validation_groups]
    else:
        # LongMemEval uses a fixed 60/60 subset of the development pool.
        train_counts = {
            "single-session-user": 10,
            "single-session-assistant": 8,
            "single-session-preference": 10,
            "multi-session": 11,
            "temporal-reasoning": 11,
            "knowledge-update": 10,
        }
        samples_by_type: dict[str, list[DataSample]] = {}
        for sample in samples:
            samples_by_type.setdefault(sample.type, []).append(sample)

        train = []
        val = []
        for question_type, count in train_counts.items():
            group = sorted(samples_by_type[question_type], key=lambda sample: sample.id)
            random.Random(f"42:{question_type}").shuffle(group)
            val.extend(group[:10])
            train.extend(group[10:10 + count])

        train.sort(key=lambda sample: sample.id)
        val.sort(key=lambda sample: sample.id)

    label_path = path or (BENCHMARK_DIR / "capabilities" / f"{benchmark}-{len(capabilities)}.json")
    labels = _load_labels(
        train + val,
        label_path,
        capabilities,
        llm,
        workers,
        explicit=path is not None,
    )
    return train, val, labels


def _read_annotations(path: Path, validate, *, explicit: bool = False) -> dict | None:
    """Read and validate cached annotations; only shared caches are auto-regenerated."""
    try:
        return validate(json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        if explicit:
            raise
        print(f"Generating missing annotations: {path}", flush=True)
    except ValueError as error:
        if explicit:
            raise
        print(f"Regenerating invalid shared annotations at {path}: {error}", flush=True)
    return None


def _load_labels(
    samples: list[DataSample],
    path: Path,
    capabilities: dict[str, str],
    llm,
    workers: int,
    *,
    explicit: bool,
) -> dict:
    sample_ids = {sample.id for sample in samples}
    if not samples or len(sample_ids) != len(samples):
        raise ValueError("PrisMem capability classification requires nonempty unique samples")

    def valid_label(label: object) -> bool:
        if not isinstance(label, dict):
            return False
        primary = label.get("primary")
        secondary = label.get("secondary")
        if not isinstance(primary, str) or primary not in capabilities:
            return False
        if not isinstance(secondary, list) or len(secondary) > 2:
            return False
        if not all(isinstance(item, str) and item in capabilities for item in secondary):
            return False
        return len(set(secondary)) == len(secondary) and primary not in secondary

    def validate(payload):
        rows = payload.get("labels") if isinstance(payload, dict) else None
        is_valid = (
            isinstance(rows, list)
            and len(rows) == len(samples)
            and all(valid_label(row) and isinstance(row.get("id"), str) for row in rows)
            and {row["id"] for row in rows} == sample_ids
        )
        if not is_valid:
            raise ValueError(
                f"{path}: expected one label per development sample using only the "
                f"{len(capabilities)} selected capabilities: {', '.join(capabilities)}"
            )
        return payload

    def classify(sample: DataSample) -> dict:
        prompt = (
            "Determine which long-term-memory capabilities are required to answer the current question correctly. "
            "Use the question, golden evidence, and golden answer together to identify the memory operation the question tests.\n\n"
            "Capabilities:\n\n"
            + "\n".join(f"- {name}: {text}" for name, text in capabilities.items())
            + "\n\nChoose exactly one primary capability: the capability whose failure would most directly prevent a "
            "correct answer. Add zero, one, or two distinct secondary capabilities only when they are also genuinely required."
        )
        if "adversarial" in capabilities:
            prompt += (
                " For example, a contradiction whose resolution depends on recency can use adversarial as primary "
                "and temporal as secondary; a changed preference can use preference_extraction and temporal."
            )
        prompt += (
            "\n\nReturn exactly one JSON object and no other text:\n\n"
            '{\n  "primary": "<one allowed capability>",\n  "secondary": ["<zero to two other allowed capabilities>"]\n}'
            f"\n\nAllowed capabilities are only {', '.join(capabilities)}."
            f"\n\nQuestion:\n{sample.question}"
            f"\n\nGolden evidence:\n{json.dumps(sample.golden_snippets, ensure_ascii=False)}"
            f"\n\nGolden answer:\n{sample.answer}\n\nResponse:"
        )

        system_prompt = (
            "You are a classifier agent. Classify the question according to the memory-related "
            "capabilities it requires. Return exactly the requested JSON object."
        )
        for _ in range(3):
            raw = llm.run(prompt, system_prompt=system_prompt, json_object=True)
            label = extract_json(raw)
            if valid_label(label):
                return {
                    "id": sample.id,
                    "primary": label["primary"],
                    "secondary": label["secondary"],
                }
        raise RuntimeError(f"capability classification failed three times for {sample.id}")

    payload = _read_annotations(path, validate, explicit=explicit)
    if payload is None:
        payload = {"labels": parallel_map(classify, samples, max_workers=workers)}
        write_json(path, payload)

    return {
        row["id"]: {"primary": row["primary"], "secondary": row["secondary"]}
        for row in payload["labels"]
    }


def _load_ama_evidence(samples: list[DataSample], llm, workers: int) -> list[DataSample]:
    """Load or generate evidence IDs and attach the matching source passages."""
    groups: dict[str, list[DataSample]] = {}
    for sample in samples:
        groups.setdefault(sample.group_id, []).append(sample)

    # All questions in a trajectory share one message:part lookup table.
    sources: dict[str, dict[str, str]] = {}
    for group in groups.values():
        passages = {}
        message_id = 0
        for session in group[0].history:
            for message in session:
                text = message["content"]
                parts = [text] if len(text) <= 8_000 else blocks(text, width=8_000)
                for part_id, passage in enumerate(parts):
                    passages[f"{message_id}:{part_id}"] = passage
                message_id += 1

        for sample in group:
            sources[sample.id] = passages

    if not samples or len(sources) != len(samples):
        raise ValueError("evidence annotation requires nonempty unique samples")

    def validate(payload, allowed=sources):
        rows = payload.get("evidence") if isinstance(payload, dict) else None
        if not isinstance(rows, list) or len(rows) != len(allowed):
            raise ValueError("return one evidence entry per question")

        seen = set()
        for row in rows:
            question_id = row.get("id") if isinstance(row, dict) else None
            if not isinstance(question_id, str) or question_id not in allowed or question_id in seen:
                raise ValueError("evidence question IDs must match the supplied questions exactly once")
            seen.add(question_id)

            source_ids = row.get("source_ids")
            valid_ids = (
                isinstance(source_ids, list)
                and all(isinstance(key, str) and key in allowed[question_id] for key in source_ids)
                and len(set(source_ids)) == len(source_ids)
            )
            if not valid_ids:
                raise ValueError("source_ids must be unique IDs from the supplied history")

        return payload

    def annotate(group: list[DataSample]) -> list[dict]:
        # Requests use short trajectory-local IDs; the cache uses full sample IDs.
        questions = [
            {"id": str(i), "question": sample.question, "answer": sample.answer}
            for i, sample in enumerate(group)
        ]
        prompt = (
            "Locate original source passages needed to answer each question. Use the reference answer as "
            "a guide, not as a substitute for the history. Include relevant evidence even when it contradicts "
            "the reference answer. Cover every part of the question: facts, state changes, and causal conditions. "
            "For counts, frequencies, lists, or cumulative changes, select every relevant event within the "
            "question's scope, including repeated identical actions at different positions; a summary or "
            "representative occurrence is not enough. Distinguish executed actions and observed outcomes from "
            "available actions, plans, and quoted examples. For comparisons and transitions, include the relevant "
            "before/after states and intervening actions. Omit unrelated mentions and redundant descriptions of "
            "the same event, not distinct events. Source IDs have the form message:part. Return an empty list "
            "when this history section contains no relevant evidence.\n\n"
            'Return JSON: {"evidence": [{"id": "<question id>", "source_ids": ["<source id>"]}]}. '
            "Include every question exactly once.\n\n"
            f"Task: {group[0].meta_dict['task']}\n\n"
            f"Questions and reference answers:\n{json.dumps(questions, ensure_ascii=False)}\n\n"
            "History:\n"
        )

        ask = partial(llm.run, json_object=True)
        passages = sources[group[0].id]
        selected = {question["id"]: set() for question in questions}
        ids = list(passages)
        parts = [f"[{key}]\n{passages[key]}" for key in ids]

        for span, history in TokenBatcher(llm.llm_name).batch_texts(parts):
            chunk_ids = set(ids[span])
            chunk_allowed = {qid: chunk_ids for qid in selected}
            response, error = generate_json(
                ask,
                prompt + history,
                partial(validate, allowed=chunk_allowed),
            )
            if response is None:
                raise ValueError(f"evidence annotation failed for {group[0].group_id}: {error}")

            for row in response["evidence"]:
                selected[row["id"]].update(row["source_ids"])

        print(f"[evidence] {group[0].group_id}: {len(group)} questions, {len(passages)} passages", flush=True)
        return [
            {
                "id": sample.id,
                "source_ids": [key for key in passages if key in selected[str(i)]],
            }
            for i, sample in enumerate(group)
        ]

    path = BENCHMARK_DIR / "evidence" / "amabench.json"
    payload = _read_annotations(path, validate)
    if payload is None:
        rows = parallel_map(annotate, groups.values(), max_workers=workers)
        payload = {"evidence": [row for group in rows for row in group]}
        write_json(path, payload)

    annotations = {row["id"]: row["source_ids"] for row in payload["evidence"]}
    return [
        replace(
            sample,
            golden_snippets=[sources[sample.id][key] for key in annotations[sample.id]],
        )
        for sample in samples
    ]
