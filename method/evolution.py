"""Shared evolution prompts, program evaluation, and search state."""
from __future__ import annotations

import math
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from threading import Lock
from typing import Iterable, Mapping
import numpy as np

from benchmark.schema import DataSample, Prediction
from common import extract_json, write_json
from model import LLMBackendError

from .diagnostics import LENGTH_METRICS, METRIC_DEFINITIONS, build_diagnostic_cases, locate_unique_evidence
from .program import OUT_CHAR_BUDGET, Variant, check_patch, error_stage, program_error_feedback
from .runtime import Backend, PrisMemManager, TaskBudget


COLD_START_ROUNDS = 5
INTEGRATION_ROUNDS = 3
ATTEMPTS = 3
CAPABILITIES: dict[str, str] = {}


def capability_overview() -> str:
    return (
        f"The Memory Program is evaluated on {len(CAPABILITIES)} capabilities over accumulated user-assistant dialogues:\n"
        + "\n".join(f"- {name}: {description}" for name, description in CAPABILITIES.items())
        + "\n\nUse these capability requirements to guide reflection and revision, considering both the intended improvement and its effects on other capabilities."
    )


SYSTEM_PROMPT = "You are an expert in long-term memory systems for LLM agents. Think carefully, ground every conclusion in the supplied implementation and measurements, and return exactly the requested format."


CODING_TASK = f"""You are improving a memory system serving many long dialogues between a user and an assistant. The system uses an external LLM to generate multiple MemoryUnits from each dialogue segment. It passes all units from each source session and the raw session text with timestamp to Memory.index in chronological order, building memory incrementally across sessions. For each question, the external LLM generates a typed Query, which is passed to Memory.retrieve once. The retrieved text and AnswerInstruction are then provided to the answer LLM. The goal is to maximize answer accuracy within a {OUT_CHAR_BUDGET}-character retrieval budget. Consider the recall-precision trade-off throughout the entire memory pipeline: each memory unit should retain sufficient factual information while avoiding unnecessary noise. Too little retrieval may miss key evidence, while too much may interfere with answering.

The test questions cover temporal reasoning, evidence connected across sessions, facts updated over time, contradictions that must be surfaced, abstention when dialogue contains no answer, and long-term preferences or instructions that should guide an answer.

Implement the requested change based on the diagnosis feedback for the current implementation; do not broaden it into an unrelated redesign. Implement the requested algorithm efficiently without sacrificing its intended functionality or accuracy."""

MEMORY_INTERFACE = f"""Design a Memory Program for user–assistant dialogues. The harness extracts MemoryUnits per segment, indexes each session, creates a Query per question, and answers using retrieved text and AnswerInstruction. Extraction and indexing preserve reusable evidence; retrieval selects evidence for the current question.

Implement the following three classes:

1. **MemoryUnit** (dataclass): Defines what information is captured as memory units from source text.
   - Must be a @dataclass with typed fields
   - An external LLM independently extracts several JSON instances matching the field definitions from each segment and its supplied source context.
   - Use only str, int, float, bool, list[str], and their Optional forms; the harness constructs instances from the generated JSON.
   - Use `field(metadata={{"description": "..."}})` to describe fields — descriptions are shown to the LLM that populates instances
   - Represent self-contained facts or coherent groups of details. Keep exact values, units, list membership, and qualifications tied to the correct entities and relations, including details that distinguish separate events or states.
   - Preserve attribution and distinguish reports, plans, suggestions, examples, and adopted decisions. Retain supported acceptance, revisions, and reported completion.
   - Distinguish statement time, actual or planned event time, and when a state or instruction applies. Preserve the source's precision and uncertainty.
   - Retain available source references and ordering cues. Keep unresolved references with enough local context for later interpretation.

2. **Query** (dataclass): Defines what parameters are used when retrieving from memory.
   - Must be a @dataclass with typed fields
   - An external LLM generates one JSON instance from the question, Query schema, and QueryPlanningInstruction.
   - Same JSON-compatible type restriction and field description support as MemoryUnit
   - Describe the requested information and operation, retaining identifying details, entities, relations, conditions, and scope.
   - Express the requested temporal perspective. Retain relative-time expressions and references given in the question; describe history-dependent references as retrieval needs.
   - Keep specific lookups focused; describe complementary evidence needs when several facts, stages, or instances must be combined.
   - For new requests, describe the circumstances that determine which historical preferences, instructions, or constraints apply. Express retrieval needs rather than assumed historical facts.

3. **Memory** (class): The core memory system.
   - `__init__(self, backend)`: Receives a Backend with:
     - `backend.ask(prompt, system_prompt=None, json_object=False) -> str`: LLM for reasoning, summarization, or reranking
     - `backend.embed(texts: list[str]) -> np.ndarray`: one L2-normalized embedding row per input text
   - `index(self, units: list[MemoryUnit], raw_text: str) -> None`: Incrementally index one source session. `units` contains all valid MemoryUnits generated from that session and may be empty. `raw_text` is the raw session text with timestamp. Calls occur in chronological order.
     - Link related records across segments and sessions, preserving context, event sequences, state changes, and the order in which information was introduced or revised.
     - Merge compatible accounts of the same fact or occurrence while retaining complementary details and source links. Preserve meaningful differences in values, negation, identity, conditions, time, and statement status.
     - Resolve references and aliases where supported. Link corrections and conflicting claims to their entities and relations, keeping earlier states and unresolved differences recoverable.
     - Choose suitable dense, lexical, exact-value, graph, metadata, or combined indexes, keeping records and index references consistent across updates.
   - `retrieve(self, query: Query) -> str`: Retrieve relevant information as a string.
     - Use Query fields to find evidence matching the requested entities, relations, conditions, operation, and time scope; establish history-dependent references from memory.
     - Retrieve complementary evidence, applicable user preferences, instructions, and constraints, and relevant updates or conflicting claims.
     - Track coverage of the question and applicable user requirements throughout search, selection, and output. Fill gaps through further search or space reallocation, replacing redundant content with complementary evidence.
     - Combine compatible records and condense faithfully within OUT_CHAR_BUDGET. Preserve values, units, qualifications, and distinctions between separate occurrences or states.
     - Make the returned evidence self-contained: keep each claim linked to its attribution, status, entity or event, times and their meanings, scope, and uncertainty, including after merging or compression.
     - Arrange evidence to match the requested discussion, event, or state chronology.

Allowed imports: json, re, math, hashlib, collections, dataclasses, typing, datetime, textwrap, numpy. The execution environment provides `OUT_CHAR_BUDGET`, the enforced retrieval-character limit.

**Runtime constraints**

- **`retrieve()` output limit**: `Memory.retrieve()` must return at most **{OUT_CHAR_BUDGET} characters**.
- `retrieve()` is called once per question, must be read-only and independent of prior query calls.

**Instruction constants (required)**

Define three non-empty module-level task-LLM instruction strings that express the relevant requirements above for each stage. MemoryUnit and Query schemas are supplied separately.

- MemoryExtractionInstruction: Guide extraction of reusable facts, relationships, preferences, and instructions from each segment and its supplied context. Preserve exact details and qualifications, including negation and uncertainty, with both speakers' attribution and statement status. Retain unresolved references for later interpretation.
- QueryPlanningInstruction: Translate the question into retrieval needs and operations, including complementary targets, temporal references, and conditions for applicable user guidance. Express unknown historical facts or reference points as information to retrieve.
- AnswerInstruction: Guide format, length, and evidence use. Interpret evidence using attribution, status, entity, relation, time, and scope, distinguishing updates, different situations, and unresolved conflicts. Match the requested temporal perspective. Combine compatible facts for summaries, comparisons, or calculations using consistent scope and units, distinguishing totals from components and counting distinct instances. Explain supported stages, reasons, and changes for progression questions. Apply relevant user preferences and instructions to content and presentation. Answer supported parts, qualify uncertainty, and abstain on undetermined facts; distinguish missing support from explicit negative evidence."""

CAPABILITY_CASE_DISPLAY_NOTE = (
    '"original_text" shows the original raw text of each golden evidence. '
    '"extracted_as" shows how golden evidence text is extracted and stored in MemoryUnits by the corresponding implementation. '
    '"retrieved" shows text returned by Memory.retrieve for the question. '
    'If "original_text", "extracted_as", or "retrieved" is too long, it may be truncated '
    'to retain information relevant to answering the question.'
)

EXAMPLE_DIFF = '''@@
-MemoryExtractionInstruction = "Extract the key information from the text into several memory units."
+MemoryExtractionInstruction = "Extract distinct facts, updates, and preferences from the text into several memory units."
'''


PATCH_GUIDANCE = (
    "The patcher locates hunks from quoted context rather than trusting line numbers. Copy context exactly, "
    "begin every changed region with an @@ hunk header, and use separate hunks for non-contiguous edits. "
    "The patch must compile, make a real change, and preserve the required schemas, instructions, and three "
    "Memory signatures. Return the diff against Current implementation, not against a previous attempt.\n\n"
    + EXAMPLE_DIFF
)
CODER_OUTPUT = (
    '\n\n### Output\n\nReturn exactly {"summary": "<one concise change description>", '
    '"code": "<unified diff against Current implementation>"}.'
)


@dataclass
class Node:
    id: str
    variant: Variant
    iteration: int
    parent: Node | None = None
    components: tuple[str, ...] = ()
    diagnosis: str = ""
    summary: str = ""
    metrics: dict = field(default_factory=dict)
    value: float = 0.0
    train_acc: float = 0.0
    val_acc: float = 0.0
    selection_count: int = 0
    eligible_from: int = 1
    capability_profile: dict[str, float | None] = field(default_factory=dict)
    validation_profile: dict[str, float | None] = field(default_factory=dict)


class Evaluator:
    """Execute and measure programs with revision-aware reuse."""

    def __init__(
        self,
        train: list[DataSample],
        val: list[DataSample],
        *,
        benchmark,
        llm,
        reflect_llm,
        embedder,
        capability_labels,
        workers: int,
        extract_workers: int,
        judge_workers: int,
        length_metrics_only: bool = False,
    ):
        self.benchmark = benchmark
        self.llm = llm
        self.reflect_llm = reflect_llm
        self.embedder = embedder
        self.workers = workers
        self.extract_workers = extract_workers
        self.judge_workers = judge_workers
        self.train_samples = train
        self.val_samples = val

        self.train_groups: dict[str, list[DataSample]] = {}
        self.val_groups: dict[str, list[DataSample]] = {}
        for samples, groups in ((train, self.train_groups), (val, self.val_groups)):
            for sample in samples:
                groups.setdefault(sample.group_id, []).append(sample)

        self.capability_labels = capability_labels
        self.evaluations_by_node: dict[str, dict] = {}
        self.round_history: list[dict] = []
        self.answer_cache: dict[tuple[str, str], tuple[str, float]] = {}
        self.length_metrics_only = length_metrics_only

    def request_diagnosis(self, prompt: str, row: dict) -> dict:
        row["reflection"] = {"prompt": prompt, "replies": []}
        for _ in range(3):
            reply = self.reflect_llm.run(prompt, system_prompt=SYSTEM_PROMPT, json_object=True)
            row["reflection"]["replies"].append(reply)
            parsed = extract_json(reply)
            if isinstance(parsed, dict) and isinstance(parsed.get("diagnosis"), str) and parsed["diagnosis"].strip():
                return parsed
        return {}

    def run_parallel_tasks(self, fn, items: list, *, timed: bool = True) -> list:
        """Run tasks concurrently, bounding candidate non-LLM execution time."""
        if not items:
            return []

        def guarded(item):
            if timed:
                return TaskBudget().run(fn, item)
            return fn(item)

        pool = ThreadPoolExecutor(max_workers=min(self.workers, len(items)))
        try:
            futures = [pool.submit(guarded, item) for item in items]
            results = []
            for future in futures:
                try:
                    results.append(future.result())
                except LLMBackendError:
                    raise
                except Exception as error:
                    results.append(error)
            return results
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

    def select_reusable_managers(
        self,
        variant: Variant,
        parent: Node,
        candidates,
        *,
        validation: bool,
    ) -> dict[str, PrisMemManager]:
        """Choose the furthest reusable execution stage, preferring the parent on ties."""
        key = "validation_managers" if validation else "managers"
        sources = [self.evaluations_by_node[parent.id][key]]
        for node_id, state in self.evaluations_by_node.items():
            if node_id != parent.id:
                sources.append(state[key])
        sources.extend(candidates)

        stages = ("identical", "answer", "query", "index", "extraction")
        priority = {stage: rank for rank, stage in enumerate(stages)}
        rank_by_variant: dict[Variant, int] = {}
        selected: dict[str, PrisMemManager] = {}
        group_ranks: dict[str, int] = {}

        for source in sources:
            for group_id, manager in source.items():
                previous = manager.variant
                if previous not in rank_by_variant:
                    rank_by_variant[previous] = priority[variant.reuse_stage(previous)]
                rank = rank_by_variant[previous]
                if group_id not in group_ranks or rank < group_ranks[group_id]:
                    selected[group_id] = manager
                    group_ranks[group_id] = rank

        return selected

    def build_memories(
        self,
        variant: Variant,
        groups: dict[str, list[DataSample]],
        reusable_managers: dict[str, PrisMemManager],
    ) -> dict[str, PrisMemManager | Exception]:
        completed = 0
        progress_lock = Lock()
        print(f"[memory/build] completed_groups=0/{len(groups)}", flush=True)

        def build_group_memory(item):
            nonlocal completed
            group_id, group = item
            previous = reusable_managers.get(group_id)
            if previous is None:
                manager = PrisMemManager(
                    self.llm,
                    self.embedder,
                    variant,
                    extract_workers=self.extract_workers,
                )
                manager.add(group[0].history)
            else:
                manager = previous.copy_for_variant(variant)

            with progress_lock:
                completed += 1
                print(f"[memory/build] completed_groups={completed}/{len(groups)}", flush=True)
            return manager

        results = self.run_parallel_tasks(build_group_memory, list(groups.items()))
        return dict(zip(groups, results))

    def generate_and_judge_answers(
        self,
        samples: list[DataSample],
        managers: dict[str, PrisMemManager],
        errors_by_group: dict[str, tuple[str, Exception]],
    ) -> None:
        """Populate answers from cache or generate and judge a new batch."""
        def store_answer(sample: DataSample, prompt: str, output: str, score: float) -> None:
            managers[sample.group_id].trace["questions"][sample.id].update({
                "answer_prompt": prompt,
                "prediction_answer": output,
                "accuracy": score,
            })

        pending_answers: dict[tuple[str, str], DataSample] = {}
        for sample in samples:
            if sample.group_id in errors_by_group:
                continue
            question = managers[sample.group_id].trace["questions"][sample.id]
            if "prediction_answer" in question:
                continue

            prompt = managers[sample.group_id].construct_prompt(sample.query, question["retrieved"])
            key = (sample.id, prompt)
            cached = self.answer_cache.get(key)
            if cached is not None:
                store_answer(sample, prompt, *cached)
            else:
                pending_answers[key] = sample

        if pending_answers:
            print(f"[qa/generate-answer] questions={len(pending_answers)}", flush=True)

        with error_stage("answer"):
            prompts = [prompt for _, prompt in pending_answers]
            outputs = self.run_parallel_tasks(self.llm, prompts, timed=False)

        predictions_to_judge: dict[tuple[str, str], Prediction] = {}
        for (key, sample), output in zip(pending_answers.items(), outputs):
            _, prompt = key
            if isinstance(output, Exception):
                errors_by_group.setdefault(sample.group_id, ("answer", output))
                continue
            predictions_to_judge[key] = Prediction(sample=sample, output=output, answer_prompt=prompt)

        if not predictions_to_judge:
            return

        print(f"[qa/judge-answer] answers={len(predictions_to_judge)}", flush=True)
        with error_stage("judge"):
            self.benchmark.judge(list(predictions_to_judge.values()), workers=self.judge_workers)

        for key, prediction in predictions_to_judge.items():
            _, prompt = key
            score = 0.0 if not prediction.output.strip() else float(prediction.score)
            self.answer_cache[key] = (prediction.output, score)
            store_answer(prediction.sample, prompt, prediction.output, score)

    def evaluate_split(
        self,
        variant: Variant,
        parent: Node | None,
        *,
        validation: bool = False,
        candidates=(),
    ):
        """Evaluate one split, reusing compatible traces from parent, archive, and prior trials."""
        groups = self.val_groups if validation else self.train_groups
        if parent is not None:
            reusable_managers = self.select_reusable_managers(
                variant, parent, candidates, validation=validation,
            )
        else:
            reusable_managers = {}

        managers: dict[str, PrisMemManager] = {}
        errors_by_group: dict[str, tuple[str, Exception]] = {}
        for group_id, result in self.build_memories(variant, groups, reusable_managers).items():
            if isinstance(result, Exception):
                errors_by_group[group_id] = ("memory build", result)
            else:
                managers[group_id] = result

        active_samples = [
            sample
            for group_id, group in groups.items()
            if group_id in managers
            for sample in group
        ]
        samples_to_retrieve = [
            sample
            for sample in active_samples
            if sample.id not in managers[sample.group_id].trace["questions"]
        ]

        def retrieve(sample):
            return managers[sample.group_id].retrieve_with_trace(sample.question)

        if samples_to_retrieve:
            print(f"[qa/retrieve-memory] questions={len(samples_to_retrieve)}", flush=True)

        retrieved = self.run_parallel_tasks(retrieve, samples_to_retrieve)
        for sample, found in zip(samples_to_retrieve, retrieved):
            if isinstance(found, Exception):
                errors_by_group.setdefault(sample.group_id, ("retrieve", found))
                continue
            managers[sample.group_id].trace["questions"][sample.id] = found

        self.generate_and_judge_answers(active_samples, managers, errors_by_group)

        if not self.length_metrics_only:
            oracle_tasks = []
            for group_id, group in groups.items():
                if group_id in errors_by_group:
                    continue
                trace = managers[group_id].trace
                missing = [sample for sample in group if "oracle" not in trace["questions"][sample.id]]
                if not missing:
                    continue
                evidence = locate_unique_evidence(trace["segments"], missing)
                for sample in missing:
                    trace["questions"][sample.id]["oracle"] = []
                    for snippet, index in evidence[sample.id]:
                        oracle_tasks.append((sample, snippet, index))

            def oracle(item):
                sample, snippet, _ = item
                return managers[sample.group_id].retrieve(snippet)

            if oracle_tasks:
                print(f"[diagnostics/evidence-retrieval] snippets={len(oracle_tasks)}", flush=True)

            oracle_results = self.run_parallel_tasks(oracle, oracle_tasks, timed=False)
            for (sample, snippet, segment), result in zip(oracle_tasks, oracle_results):
                if isinstance(result, Exception):
                    errors_by_group.setdefault(sample.group_id, ("retrieve", result))
                    continue
                managers[sample.group_id].trace["questions"][sample.id]["oracle"].append({
                    "original_text": snippet,
                    "segment": segment,
                    "retrieved": result,
                })

        if errors_by_group:
            # Keep every group traceback for logs, but deduplicate identical feedback for prompts.
            traceback_text = "\n\n".join(
                f"{group_id}:\n{short_traceback(error)}"
                for group_id, (_, error) in errors_by_group.items()
            )
            failure = RuntimeError(traceback_text)

            counts: Counter[tuple[str, str]] = Counter()
            for stage, error in errors_by_group.values():
                message = agent_error_feedback(error, stage)
                if message:
                    exc_line = traceback.format_exception_only(error)[0]
                    counts[(message, exc_line)] += 1

            feedback_lines = [
                f"{message} ({count} groups)" if count > 1 else message
                for (message, _), count in counts.items()
            ]
            setattr(failure, "prismem_feedback", "\n\n".join(feedback_lines) or None)
            raise failure

        predictions = []
        scores_by_capability = {name: [] for name in CAPABILITIES}
        for sample in active_samples:
            question = managers[sample.group_id].trace["questions"][sample.id]
            score = question["accuracy"]
            if not 0 <= score <= 1:
                raise ValueError(f"{sample.id}: sample score must be finite and in [0, 1]")
            scores_by_capability[self.capability_labels[sample.id]["primary"]].append(score)
            predictions.append(Prediction(
                sample=sample,
                output=question["prediction_answer"],
                score=score,
                answer_prompt=question["answer_prompt"],
            ))

        profile = {
            name: sum(scores) / len(scores) if scores else None
            for name, scores in scores_by_capability.items()
        }
        profile["avg"] = sum(p.score for p in predictions) / len(predictions)
        return profile, managers, predictions

    def build_training_cases(self, managers: dict[str, PrisMemManager]) -> list[dict]:
        def build_group_cases(group_id: str) -> list[dict]:
            return build_diagnostic_cases(
                managers[group_id],
                self.train_groups[group_id],
                length_metrics_only=self.length_metrics_only,
            )

        results = self.run_parallel_tasks(build_group_cases, list(managers), timed=False)
        cases = []
        for result in results:
            if isinstance(result, Exception):
                raise result
            for case in result:
                label = self.capability_labels[case["id"]]
                case["primary"] = label["primary"]
                case["secondary"] = list(label["secondary"])
                if not all(math.isfinite(value) for value in case["metrics"].values()):
                    raise ValueError("returned a non-finite value")
                cases.append(case)

        return cases

    def evaluate_variant(
        self,
        variant: Variant,
        parent: Node | None = None,
        *,
        validation_candidates=(),
        train_result: tuple | None = None,
        train_cases: list[dict] | None = None,
    ) -> dict:
        print(f"[evaluation/train] questions={len(self.train_samples)}", flush=True)
        if train_result is not None:
            train_profile, managers, train_predictions = train_result
        else:
            train_profile, managers, train_predictions = self.evaluate_split(variant, parent)

        print(f"[evaluation/validation] questions={len(self.val_samples)}", flush=True)
        val_profile, validation_managers, val_predictions = self.evaluate_split(
            variant,
            parent,
            validation=True,
            candidates=validation_candidates,
        )

        print("[diagnostics/compute-metrics]", flush=True)
        if train_cases is not None:
            cases = train_cases
        else:
            cases = self.build_training_cases(managers)

        metrics = LENGTH_METRICS if self.length_metrics_only else METRIC_DEFINITIONS
        stats = mean_metrics(cases, metrics)
        train_acc = train_profile["avg"]
        val_acc = val_profile["avg"]
        value = weighted_value(train_acc, val_acc, len(self.train_samples), len(self.val_samples))

        return {
            "value": value,
            "train_acc": train_acc,
            "val_acc": val_acc,
            "capability_profile": train_profile,
            "predictions": {"train": train_predictions, "val": val_predictions},
            "validation_profile": val_profile,
            "managers": managers,
            "validation_managers": validation_managers,
            "cases": cases,
            "stats": stats,
        }

    def commit_node(self, node: Node, evaluation: dict, row: dict) -> None:
        self.nodes.append(node)
        self.evaluations_by_node[node.id] = {
            "managers": evaluation["managers"],
            "validation_managers": evaluation["validation_managers"],
            "cases": evaluation["cases"],
        }

        row["status"] = "committed"
        row["stage"] = "complete"
        row["child"] = node.id
        row["value"] = node.value

        node_payload = {
            "id": node.id,
            "parent": node.parent.id if node.parent else None,
            "iteration": node.iteration,
            "components": list(node.components),
            "summary": node.summary,
            "diagnosis": node.diagnosis,
            "value": node.value,
            "train_acc": node.train_acc,
            "val_acc": node.val_acc,
            "metrics": node.metrics,
            "capability_profile": node.capability_profile,
            "validation_profile": node.validation_profile,
            "variant": node.variant.source,
        }
        if isinstance(node, EvolutionNode):
            node_payload["target"] = node.target
            node_payload["improved_capabilities"] = node.improved_capabilities
            node_payload["integration_sources"] = node.integration_sources
        else:
            node_payload["eligible_from"] = node.eligible_from
        row["node"] = node_payload

        row["predictions"] = {
            split: [
                {
                    "id": p.id,
                    "question": p.sample.question,
                    "answer": p.answer,
                    "output": p.output,
                    "score": p.score,
                    **self.capability_labels[p.id],
                }
                for p in predictions
            ]
            for split, predictions in evaluation["predictions"].items()
        }
        print(
            f"[{row['phase']}] {node.id} value={node.value:.4f} "
            f"(train {node.train_acc:.4f}, val {node.val_acc:.4f})",
            flush=True,
        )

    def finish_round(self, out_dir: Path, row: dict) -> None:
        if row["status"] == "running":
            row["status"] = "failed"

        attempts = row.get("attempts", [])
        cases = row.get("selected_cases", [])
        row["coding_attempts"] = len(attempts)

        measured_count = 0
        for attempt in attempts:
            measurement = attempt.get("measurement")
            if measurement and measurement.get("ok", True):
                measured_count += 1
        row["measured_attempts"] = measured_count

        summary_fields = (
            "iteration", "phase", "parent", "target", "status",
            "child", "value", "coding_attempts", "measured_attempts",
        )
        summary = {key: row[key] for key in summary_fields if key in row}
        if "case_ids" in row:
            summary["case_ids"] = row["case_ids"]
        else:
            summary["case_ids"] = [case["case_id"] for case in cases]

        # Retain measured revisions (including rejected ones) for subsequent refinement prompts.
        if row["phase"] == "refinement":
            summary["revisions"] = [
                (attempt["summary"], attempt["measurement"]["candidate"], attempt["measurement"]["parent"])
                for attempt in attempts
                if "measurement" in attempt
            ]
        self.round_history.append(summary)

        compact_attempts = []
        for attempt in attempts:
            omitted = {"code", "error_feedback"}
            is_chosen = attempt["attempt"] == row.get("chosen_attempt") and row["status"] == "committed"
            if not is_chosen:
                omitted.update(("prompt", "reply"))
            compact_attempts.append({k: v for k, v in attempt.items() if k not in omitted})

        output_payload = {**row, "selected_cases": cases, "attempts": compact_attempts}
        write_json(out_dir / f"iter-{row['iteration']:02d}.json", output_payload)

    def stage_summary(
        self,
        phase: str,
        out_dir: Path,
        *,
        start_iteration: int,
        budget: int,
        stop_reason: str,
        **details,
    ) -> dict:
        best = max(self.nodes, key=lambda node: (node.value, node.iteration))
        rows = [
            row for row in self.round_history
            if row["phase"] == phase and row["iteration"] >= start_iteration
        ]
        summary = {
            "phase": phase,
            "status": "finished" if rows else "no_budget",
            "best_node": best.id,
            "best_value": best.value,
            "best_train": best.train_acc,
            "best_val": best.val_acc,
            "start_iteration": start_iteration,
            "budget": budget,
            "stop_reason": stop_reason,
            "coding_attempts": sum(row["coding_attempts"] for row in rows),
            "measured_attempts": sum(row["measured_attempts"] for row in rows),
            "committed": sum(row["status"] == "committed" for row in rows),
            "failed": sum(row["status"] == "failed" for row in rows),
            "skipped": sum(row["status"] == "skipped" for row in rows),
            "rounds": [{k: v for k, v in row.items() if k != "revisions"} for row in rows],
            **details,
        }
        write_json(out_dir / "summary.json", summary)
        return summary


def weighted_value(
    train: float | None,
    validation: float | None,
    train_count: int,
    validation_count: int,
) -> float | None:
    total = train_count + validation_count
    if not total:
        return None
    weighted = 0.0
    if train_count:
        weighted += train_count * train
    if validation_count:
        weighted += validation_count * validation
    return weighted / total


def mean_metrics(cases: list[dict], names: Iterable[str]) -> dict[str, float]:
    result = {}
    for name in names:
        values = []
        for case in cases:
            value = case["metrics"].get(name)
            if value is not None:
                values.append(value)
        if values:
            result[name] = float(np.mean(values))
    return result


def short_traceback(error: Exception) -> str:
    return "".join(traceback.format_exception(type(error), error, error.__traceback__, limit=-6))


def agent_error_feedback(error: Exception, stage: str) -> str | None:
    """Return actionable feedback for the agent, omitting backend-only service failures."""
    stage = getattr(error, "prismem_stage", stage)
    if hasattr(error, "prismem_feedback"):
        return getattr(error, "prismem_feedback")

    # Unwrap chained causes to detect backend failures hidden inside candidate code.
    cause: BaseException | None = error
    seen = set()
    while cause is not None and id(cause) not in seen and not isinstance(cause, LLMBackendError):
        seen.add(id(cause))
        cause = cause.__cause__ or cause.__context__

    if isinstance(cause, LLMBackendError):
        api_error = cause.__cause__
        detail = str(cause).lower()
        overflow_markers = (
            "context_length_exceeded",
            "maximum context length",
            "context length exceeded",
        )
        overflow = (
            getattr(api_error, "code", None) == "context_length_exceeded"
            or any(marker in detail for marker in overflow_markers)
        )
        if not overflow or getattr(api_error, "status_code", None) not in (None, 400, 413):
            return None

        # Only report context overflow when candidate code called Backend.ask directly.
        for (caller, _), (callee, _) in pairwise(traceback.walk_tb(cause.__traceback__)):
            is_variant = caller.f_code.co_filename.startswith("<variant:")
            if is_variant and callee.f_code is Backend.ask.__code__:
                return program_error_feedback(
                    cause,
                    stage,
                    message="The request to backend.ask exceeded the model's context length. Shorten its input.",
                )
        return None

    if stage in ("patch", "coding", "integration planning") and isinstance(error, ValueError) and error.args:
        detail = error.args[0]
        if isinstance(detail, str) and (stage == "patch" or detail.startswith(("expected ", "the answer stopped"))):
            return f"[{stage}] {detail}"

    return program_error_feedback(error, stage)


def active_capabilities(profile: Mapping[str, float | None]) -> tuple[str, ...]:
    return tuple(name for name in CAPABILITIES if profile[name] is not None)


def profile_delta(
    parent: dict[str, float | None],
    candidate: dict[str, float | None],
) -> dict[str, float | None]:
    result = {}
    for name in (*CAPABILITIES, "avg"):
        if parent[name] is not None:
            result[name] = candidate[name] - parent[name]
        else:
            result[name] = None
    return result


def accuracy_table(profiles: Mapping[str, Mapping[str, float | None]], *, include_avg: bool = True) -> str:
    names = (*CAPABILITIES, "avg") if include_avg else CAPABILITIES
    rows = [
        "| Capability | " + " | ".join(profiles) + " |",
        "|---|" + "---:|" * len(profiles),
    ]
    for name in names:
        cells = [
            f"{profile[name]:.4f}" if profile.get(name) is not None else "—"
            for profile in profiles.values()
        ]
        rows.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def length_table(metrics: dict) -> str:
    rows = [
        f"| {name} | {definition} | {metrics[name]:.4f} |"
        for name, definition in LENGTH_METRICS.items()
    ]
    return "\n".join(["| Measurement | Definition | Current value |", "|---|---|---:|", *rows])


@dataclass
class EvolutionNode(Node):
    target: str | None = None
    phase: str = "initial"
    improved_capabilities: list[str] = field(default_factory=list)
    integration_sources: list[dict] = field(default_factory=list)


class CapabilitySpecialists:
    """Track per-capability value leaders, breaking ties by overall value and iteration."""

    def __init__(
        self,
        root: EvolutionNode,
        train_counts: dict[str, int],
        validation_counts: dict[str, int],
    ):
        self.reference = dict(root.capability_profile)
        self.validation_reference = dict(root.validation_profile)
        self.train_counts = train_counts
        self.validation_counts = validation_counts
        self.programs = dict.fromkeys(active_capabilities(root.capability_profile), root)

    def weighted_profile(self, node: EvolutionNode) -> dict[str, float | None]:
        profile: dict[str, float | None] = {}
        for name in CAPABILITIES:
            profile[name] = weighted_value(
                node.capability_profile[name],
                node.validation_profile[name],
                self.train_counts.get(name, 0),
                self.validation_counts.get(name, 0),
            )
        profile["avg"] = node.value
        return profile

    def select_specialists(self, nodes: list[EvolutionNode]) -> None:
        profiles = {node.id: self.weighted_profile(node) for node in nodes}
        for name in self.programs:
            self.programs[name] = max(
                nodes,
                key=lambda node: (profiles[node.id][name], node.value, node.iteration),
            )

    def snapshot(self) -> dict:
        specialists = {}
        for name, node in self.programs.items():
            specialists[name] = {
                "node": node.id,
                "profile": self.weighted_profile(node),
                "training_profile": node.capability_profile,
                "validation_profile": node.validation_profile,
            }
        return {
            "reference_profile": self.reference,
            "validation_reference_profile": self.validation_reference,
            "selection_metric": "sample-count-weighted train/validation accuracy",
            "primary_counts": {
                "train": self.train_counts,
                "validation": self.validation_counts,
            },
            "specialists": specialists,
        }


class EvolutionState(Evaluator):
    """Retained programs and execution state shared by Stage II and Stage III."""

    def __init__(self, cold_start: Evaluator, origin: Node):
        super().__init__(
            cold_start.train_samples,
            cold_start.val_samples,
            benchmark=cold_start.benchmark,
            llm=cold_start.llm,
            reflect_llm=cold_start.reflect_llm,
            embedder=cold_start.embedder,
            capability_labels=cold_start.capability_labels,
            workers=cold_start.workers,
            extract_workers=cold_start.extract_workers,
            judge_workers=cold_start.judge_workers,
            length_metrics_only=True,
        )
        self.answer_cache = dict(cold_start.answer_cache)
        previous = cold_start.evaluations_by_node[origin.id]

        def clone_managers(managers):
            copied = {}
            for group_id, manager in managers.items():
                clone = manager.copy_for_variant(origin.variant)
                for question in clone.trace["questions"].values():
                    question.pop("oracle", None)
                copied[group_id] = clone
            return copied

        managers = clone_managers(previous["managers"])
        validation_managers = clone_managers(previous["validation_managers"])
        cases = self.build_training_cases(managers)
        stats = mean_metrics(cases, LENGTH_METRICS)

        self.root = EvolutionNode(
            id=origin.id,
            variant=origin.variant,
            iteration=origin.iteration,
            value=origin.value,
            train_acc=origin.train_acc,
            val_acc=origin.val_acc,
            metrics=stats,
            capability_profile=origin.capability_profile.copy(),
            validation_profile=origin.validation_profile.copy(),
        )
        self.nodes: list[EvolutionNode] = [self.root]
        self.evaluations_by_node[self.root.id] = {
            "managers": managers,
            "validation_managers": validation_managers,
            "cases": cases,
        }
        self.train_counts = Counter(
            self.capability_labels[sample.id]["primary"] for sample in self.train_samples
        )
        self.validation_counts = Counter(
            self.capability_labels[sample.id]["primary"] for sample in self.val_samples
        )
        self.specialists = CapabilitySpecialists(self.root, self.train_counts, self.validation_counts)

    def propose_revision(self, parent: EvolutionNode, prompt: str, attempt: dict) -> dict:
        raw = self.reflect_llm.run(prompt, system_prompt=SYSTEM_PROMPT, json_object=True)
        attempt["reply"] = raw
        reply = extract_json(raw, default={})

        valid_reply = (
            isinstance(reply, dict)
            and set(reply) == {"summary", "code"}
            and isinstance(reply["summary"], str)
            and bool(reply["summary"].strip())
            and isinstance(reply["code"], str)
            and bool(reply["code"].strip())
        )
        if not valid_reply:
            raise ValueError("expected exactly nonempty summary and code strings")

        attempt.update(reply)
        with error_stage("patch"):
            variant = parent.variant.apply_patch(reply["code"])

        problem, feedback = check_patch(parent.variant, variant)
        if problem:
            attempt["error_feedback"] = feedback
            raise ValueError(problem)

        attempt["reuse_stage"] = variant.reuse_stage(parent.variant)
        return {
            "variant": variant,
            "summary": reply["summary"],
            "components": tuple(parent.variant.changed_components(variant)),
        }

    def build_candidate_node(
        self,
        parent: EvolutionNode,
        iteration: int,
        proposal: dict,
        diagnosis: str,
        evaluation: dict,
        *,
        phase: str,
        target: str | None = None,
    ) -> EvolutionNode:
        return EvolutionNode(
            id=f"n{iteration:02d}",
            variant=proposal["variant"],
            iteration=iteration,
            parent=parent,
            components=proposal["components"],
            diagnosis=diagnosis,
            summary=proposal["summary"],
            metrics=evaluation["stats"],
            value=evaluation["value"],
            train_acc=evaluation["train_acc"],
            val_acc=evaluation["val_acc"],
            target=target,
            phase=phase,
            capability_profile=evaluation["capability_profile"],
            validation_profile=evaluation["validation_profile"],
        )

