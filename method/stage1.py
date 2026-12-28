"""Stage I: attribution-guided cold start."""
from __future__ import annotations

import json
import math
import random
from collections import Counter
from itertools import combinations
from pathlib import Path
import numpy as np

from benchmark.schema import DataSample
from common import extract_json
from model import LLMBackendError

from .diagnostics import METRIC_DEFINITIONS, render_case
from .program import OUT_CHAR_BUDGET, SEED_SOURCE, Variant, check_patch, revision_description
from .evolution import (
    ATTEMPTS,
    CAPABILITIES,
    CODING_TASK,
    EXAMPLE_DIFF,
    Evaluator,
    MEMORY_INTERFACE,
    Node,
    SYSTEM_PROMPT,
    accuracy_table,
    active_capabilities,
    agent_error_feedback,
    capability_overview,
    length_table,
    mean_metrics,
    short_traceback,
)


CASE_DISPLAY_NOTE = (
    '"primary" is the primary capability; "secondary" lists the secondary capabilities. '
    '"original_text" shows the original raw text of each golden evidence. '
    '"extracted_as" shows how golden evidence text is extracted and stored in MemoryUnits by the current implementation. '
    '"retrieved" shows text returned by Memory.retrieve for the question.\n\n'
    'If "original_text", "extracted_as", or "retrieved" is too long, it may be truncated '
    'to retain information relevant to answering the question.'
)


REFLECTION_TASK = f"""You are diagnosing a memory system serving many long dialogues between a user and an assistant. The system uses an external LLM to generate multiple MemoryUnits from each dialogue segment. It passes all units from each source session and the raw session text with timestamp to Memory.index in chronological order, building memory incrementally across sessions. For each question, the external LLM generates a typed Query, which is passed to Memory.retrieve once. The retrieved text and AnswerInstruction are then provided to the answer LLM. The goal is to maximize answer accuracy within a {OUT_CHAR_BUDGET}-character retrieval budget. Consider the recall-precision trade-off throughout the entire memory pipeline: each memory unit should retain sufficient factual information while avoiding unnecessary noise. Too little retrieval may miss key evidence, while too much may interfere with answering.

{{capability_overview}}

Different capabilities may require different memory designs. You can use the Query Planning stage to identify the relevant capability and, when appropriate, adapt the query and retrieval strategy accordingly to preserve accuracy across all capabilities.

Analyze the provided measurements and cases carefully. Identify the capability with the largest accuracy gap, diagnose its most important cause in the current implementation, and propose exactly one diagnosis and implementation change to improve the overall accuracy.

Consider both dimensions before choosing that single change:
(A) **Prompt Optimization**: How should MemoryExtractionInstruction, QueryPlanningInstruction, or AnswerInstruction change to guide the task LLM better?
(B) **Memory Design**: How should the MemoryUnit/Query schemas or Memory.index/retrieve logic change to store and retrieve more useful information?"""


class ColdStartEvolver(Evaluator):
    """Grow, diagnose, rewrite, and evaluate a tree of whole-module variants."""

    def __init__(
        self, train: list[DataSample], val: list[DataSample], *, benchmark, llm, reflect_llm,
        embedder, capability_labels, out_dir, workers: int, extract_workers: int, judge_workers: int, seed: int = 42,
    ):
        super().__init__(
            train, val, benchmark=benchmark, llm=llm, reflect_llm=reflect_llm,
            embedder=embedder, capability_labels=capability_labels,
            workers=workers, extract_workers=extract_workers, judge_workers=judge_workers,
        )
        self.out_dir = Path(out_dir)
        self.rng = random.Random(seed)
        self.nodes: list[Node] = []
        self.measured_revisions_by_parent: dict[str, list[dict]] = {}
        self.representative_counts: Counter[str] = Counter()

    def select_parent(self, generation: int) -> tuple[Node, dict[str, dict]]:
        selection_by_id = {}
        for node in self.nodes:
            ucb = node.value + 0.03 * math.sqrt(math.log(generation + 1) / (1 + node.selection_count))
            selection_by_id[node.id] = {
                "id": node.id,
                "q": node.value,
                "ucb": ucb,
                "selection_count": node.selection_count,
                "eligible": node.eligible_from <= generation,
            }
        selected = min(
            (node for node in self.nodes if selection_by_id[node.id]["eligible"]),
            key=lambda node: (
                -selection_by_id[node.id]["ucb"],
                -node.value,
                node.selection_count,
                node.iteration,
                node.id,
            ),
        )
        return selected, selection_by_id

    def choose_representatives(self, parent: Node, parent_records: list[dict]) -> list[dict]:
        # Gather historical accuracy on nodes within 2 tree hops of parent.
        neighbours = {node.id: set() for node in self.nodes}
        for node in self.nodes:
            if node.parent:
                neighbours[node.id].add(node.parent.id)
                neighbours[node.parent.id].add(node.id)

        nearby = {parent.id}
        frontier = {parent.id}
        for _ in range(2):
            next_frontier = set()
            for node_id in frontier:
                next_frontier.update(neighbours[node_id])
            frontier = next_frontier - nearby
            nearby = nearby | frontier

        history_lists: dict[str, list[float]] = {}
        for node_id in sorted(nearby - {parent.id}):
            for record in self.evaluations_by_node[node_id]["cases"]:
                history_lists.setdefault(record["id"], []).append(record["accuracy"])
        history = {
            sample_id: sum(values) / len(values)
            for sample_id, values in history_lists.items()
        }

        combination_counts: Counter[tuple[str, tuple[str, ...]]] = Counter()
        for sample_id, count in self.representative_counts.items():
            labels = self.capability_labels[sample_id]
            combination_counts[(labels["primary"], tuple(sorted(labels["secondary"])))] += count

        representatives = []
        for capability in active_capabilities(parent.capability_profile):
            records = [record for record in parent_records if record["primary"] == capability]
            candidates = records
            for threshold in (0.8, 1.0):
                failed = [record for record in records if record["accuracy"] < threshold]
                if failed:
                    candidates = failed
                    break

            weights = []
            for record in candidates:
                combo = (capability, tuple(sorted(record["secondary"])))
                denominator = (1 + self.representative_counts[record["id"]]) * (1 + combination_counts[combo])
                weights.append((1 + history.get(record["id"], 0.0)) / denominator)

            chosen = self.rng.choices(candidates, weights=weights, k=1)[0]
            representatives.append(chosen)

        return representatives

    def find_repeated_failed_revisions(self, parent: Node) -> tuple[list[dict], list[dict]]:
        outgoing = self.measured_revisions_by_parent.get(parent.id, [])
        nearby = [rev for rev in outgoing if rev["candidate_accuracy"] <= rev["base_accuracy"]]

        if parent.parent is not None and parent.value <= parent.parent.value:
            incoming = next(
                revision for revision in self.measured_revisions_by_parent[parent.parent.id]
                if revision["node_id"] == parent.id
            )
            nearby.append(incoming)

        non_improving_ids = {node.id for node in self.nodes if node.value <= parent.value}
        for rev in outgoing:
            if rev["node_id"] in non_improving_ids:
                nearby.append(rev)

        failed_by_id = {}
        for revision in nearby:
            improved_but_guarded = (
                revision["candidate_accuracy"] > revision["base_accuracy"]
                and not revision["capability_guard_passed"]
            )
            if improved_but_guarded:
                continue
            failed_by_id.setdefault(revision["id"], revision)

        involved = set()
        pairs = []
        for left, right in combinations(failed_by_id.values(), 2):
            similarity = float(left["vector"] @ right["vector"])
            if similarity >= 0.88:
                involved.update((left["id"], right["id"]))
                pairs.append({"revisions": [left["id"], right["id"]], "similarity": similarity})

        repeated = [rev for key, rev in failed_by_id.items() if key in involved]
        return repeated, pairs

    def expand_node(self, parent: Node, row: dict) -> tuple[dict | None, str]:
        train_records = self.evaluations_by_node[parent.id]["cases"]
        representatives = self.choose_representatives(parent, train_records)
        row["case_ids"] = [sample["id"] for sample in representatives]

        repeated_revisions, row["failed_direction_pairs"] = self.find_repeated_failed_revisions(parent)
        repeated_text = "\n".join(
            f"- {revision['summary']} (modified components: {', '.join(revision['components']) or 'none'})"
            for revision in repeated_revisions
        )

        diagnosis = self.diagnose_parent(parent, train_records, representatives, repeated_text, row)
        self.representative_counts.update(row["case_ids"])
        if not diagnosis:
            return None, "reflection produced no diagnosis"

        print(f"[reflect] {diagnosis['diagnosis'][:200]}", flush=True)
        coding_cases = [
            {key: value for key, value in case.items() if key not in ("case_id", "diagnostics")}
            for case in row["selected_cases"]
        ]
        measured_attempts = self.generate_revisions(
            parent, diagnosis, train_records, coding_cases, row, repeated_text,
        )
        if not measured_attempts:
            return None, "no attempt reached measurement"

        self.measured_revisions_by_parent.setdefault(parent.id, []).extend(
            item["revision"] for item in measured_attempts
        )

        selected = measured_attempts[-1]
        if not selected["accepted"]:
            selected = max(
                measured_attempts,
                key=lambda item: (item["revision"]["candidate_accuracy"], item["attempt"]),
            )
        row["chosen_attempt"] = selected["attempt"]
        row["choice_reason"] = "accepted" if selected["accepted"] else "fallback: highest measured average"
        selected["diagnosis"] = diagnosis["diagnosis"]
        return selected, ""

    def diagnose_parent(
        self, node: Node, train_records: list[dict], representatives: list[dict],
        repeated_revision_text: str, row: dict,
    ) -> dict:
        accuracy = node.capability_profile
        evidence_names = ("evidence_extracted", "evidence_oracle_retrieved", "evidence_retrieved")
        evidence = {
            capability: mean_metrics(
                [record for record in train_records if record["primary"] == capability], evidence_names,
            )
            for capability in CAPABILITIES
        }
        profiles = {"Acc": accuracy, **{
            name: {capability: evidence[capability].get(name) for capability in CAPABILITIES}
            for name in evidence_names
        }}
        evidence_definitions = "\n".join(
            f"- {name}: {METRIC_DEFINITIONS[name]}" for name in evidence_names
        )

        revision_parts = []
        children = [candidate for candidate in self.nodes if candidate.parent is node]
        if children:
            revision_profiles = {"Base": accuracy}
            for child in children:
                child_accuracy = child.capability_profile
                summary = (child.summary or "No summary").replace("|", "\\|").replace("\n", " ")
                components = ", ".join(child.components) or "none"
                revision_profiles[f"{child.id}: {summary} (modified components: {components})"] = child_accuracy
            revision_parts.append(
                "Here are previously explored revisions from the same current implementation. You can refer to "
                "them and avoid repeating unhelpful revision directions.\n\n" + accuracy_table(revision_profiles)
            )

        if repeated_revision_text:
            revision_parts.append(
                "The following are recent, similar revision directions that did not improve accuracy. Do not "
                "repeat these directions. Diagnose a different direction, such as changing another component or "
                "another part of the memory pipeline.\n\n" + repeated_revision_text
            )
        revision_section = (
            "### Previously explored revisions\n\n" + "\n\n".join(revision_parts)
            if revision_parts else ""
        )

        rendered = [render_case(record, self.embedder) for record in representatives]
        row["selected_cases"] = [{"case_id": key, **case} for key, case in zip(row["case_ids"], rendered)]
        prompt = "\n\n".join(part for part in [
            f"### Task\n\n{REFLECTION_TASK.format(capability_overview=capability_overview())}",
            f"### Memory abstractions\n\n{MEMORY_INTERFACE}",
            f"### Current implementation\n\n{node.variant.source}",
            "### Current Measurement\n\n"
            + "Below are diagnostic metrics computed using semantic similarity at different memory stages. The table below reports the average answer accuracy (Acc) and evidence-similarity diagnostics for each capability. Use these metrics to help locate problems of current implementation. Semantic similarity is robust to paraphrasing, but may remain high even when exact details are missing or changed. These metrics are imperfect intermediate indicators, so analyze them together with representative cases rather than optimizing them directly."
            + "\n\n" + evidence_definitions
            + "\n\n" + accuracy_table(profiles, include_avg=False)
            + "\n\nBelow are the metric measurements across all questions.\n\n" + length_table(node.metrics),
            "### Representative cases\n\nBelow are some representative cases, one per capability. \"diagnostics\" contains the measurements results for each case.\n\n"
            + CASE_DISPLAY_NOTE + "\n\n"
            + json.dumps(rendered, ensure_ascii=False, indent=2),
            revision_section,
            "### Output\n\nAnalyze the provided measurements and cases to identify the main reasons why the current implementation fails to produce correct results. Ground the diagnosis in the implementation, measurements, previously explored revisions, "
            "repeated nearby unsuccessful directions when shown, and representative cases. Return one diagnosis with "
            "one concrete implementation change.\n\nAnswer with exactly one JSON object:\n\n{\n  \"diagnosis\": "
            "\"<a short, concise, and actionable statement of one problem and one concrete implementation change>\"\n}",
        ] if part)
        return self.request_diagnosis(prompt, row)

    def build_revision_prompt(
        self, node: Node, diagnosis: dict, representative_cases: list[dict],
        repeated_revision_text: str,
    ) -> str:
        repeated = ""
        if repeated_revision_text:
            repeated = (
                "The following are recent, similar revision directions that did not improve accuracy. Do not "
                "repeat these directions. Use the diagnosis to make a change in a different component or another "
                "part of the memory pipeline.\n\n" + repeated_revision_text
            )
        diagnosis_text = "\n\n".join(part for part in [diagnosis["diagnosis"], repeated] if part)
        return "\n\n".join(part for part in [
            f"### Task\n\n{CODING_TASK}",
            f"### Memory abstractions\n\n{MEMORY_INTERFACE}",
            f"### Current implementation\n\n{node.variant.source}",
            f"### Diagnosis\n\n{diagnosis_text}",
            "### Representative cases\n\nBelow are some representative cases, one per capability. Use them to understand the diagnosis and "
            "implement the requested change.\n\n"
            + CASE_DISPLAY_NOTE + "\n\n"
            + json.dumps(representative_cases, ensure_ascii=False, indent=2),
            "### How to write the patch\n\nThe patcher locates hunks from quoted context rather than trusting line "
            "numbers. Copy context exactly, begin every changed region with an @@ hunk header, and use separate "
            "hunks for non-contiguous edits. The patch must compile, make a real change, and preserve the required "
            "schemas, instructions, and three Memory signatures.\n\nExample:\n\n" + EXAMPLE_DIFF,
        ] if part)

    def generate_revisions(
        self, node: Node, diagnosis: dict, train_records: list[dict],
        representative_cases: list[dict], row: dict,
        repeated_revision_text: str,
    ) -> list[dict]:
        base_scores = node.capability_profile
        allowed_drop = {
            name: max(0.10, 1 / count)
            for name, count in Counter(record["primary"] for record in train_records).items()
        }
        attempts = row["attempts"]
        measured_attempts = []
        retry_feedback = ""
        prompt = self.build_revision_prompt(node, diagnosis, representative_cases, repeated_revision_text)
        output = (
            "\n\n### Output\n\nAnswer with exactly one JSON object:\n\n{\n"
            "  \"summary\": \"<one short sentence describing the single implementation change>\",\n"
            "  \"code\": \"<the unified diff against Current implementation as one string>\"\n}"
        )

        measurement_failure = (
            "\n\n### Your previous failed attempt\n\n{summary}\n\n{code}\n\n"
            "It crashed before it could be measured:\n\n{problem}\n\n"
            "Answer again with the required JSON schema."
        )

        for number in range(1, ATTEMPTS + 1):
            full_prompt = prompt + retry_feedback + output
            try:
                raw = self.reflect_llm.run(full_prompt, system_prompt=SYSTEM_PROMPT, json_object=True)
            except LLMBackendError as error:
                attempts.append({"attempt": number, "accepted": False, "error": short_traceback(error)})
                print(f"[inner] coding attempt {number} failed: {error}", flush=True)
                continue

            reply = extract_json(raw, default={})
            if not isinstance(reply, dict):
                reply = {}
            summary = str(reply.get("summary", ""))
            code = str(reply.get("code", ""))
            attempt = {
                "attempt": number,
                "prompt": full_prompt,
                "reply": raw,
                "summary": summary,
                "code": code,
                "accepted": False,
            }
            attempts.append(attempt)

            try:
                if not reply:
                    raise ValueError("the answer stopped before a JSON object was completed")
                variant = node.variant.apply_patch(code)
            except Exception as error:
                attempt["patch"] = {"ok": False, "reason": str(error)}
                feedback = agent_error_feedback(error, "patch" if reply else "coding")
                if feedback:
                    retry_feedback = (
                        f"\n\n### Your previous failed attempt\n\n{summary}\n\n{code}\n\n"
                        f"The diff could not be applied:\n\n{feedback}\n\n"
                        "Answer again with the required JSON schema."
                    )
                print(f"[inner] diff rejected: {str(error).splitlines()[0][:180]}", flush=True)
                continue

            attempt["patch"] = {"ok": True}
            problem, feedback = check_patch(node.variant, variant)
            if problem:
                attempt["error_feedback"] = feedback
                attempt["gate"] = {"ok": False, "reason": problem}
                retry_feedback = measurement_failure.format(summary=summary, code=code, problem=feedback)
                print(f"[inner] rejected: {problem.splitlines()[0][:180]}", flush=True)
                continue

            components = tuple(node.variant.changed_components(variant))
            attempt["gate"] = {
                "ok": True,
                "changed": list(components),
                "reuse_stage": variant.reuse_stage(node.variant),
            }
            description = revision_description(summary, components, node.variant, variant)
            revision_id = f"iter-{row['iteration']:02d}/attempt-{number}"

            try:
                revision_embedding = np.asarray(self.embedder.encode([description])[0], dtype=np.float32)
                revision_embedding /= float(np.linalg.norm(revision_embedding)) or 1.0
                train_result = self.evaluate_split(
                    variant,
                    node,
                    candidates=(item["managers"] for item in measured_attempts),
                )
                candidate_scores, managers, predictions = train_result
                candidate_cases = self.build_training_cases(managers)
            except Exception as error:
                problem = short_traceback(error)
                if isinstance(error, LLMBackendError):
                    attempt["error"] = problem
                    print(f"[inner] evaluation attempt {number} failed: {error}", flush=True)
                else:
                    attempt["measurement"] = {"ok": False, "reason": problem}
                    print(f"[inner] crashed: {problem.strip().splitlines()[-1][:180]}", flush=True)

                feedback = agent_error_feedback(error, "evaluation")
                if feedback:
                    retry_feedback = measurement_failure.format(summary=summary, code=code, problem=feedback)
                continue

            score_changes = {
                name: (base_scores[name], candidate_scores[name])
                for name in (*active_capabilities(base_scores), "avg")
            }
            capability_guard_passed = all(
                candidate_scores[name] + allowed_drop[name] >= base_scores[name] - 1e-12
                for name in allowed_drop
            )
            accepted = candidate_scores["avg"] > base_scores["avg"] and capability_guard_passed

            attempt["measurement"] = {"ok": True, "table": score_changes}
            attempt["accepted"] = accepted
            attempt["capability_guard_passed"] = capability_guard_passed
            attempt["case_results"] = [
                {"id": p.id, "output": p.output, "score": p.score}
                for p in predictions
                if p.id in row["case_ids"]
            ]
            revision = {
                "id": revision_id,
                "summary": summary,
                "components": components,
                "vector": revision_embedding,
                "base_accuracy": base_scores["avg"],
                "candidate_accuracy": candidate_scores["avg"],
                "capability_guard_passed": capability_guard_passed,
                "node_id": None,
            }
            measured_attempts.append({
                "variant": variant,
                "managers": managers,
                "cases": candidate_cases,
                "train_result": train_result,
                "attempt": number,
                "accepted": accepted,
                "revision": revision,
            })

            summary_line = " | ".join(
                f"{name} {before:.4f}->{after:.4f}"
                for name, (before, after) in score_changes.items()
            )
            print(f"[inner] {summary_line}", flush=True)
            if accepted:
                break

            accuracy_comparison = accuracy_table({
                "Base": base_scores,
                "Attempt": candidate_scores,
                "Allowed Max drop": allowed_drop,
            })
            retry_feedback = (
                f"\n\n### Previous attempt\n\nSummary:\n{summary}\n\nCode:\n{code}\n\n"
                "The accuracy changes for this attempt were:\n\n"
                f"{accuracy_comparison}\n\nAcceptance requires average accuracy to improve, with no capability's "
                "accuracy dropping by more than its allowed max drop.\n\n"
                "Analyze the problems revealed by the previous attempt and follow the diagnosis to modify the code, "
                "so that the overall result improves without significantly degrading accuracy for any capability. Then return the "
                "complete JSON object."
            )

        return measured_attempts

    def run_cold_start(self, generations: int) -> dict:
        seed_variant = Variant(SEED_SOURCE)
        seed_evaluation = self.evaluate_variant(seed_variant)
        seed = Node(
            "n00",
            seed_variant,
            0,
            metrics=seed_evaluation["stats"],
            value=seed_evaluation["value"],
            train_acc=seed_evaluation["train_acc"],
            val_acc=seed_evaluation["val_acc"],
            capability_profile=seed_evaluation["capability_profile"],
            validation_profile=seed_evaluation["validation_profile"],
        )
        row = {"iteration": 0, "phase": "cold_start", "parent": None}
        self.commit_node(seed, seed_evaluation, row)
        self.finish_round(self.out_dir, row)

        for iteration in range(1, generations + 1):
            parent, selection_by_id = self.select_parent(iteration)
            selected = selection_by_id[parent.id]
            parent.selection_count += 1
            row = {
                "iteration": iteration, "phase": "cold_start", "parent": parent.id,
                "status": "running", "selection": list(selection_by_id.values()), "attempts": [],
            }
            print(
                f"[tree] growing from {parent.id} (value {parent.value:.4f}, Q {selected['q']:.4f}, "
                f"selections {parent.selection_count}, UCB {selected['ucb']:.4f})",
                flush=True,
            )
            try:
                selected_attempt, reason = self.expand_node(parent, row)
                if selected_attempt is None:
                    row["reason"] = reason
                    continue
                evaluation = self.evaluate_variant(
                    selected_attempt["variant"], parent,
                    train_result=selected_attempt["train_result"], train_cases=selected_attempt["cases"],
                )
                revision = selected_attempt["revision"]
                candidate = Node(
                    id=f"n{iteration:02d}", variant=selected_attempt["variant"], iteration=iteration, parent=parent,
                    components=revision["components"], diagnosis=selected_attempt["diagnosis"], summary=revision["summary"],
                    metrics=evaluation["stats"], value=evaluation["value"],
                    train_acc=evaluation["train_acc"], val_acc=evaluation["val_acc"],
                    capability_profile=evaluation["capability_profile"],
                    validation_profile=evaluation["validation_profile"],
                    eligible_from=iteration + (1 if evaluation["value"] > parent.value else 2),
                )
                self.commit_node(candidate, evaluation, row)
                revision["node_id"] = candidate.id
            except Exception as error:
                row["reason"] = short_traceback(error)
                print(f"[tree] generation {iteration} failed: {str(error).splitlines()[-1][:240]}", flush=True)
            finally:
                self.finish_round(self.out_dir, row)

        return self.stage_summary(
            "cold_start", self.out_dir, start_iteration=1, budget=generations, stop_reason="budget processed",
            seed_train=seed.train_acc, seed_val=seed.val_acc, seed_value=seed.value,
            selection_counts={node.id: node.selection_count for node in self.nodes},
        )
