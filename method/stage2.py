"""Stage II: dependency-guided capability refinement."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from model import LLMBackendError

from .diagnostics import render_case
from .program import OUT_CHAR_BUDGET
from .evolution import (
    ATTEMPTS,
    CAPABILITIES,
    CAPABILITY_CASE_DISPLAY_NOTE,
    COLD_START_ROUNDS,
    CODER_OUTPUT,
    CODING_TASK,
    MEMORY_INTERFACE,
    PATCH_GUIDANCE,
    EvolutionNode,
    EvolutionState,
    accuracy_table,
    agent_error_feedback,
    capability_overview,
    length_table,
    profile_delta,
    short_traceback,
)


REFLECTION_TASK = f"""You are diagnosing a memory system serving many long dialogues between a user and an assistant. The system uses an external LLM to generate multiple MemoryUnits from each dialogue segment. It passes all units from each source session and the raw session text with timestamp to Memory.index in chronological order, building memory incrementally across sessions. For each question, the external LLM generates a typed Query, which is passed to Memory.retrieve once. The retrieved text and AnswerInstruction are then provided to the answer LLM. The goal is to maximize answer accuracy within a {OUT_CHAR_BUDGET}-character retrieval budget. Consider the recall-precision trade-off throughout the entire memory pipeline: each memory unit should retain sufficient factual information while avoiding unnecessary noise. Too little retrieval may miss key evidence, while too much may interfere with answering.

Diagnose the most important failure in the given cases and propose exactly one coherent implementation change to improve accuracy. Trace the failure through extraction, query planning, indexing/retrieval, and answer interpretation; if the required evidence is already retrieved, inspect how it is used before expanding retrieval. Include the dependent module edits needed for that change and preserve compatible behavior on other capabilities.

Consider both dimensions before choosing that single change:
(A) **Prompt Optimization**: How should MemoryExtractionInstruction, QueryPlanningInstruction, or AnswerInstruction change to guide the task LLM better?
(B) **Memory Design**: How should the MemoryUnit/Query schemas or Memory.index/retrieve logic change to store and retrieve more useful information?"""

CAPABILITY_FOCUS = (
    'Now focus on improving the accuracy of capability "{target}" while maintaining the accuracy '
    "of other capabilities as much as possible."
)


class TrainingDependencyStats:
    """Fixed label co-occurrence rates D and per-program error shares F."""

    def __init__(self, records: list[dict]):
        self.labels = {
            record["id"]: (record["primary"], tuple(sorted(record["secondary"])))
            for record in records
        }
        counts = Counter(primary for primary, _ in self.labels.values())
        self.primary_counts = {name: counts[name] for name in CAPABILITIES if counts[name]}

        self.pair_counts: dict[str, dict[str, int]] = {}
        self.dependency_rates: dict[str, dict[str, float]] = {}
        for primary, total in self.primary_counts.items():
            pairs = {}
            rates = {}
            for secondary in CAPABILITIES:
                if secondary == primary:
                    continue
                pair_count = sum(
                    label == primary and secondary in dependencies
                    for label, dependencies in self.labels.values()
                )
                pairs[secondary] = pair_count
                rates[secondary] = pair_count / total
            self.pair_counts[primary] = pairs
            self.dependency_rates[primary] = rates

    def measure_errors(self, records: list[dict]) -> dict:
        errors = dict.fromkeys(self.primary_counts, 0.0)
        pair_errors = {
            primary: dict.fromkeys(counts, 0.0)
            for primary, counts in self.pair_counts.items()
        }

        for record in records:
            primary, secondary = self.labels[record["id"]]
            error = 1 - record["accuracy"]
            errors[primary] += error
            for dependency in secondary:
                pair_errors[primary][dependency] += error

        mean_error = {
            name: errors[name] / self.primary_counts[name]
            for name in self.primary_counts
        }
        error_shares = {}
        for primary, values in pair_errors.items():
            error_shares[primary] = {
                secondary: (error / errors[primary] if errors[primary] else None)
                for secondary, error in values.items()
            }
        return {"mean_error": mean_error, "F": error_shares}


class CasePool:
    """Rank representative cases by severity, historical scores, and prior exposure."""

    def __init__(self, labels: dict[str, tuple[str, tuple[str, ...]]]):
        self.labels = labels
        self.case_selection_counts: Counter[str] = Counter()

    def select_cases(self, target: str, records: list[dict], history: dict[str, list[dict]]) -> list[str]:
        primary_candidates = {
            sample_id for sample_id, (primary, _) in self.labels.items() if primary == target
        }
        cross_candidates = {
            sample_id
            for sample_id, (primary, secondary) in self.labels.items()
            if primary != target and target in secondary
        }
        if not cross_candidates:
            cross_candidates = self.labels.keys() - primary_candidates

        parent_scores = {record["id"]: record["accuracy"] for record in records}
        historical_scores = [
            {record["id"]: record["accuracy"] for record in history[node_id]}
            for node_id in sorted(history)
        ]

        combination_counts: Counter[tuple[str, tuple[str, ...]]] = Counter()
        for sample_id, count in self.case_selection_counts.items():
            combination_counts[self.labels[sample_id]] += count

        def priority(sample_id: str) -> tuple[int, float, str]:
            if historical_scores:
                history_score = sum(scores[sample_id] for scores in historical_scores) / len(historical_scores)
            else:
                history_score = 0.0

            combination_count = combination_counts[self.labels[sample_id]]
            score = parent_scores[sample_id]
            denominator = (1 + self.case_selection_counts[sample_id]) * (1 + combination_count)
            weight = (1 + history_score) / denominator

            if score < 0.8:
                severity_tier = 0
            elif score < 1.0:
                severity_tier = 1
            else:
                severity_tier = 2
            return severity_tier, -weight, sample_id

        ranked = sorted(primary_candidates | cross_candidates, key=priority)
        selected_cross_ids = [sample_id for sample_id in ranked if sample_id in cross_candidates][:2]
        selected_primary_ids = [sample_id for sample_id in ranked if sample_id in primary_candidates]
        chosen = selected_primary_ids[:5 - len(selected_cross_ids)] + selected_cross_ids
        self.case_selection_counts.update(chosen)
        return chosen


def admission_reasons(
    target: str,
    parent: dict[str, float | None],
    candidate: dict[str, float | None],
    specialists: dict[str, float | None],
) -> list[str]:
    if candidate["avg"] > parent["avg"] or candidate[target] > parent[target]:
        return []
    improved = sum(candidate[name] > score for name, score in specialists.items() if name != target)
    if improved >= 2:
        return []
    return [
        "Compared with Current implementation, this attempt improved neither the average accuracy "
        f'nor the accuracy of target capability "{target}". It also did not outperform '
        "Current Specialists in at least two other capabilities."
    ]


class RefinementEvolver:
    def __init__(self, state: EvolutionState, out_dir: Path):
        self.state = state
        self.out_dir = out_dir
        records = state.evaluations_by_node[state.root.id]["cases"]
        self.training_dependencies = TrainingDependencyStats(records)
        self.case_pool = CasePool(self.training_dependencies.labels)
        self.parent_by_capability = dict.fromkeys(self.training_dependencies.primary_counts, state.root)

    def select_target(self) -> dict:
        dependencies = self.training_dependencies
        parents = {name: node.id for name, node in self.parent_by_capability.items()}
        error_profiles_by_node = {
            node_id: dependencies.measure_errors(self.state.evaluations_by_node[node_id]["cases"])
            for node_id in dict.fromkeys(parents.values())
        }

        scores = {}
        for target, parent_id in parents.items():
            profile = error_profiles_by_node[parent_id]
            incoming_pressure = {}
            for primary in dependencies.primary_counts:
                if primary == target:
                    continue
                error_share = profile["F"][primary][target]
                dependency_rate = dependencies.dependency_rates[primary][target]
                if error_share is not None:
                    incoming_pressure[primary] = (
                        profile["mean_error"][primary] * max(0.0, error_share - dependency_rate)
                    )
                else:
                    incoming_pressure[primary] = 0.0

            mean_error = profile["mean_error"][target]
            scores[target] = {
                "mean_error": mean_error,
                "incoming_pressure": incoming_pressure,
                "score": mean_error + max(incoming_pressure.values(), default=0.0),
            }

        counts = dict.fromkeys(parents, 0)
        for row in self.state.round_history:
            if row["case_ids"]:
                counts[row["target"]] += 1

        priorities = {name: scores[name]["score"] / (1 + counts[name]) for name in parents}
        capability_order = tuple(CAPABILITIES)
        ranked = sorted(
            parents,
            key=lambda name: (
                -priorities[name],
                -scores[name]["score"],
                counts[name],
                capability_order.index(name),
            ),
        )
        target = ranked[0]
        reason = (
            f"Selected {target} with priority {priorities[target]:.6f} = score {scores[target]['score']:.6f} "
            f"/ (1 + {counts[target]} executed refinements); ranked by priority, raw score, "
            "fewer executed refinements, then capability order."
        )
        return {
            "target": target,
            "reason": reason,
            "parents": parents,
            "scores": scores,
            "ranking": ranked,
            "selection_counts": counts,
            "priorities": priorities,
        }

    def history_prompt(self, parent: EvolutionNode, target: str) -> str:
        state = self.state
        revisions = []
        for node in state.nodes:
            if node is not parent and (node is state.root or target in node.improved_capabilities):
                parent_profile = node.parent.capability_profile if node.parent else None
                revisions.append((node.iteration, node.summary, node.capability_profile, parent_profile))

        for row in state.round_history:
            if row.get("parent") == parent.id and row.get("target") == target:
                for revision in row["revisions"]:
                    revisions.append((row["iteration"], *revision))

        best = {}
        for revision in sorted(revisions, key=lambda item: item[0]):
            _, summary, candidate, _ = revision
            if summary not in best or candidate["avg"] > best[summary][2]["avg"]:
                best[summary] = revision

        if not best:
            return ""

        rows = [
            "| Revision Summary | " + " | ".join((*CAPABILITIES, "avg")) + " |",
            "|---|" + "---:|" * (len(CAPABILITIES) + 1),
        ]
        for _, summary, candidate, original_parent in sorted(best.values(), key=lambda item: item[0]):
            values = []
            deltas = profile_delta(original_parent, candidate) if original_parent else {}
            for name in (*CAPABILITIES, "avg"):
                delta = f"{deltas[name]:+.4f}" if deltas.get(name) is not None else "—"
                cell = f"{candidate[name]:.4f} ({delta})" if candidate[name] is not None else "—"
                values.append(cell)
            escaped_summary = summary.replace("|", "\\|").replace("\n", " ")
            rows.append(f"| {escaped_summary} | " + " | ".join(values) + " |")

        return (
            "### Previously explored revisions\n\n"
            "Here are the results of previous attempts. You can refer to them and avoid repeating revision directions "
            "that reduced accuracy. Values show accuracy; parentheses show the change relative to each attempt's parent.\n\n"
            + "\n".join(rows)
        )

    def reflection_prompt(self, context: dict) -> str:
        parent = context["parent"]
        sections = [
            "### Task\n\n" + REFLECTION_TASK + "\n\n" + capability_overview()
            + "\n\n" + CAPABILITY_FOCUS.format(target=context["target"]),
            "### Memory abstractions\n\n" + MEMORY_INTERFACE,
            "### Current implementation\n\n" + parent.variant.source,
            "### Current measurements\n\nAverage accuracy by capability:\n\n"
            + accuracy_table({"Acc": parent.capability_profile})
            + "\n\nLength diagnostics:\n\n" + length_table(parent.metrics),
            "### Representative cases\n\n" + CAPABILITY_CASE_DISPLAY_NOTE
            + "\n" + json.dumps(context["cases"], ensure_ascii=False),
            context["history"],
            '### Output\n\nReturn exactly one JSON object: {"diagnosis": "<one code-and-case-grounded problem '
            'and concrete implementation change>"}.',
        ]
        return "\n\n".join(part for part in sections if part)

    @staticmethod
    def retry_feedback(attempts: list[dict]) -> str:
        relevant = [
            attempt for attempt in attempts
            if attempt.get("error_feedback") or "measurement" in attempt
        ]
        if not relevant:
            return ""

        parts = ["\n\n### Previous attempts"]
        for attempt in relevant:
            parts.extend([
                f"#### Attempt {attempt['attempt']}",
                "Summary:\n" + attempt.get("summary", ""),
                "Code:\n" + attempt.get("code", ""),
            ])
            message = attempt.get("error_feedback")
            if message:
                parts.append("The attempt failed:\n\n" + message)
            else:
                measurement = attempt["measurement"]
                table = accuracy_table({
                    "Base": measurement["parent"],
                    "Attempt": measurement["candidate"],
                    "Current Specialists": {**measurement["specialists"], "avg": None},
                })
                parts.append("The accuracy changes for this attempt were:\n\n" + table)
                if measurement["reasons"]:
                    parts.append("Admission rejected: " + "; ".join(measurement["reasons"]))
                if attempt.get("case_results"):
                    parts.append(
                        "Case Results for this attempt:\n"
                        + json.dumps(attempt["case_results"], ensure_ascii=False)
                    )

        parts.append(
            "Analyze the previous attempts and their behavior on the same cases, then follow the diagnosis to revise "
            "Current implementation. Do not repeat changes shown to be ineffective or harmful. "
            "Return a complete diff against Current implementation, not against a previous attempt."
        )
        return "\n\n".join(parts)

    def generate_refinement(self, context: dict, diagnosis: dict, row: dict) -> dict | None:
        state = self.state
        parent = context["parent"]
        target = context["target"]

        sections = [
            "### Task\n\n" + CODING_TASK + "\n\n" + capability_overview()
            + "\n\n" + CAPABILITY_FOCUS.format(target=target),
            "### Memory abstractions\n\n" + MEMORY_INTERFACE,
            "### Current implementation\n\n" + parent.variant.source,
            "### Current measurements\n\nAverage accuracy by capability:\n\n"
            + accuracy_table({"Acc": parent.capability_profile}),
            "### Diagnosis\n\nThe diagnosis below analyzes Current implementation; follow it to implement the requested change.\n\n"
            + diagnosis["diagnosis"],
            "### Representative cases\n\n" + CAPABILITY_CASE_DISPLAY_NOTE + "\n" + json.dumps(context["cases"], ensure_ascii=False),
            context["history"],
            "### How to write the patch\n\n" + PATCH_GUIDANCE.rstrip(),
        ]
        base_prompt = "\n\n".join(part for part in sections if part)

        attempts = row["attempts"]
        candidate_managers = []
        for number in range(1, ATTEMPTS + 1):
            prompt = base_prompt + self.retry_feedback(attempts) + CODER_OUTPUT
            attempt = {"attempt": number, "prompt": prompt, "accepted": False}
            attempts.append(attempt)
            stage = "coding"

            try:
                proposal = state.propose_revision(parent, prompt, attempt)
                stage = "train evaluation"
                train_result = state.evaluate_split(
                    proposal["variant"],
                    parent,
                    candidates=candidate_managers,
                )
                scores, managers, predictions = train_result
                candidate_managers.append(managers)

                specialists = {
                    name: node.capability_profile[name]
                    for name, node in self.parent_by_capability.items()
                }
                reasons = admission_reasons(target, parent.capability_profile, scores, specialists)
                attempt["measurement"] = {
                    "parent": parent.capability_profile,
                    "candidate": scores,
                    "specialists": specialists,
                    "reasons": reasons,
                }
                attempt["accepted"] = not reasons
                print(
                    f"[refinement-inner] iter-{row['iteration']:02d}/{number} target={target} "
                    f"avg={parent.capability_profile['avg']:.4f}->{scores['avg']:.4f} accepted={not reasons}",
                    flush=True,
                )

                try:
                    cases = state.build_training_cases(managers)
                except Exception as error:
                    if not reasons or isinstance(error, LLMBackendError):
                        raise
                    attempt["case_feedback_error"] = type(error).__name__
                    cases = []

                if not reasons:
                    row["chosen_attempt"] = number
                    return {**proposal, "cases": cases, "train_result": train_result}

                cases_by_id = {case["id"]: case for case in cases}
                sample_scores = {prediction.id: prediction.score for prediction in predictions}
                attempt["case_results"] = []
                for sample_id, original in zip(row["case_ids"], context["cases"]):
                    unavailable = attempt.get("case_feedback_error")
                    if unavailable is None:
                        try:
                            shown = render_case(
                                cases_by_id[sample_id], state.embedder, length_metrics_only=True,
                            )
                        except LLMBackendError:
                            raise
                        except Exception as error:
                            unavailable = type(error).__name__
                        else:
                            attempt["case_results"].append(shown)
                            continue

                    fallback = {
                        key: original[key]
                        for key in ("primary", "secondary", "question", "golden_answer")
                    }
                    fallback["answer_score"] = round(sample_scores[sample_id], 4)
                    fallback["unavailable"] = unavailable
                    attempt["case_results"].append(fallback)
            except Exception as error:
                attempt["accepted"] = False
                attempt["error"] = short_traceback(error)
                if "error_feedback" not in attempt:
                    attempt["error_feedback"] = agent_error_feedback(error, stage)
                if isinstance(error, LLMBackendError):
                    print(f"[refinement-inner] iter-{row['iteration']:02d}/{number} failed: {error}", flush=True)

        return None

    def run_refinement(self, generations: int, start_iteration: int = COLD_START_ROUNDS + 1) -> dict:
        state = self.state
        for iteration in range(start_iteration, start_iteration + generations):
            row = {"iteration": iteration, "phase": "refinement", "status": "running", "stage": "selection",
                   "attempts": []}
            try:
                decision = self.select_target()
                target = decision["target"]
                parent = self.parent_by_capability[target]
                row.update(target=target, parent=parent.id, selection=decision)
                history = {node.id: state.evaluations_by_node[node.id]["cases"] for node in state.nodes
                           if node.target == target and node is not parent}
                records = state.evaluations_by_node[parent.id]["cases"]
                ids = self.case_pool.select_cases(target, records, history)
                row["case_ids"] = ids
                row["stage"] = "case_display"
                by_id = {case["id"]: case for case in records}
                context = {
                    "parent": parent, "target": target,
                    "cases": [render_case(by_id[key], state.embedder, length_metrics_only=True) for key in ids],
                    "history": self.history_prompt(parent, target),
                }
                row["selected_cases"] = [{"case_id": key, **case} for key, case in zip(ids, context["cases"])]
                row["stage"] = "reflection"
                diagnosis = state.request_diagnosis(self.reflection_prompt(context), row)
                if not diagnosis:
                    row["reason"] = "reflection produced no diagnosis"
                    continue
                row["stage"] = "coding"
                result = self.generate_refinement(context, diagnosis, row)
                if result is None:
                    row["reason"] = "no admitted attempt"
                    continue
                row["stage"] = "full_evaluation"
                evaluation = state.evaluate_variant(
                    result["variant"], parent,
                    train_result=result["train_result"], train_cases=result["cases"],
                )
                child = state.build_candidate_node(parent, iteration, result, diagnosis["diagnosis"], evaluation,
                                                   phase="refinement", target=target)
                row["stage"] = "commit"
                child.improved_capabilities = [
                    name for name, current in self.parent_by_capability.items()
                    if child.capability_profile[name] > current.capability_profile[name]
                ]
                self.parent_by_capability.update(dict.fromkeys(child.improved_capabilities, child))
                state.commit_node(child, evaluation, row)
            except Exception as error:
                row["reason"] = short_traceback(error)
                print(f"[refinement] iteration {iteration}: {row['reason'].splitlines()[-1]}", flush=True)
            finally:
                state.finish_round(self.out_dir, row)
        state.specialists.select_specialists(state.nodes)
        return state.stage_summary(
            "refinement", self.out_dir, start_iteration=start_iteration, budget=generations,
            stop_reason="budget processed" if generations else "no refinement budget",
            training_dependencies={"primary_counts": self.training_dependencies.primary_counts,
                                   "pair_counts": self.training_dependencies.pair_counts,
                                   "D": self.training_dependencies.dependency_rates},
            specialists=state.specialists.snapshot(),
        )
