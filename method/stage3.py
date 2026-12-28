"""Stage III: lineage-guided integration of capability specialists."""
from __future__ import annotations

import json
import math
from pathlib import Path

from common import extract_json
from model import LLMBackendError

from .diagnostics import render_case
from .evolution import (
    ATTEMPTS,
    CAPABILITIES,
    CAPABILITY_CASE_DISPLAY_NOTE,
    CODER_OUTPUT,
    INTEGRATION_ROUNDS,
    MEMORY_INTERFACE,
    PATCH_GUIDANCE,
    SYSTEM_PROMPT,
    EvolutionNode,
    EvolutionState,
    accuracy_table,
    active_capabilities,
    agent_error_feedback,
    capability_overview,
    length_table,
    profile_delta,
    short_traceback,
)

INTEGRATION_TASK = (
    "Plan one integrated Memory Program based on the given Base implementation. Compare the supplied capability "
    "specialist implementations using their complete accuracy profiles, lineage, and paired cases. Consider gains "
    "and regressions across all capabilities rather than only a specialist's target capability. Select compatible, "
    "evidence-supported improvements, retain useful base behavior, and resolve conflicts and shared dependencies. "
    "Whole-program gains suggest hypotheses, not proof that a particular mechanism caused them. Return an "
    "implementation-ready plan: specify what to change, where, and how, including required schema, instruction, "
    "indexing, retrieval, and helper updates."
)
INTEGRATION_CODING_TASK = (
    "Implement the integration plan against Base implementation, using the supplied capability specialist implementations. "
    "Integrate required schema, instruction, indexing, retrieval, and helper dependencies together; resolve conflicts "
    "and preserve compatible base behavior. Use case changes to refine the integration, not benchmark-specific rules or an unrelated redesign."
)
PLANNING_RULES = (
    "Use the lineage topology explicitly. Follow each root-to-candidate path and "
    "inspect edges to distinguish inherited mechanisms from genuinely new changes. Plan transfers from "
    "candidates closest to the base before farther specialists, avoid re-applying mechanisms already shared "
    "through ancestry, and resolve conflicts and dependencies across schema, instructions, indexing, retrieval, "
    "and helpers. Produce one unified, implementation-ready plan against Base implementation; do not split it "
    "into separately executed coding steps. Within the current integration attempt, coding trials refine this plan against the fixed base."
)
PAIRED_CASE_NOTE = (
    "Each pair compares base and a capability specialist on the same cases, or base and its recorded parent when base "
    "covers that capability. Numbered keys identify cases, *_case names identify specialist implementations, "
    "and *_parent identifies the parent comparison. The mode identifies which implementation scored higher. "
    "Cases may show advantages in either direction: use specialist advantages to guide merging, base advantages "
    "to guide preservation, and base-parent differences to inspect both retained improvements and lost behavior."
    + "\n" + CAPABILITY_CASE_DISPLAY_NOTE
    + ' For "extracted_as", "same_as_base" means the content is identical to what the Base program produced for the same case.'
)


def admission_reasons(parent: dict[str, float | None], candidate: dict[str, float | None],
                      pooled_counts: dict[str, int]) -> list[str]:
    reasons = []
    for capability in active_capabilities(parent):
        allowance = max(0.10 * parent[capability], 1 / pooled_counts[capability])
        boundary = parent[capability] - allowance
        if candidate[capability] < boundary and not math.isclose(
            candidate[capability], boundary, rel_tol=1e-12, abs_tol=1e-12,
        ):
            reasons.append(f"{capability} value drops by more than {allowance:.6f} over the base "
                           "(the larger of 10% of base value and one pooled question)")
    return reasons


class IntegrationEvolver:
    def __init__(self, state: EvolutionState, out_dir: Path):
        self.state = state
        self.out_dir = out_dir
        self.pooled_counts = {
            name: state.train_counts.get(name, 0) + state.validation_counts.get(name, 0)
            for name in CAPABILITIES
        }

    def node_view(self, node: EvolutionNode) -> dict:
        return {
            "id": node.id,
            "iteration": node.iteration,
            "parent": node.parent.id if node.parent else None,
            "phase": node.phase,
            "target": node.target,
            "summary": node.summary,
            "diagnosis": node.diagnosis,
            "components": list(node.components),
            "accuracy": self.state.specialists.weighted_profile(node),
        }

    def build_lineage(self, base: EvolutionNode) -> dict:
        specialists = {name: node.id for name, node in self.state.specialists.programs.items()}
        programs = {node.id: node for node in self.state.nodes}
        paths = {}
        traced = {}

        for node_id in dict.fromkeys([base.id, *specialists.values()]):
            node = programs[node_id]
            path = []
            while node is not None:
                path.append(node.id)
                traced[node.id] = node
                node = node.parent
            paths[node_id] = list(reversed(path))

        ordered = sorted(traced.values(), key=lambda node: (node.iteration, node.id))
        return {
            "initial_program": self.state.root.id,
            "candidates": {"base": base.id, "specialists": specialists},
            "paths": paths,
            "nodes": {
                node.id: {"accuracy": self.state.specialists.weighted_profile(node)}
                for node in ordered
            },
            "edges": [
                {
                    "parent": node.parent.id,
                    "child": node.id,
                    "phase": node.phase,
                    "target": node.target,
                    "summary": node.summary,
                }
                for node in ordered
                if node.parent is not None
            ],
        }

    def integration_context(self, base: EvolutionNode) -> dict:
        sources = {}
        specialists = {}
        base_view = self.node_view(base)

        for capability, specialist in self.state.specialists.programs.items():
            info = self.node_view(specialist)
            info["same_source_as_base"] = specialist.variant.source == base.variant.source
            specialists[capability] = info

            if not info["same_source_as_base"]:
                source = sources.setdefault(specialist.variant.source, {
                    "source": specialist.variant.source,
                    "nodes": [],
                    "specialist_for": [],
                })
                if not any(node["id"] == specialist.id for node in source["nodes"]):
                    source["nodes"].append({
                        **info,
                        "gains_over_base": profile_delta(base_view["accuracy"], info["accuracy"]),
                    })
                source["specialist_for"].append(capability)

        return {
            "base": base_view,
            "specialists": specialists,
            "sources": list(sources.values()),
            "lineage": self.build_lineage(base),
        }

    def select_differential_cases(self, base: EvolutionNode) -> dict:
        capabilities = {}
        for capability, specialist in self.state.specialists.programs.items():
            if specialist.id != base.id:
                first, second = specialist, base
                modes = ("specialist_over_base", "base_over_specialist")
            elif base.parent is not None:
                first, second = base, base.parent
                modes = ("base_over_parent", "parent_over_base")
            else:
                continue

            first_records = self.state.evaluations_by_node[first.id]["cases"]
            second_records = self.state.evaluations_by_node[second.id]["cases"]
            directions: list[list[dict]] = [[], []]

            for record, other in zip(first_records, second_records):
                if record["primary"] != capability:
                    continue
                first_score = record["accuracy"]
                second_score = other["accuracy"]
                if first_score == second_score:
                    continue

                if first_score > second_score:
                    direction = 0
                    winner, reference = first, second
                    winner_score, reference_score = first_score, second_score
                else:
                    direction = 1
                    winner, reference = second, first
                    winner_score, reference_score = second_score, first_score

                directions[direction].append({
                    "mode": modes[direction],
                    "winner": winner.id,
                    "reference": reference.id,
                    "case_id": record["id"],
                    "winner_score": winner_score,
                    "reference_score": reference_score,
                    "score_gap": winner_score - reference_score,
                })

            for candidates in directions:
                candidates.sort(key=lambda item: (-item["score_gap"], item["case_id"]))

            selected = [candidates[0] for candidates in directions if candidates]
            if len(selected) == 1:
                nonempty = next(candidates for candidates in directions if candidates)
                selected.extend(nonempty[1:2])

            for number, item in enumerate(selected, 1):
                item["case_key"] = f"{capability}_case{number}"
            if selected:
                capabilities[capability] = selected

        return capabilities

    def render_paired_cases(self, selected_case_pairs: dict) -> list[dict]:
        rendered = []
        cases_by_node = {}

        for capability, items in selected_case_pairs.items():
            for item in items:
                cases = {}
                for role in ("reference", "winner"):
                    node_id = item[role]
                    if node_id not in cases_by_node:
                        records = self.state.evaluations_by_node[node_id]["cases"]
                        cases_by_node[node_id] = {record["id"]: record for record in records}
                    cases[role] = cases_by_node[node_id][item["case_id"]]

                predictions = tuple(case["prediction_answer"] for case in cases.values())
                views = []
                for role in ("reference", "winner"):
                    rendered_case = render_case(
                        cases[role],
                        self.state.embedder,
                        length_metrics_only=True,
                        predictions=predictions,
                    )
                    views.append({
                        "node": item[role],
                        "role": role,
                        "score": item[f"{role}_score"],
                        "case": rendered_case,
                    })
                rendered.append({**item, "capability": capability, "views": views})

        return rendered

    def format_case_comparisons(self, context: dict) -> dict:
        cases = {}
        base_id = context["base"]["id"]

        for selected in context["cases"]:
            views = {view["node"]: view["case"] for view in selected["views"]}
            base_case = views[base_id]
            base_extracted = base_case["golden_evidence"]["extracted_as"]
            parent_pair = selected["mode"] in ("base_over_parent", "parent_over_base")
            name = f"{selected['capability']}_{'parent' if parent_pair else 'case'}"
            other = selected["reference"] if selected["winner"] == base_id else selected["winner"]

            entry = {
                "mode": selected["mode"],
                "primary": base_case["primary"],
                "secondary": base_case["secondary"],
                "question": base_case["question"],
                "golden_answer": base_case["golden_answer"],
                "original_text": base_case["golden_evidence"]["original_text"],
            }
            for label, shown in (("base", base_case), (name, views[other])):
                output = {
                    key: shown[key]
                    for key in ("prediction_answer", "answer_score", "query_plan", "retrieved")
                }
                extracted = shown["golden_evidence"]["extracted_as"]
                same_as_base = label != "base" and json.dumps(extracted) == json.dumps(base_extracted)
                output["extracted_as"] = "same_as_base" if same_as_base else extracted
                entry[label] = output
            cases[selected["case_key"]] = entry

        return cases

    @staticmethod
    def specialist_prompt_context(context: dict) -> dict:
        base_versions = [
            f"{name}_case"
            for name, node in context["specialists"].items()
            if node["same_source_as_base"]
        ]
        implementations = []
        for source in context["sources"]:
            measurements = []
            for node in source["nodes"]:
                versions = [
                    f"{name}_case"
                    for name in source["specialist_for"]
                    if context["specialists"][name]["id"] == node["id"]
                ]
                measurements.append({
                    "versions": versions,
                    "accuracy_gain_over_base": node["gains_over_base"],
                })
            implementations.append({"source": source["source"], "measurements": measurements})
        return {"base_versions": base_versions, "implementations": implementations}

    def measurements_prompt(self, base: EvolutionNode, context: dict) -> str:
        profiles = {base.id: context["base"]["accuracy"]}
        aliases = {base.id: ["Base"]}

        for capability, node in context["specialists"].items():
            if node["id"] != base.id:
                profiles[node["id"]] = node["accuracy"]
                aliases.setdefault(node["id"], []).append(f"{capability}_case")

        for selected in context["cases"]:
            if selected["mode"] in ("base_over_parent", "parent_over_base"):
                parent = base.parent
                profiles[parent.id] = self.state.specialists.weighted_profile(parent)
                names = aliases.setdefault(parent.id, [])
                name = f"{selected['capability']}_parent"
                if name not in names:
                    names.append(name)

        labeled_profiles = {
            f"{' / '.join(aliases[node_id])} ({node_id})": profile
            for node_id, profile in profiles.items()
        }
        table = accuracy_table(labeled_profiles)
        return (
            "### Current measurements\n\nAverage accuracy by capability for the supplied implementations:\n\n"
            + table
        )

    def planning_prompt(self, base: EvolutionNode, context: dict, integration_history: list[dict]) -> str:
        return "\n\n".join(part for part in [
            "### Task\n\n" + INTEGRATION_TASK + "\n\n" + capability_overview(),
            "### Memory abstractions\n\n" + MEMORY_INTERFACE,
            "### Base implementation\n\n" + base.variant.source
            + "\n\n**Length Measurements of Base implementation**\n\n" + length_table(base.metrics),
            "### Evolution trace\n\n" + json.dumps(context["lineage"], ensure_ascii=False),
            "### Capability specialist implementations\n\n" + json.dumps(self.specialist_prompt_context(context), ensure_ascii=False),
            self.measurements_prompt(base, context),
            "### Differential Paired Cases\n\n" + PAIRED_CASE_NOTE + "\n"
            + json.dumps(context["case_comparisons"], ensure_ascii=False),
            "### Planning rules\n\n" + PLANNING_RULES,
            self.replan_feedback(context, integration_history),
            '### Output\n\nReturn exactly one JSON object: {"plan": "<concrete integration plan '
            'specifying changes and dependencies>"}.',
        ] if part)

    def generate_integration_plan(
        self, base: EvolutionNode, context: dict, integration_history: list[dict], row: dict,
    ) -> dict:
        prompt = self.planning_prompt(base, context, integration_history)
        row["planning"] = {"prompt": prompt, "replies": []}
        for _ in range(3):
            reply = self.state.reflect_llm.run(prompt, system_prompt=SYSTEM_PROMPT, json_object=True)
            row["planning"]["replies"].append(reply)
            parsed = extract_json(reply, default={})
            if isinstance(parsed, dict) and isinstance(parsed.get("plan"), str) and parsed["plan"].strip():
                row["integration_plan"] = parsed["plan"]
                return parsed
        raise ValueError("expected a JSON object with a non-empty plan string after 3 planning calls")

    def coding_prompt(
        self, base: EvolutionNode, context: dict, plan: dict, coding_trials: list[dict],
    ) -> str:
        prompt = "\n\n".join([
            "### Task\n\n" + INTEGRATION_CODING_TASK + "\n\n" + capability_overview(),
            "### Memory abstractions\n\n" + MEMORY_INTERFACE,
            "### Base implementation\n\n" + base.variant.source,
            "### Capability specialist implementations\n\n" + json.dumps(self.specialist_prompt_context(context), ensure_ascii=False),
            self.measurements_prompt(base, context),
            "### Integration Plan\n\n" + plan["plan"],
            "### Paired Differential Cases\n\n" + PAIRED_CASE_NOTE + "\n"
            + json.dumps(context["case_comparisons"], ensure_ascii=False),
            "### How to write the patch\n\n" + PATCH_GUIDANCE.replace(
                "Current implementation", "Base implementation").replace("previous attempt", "previous trial").rstrip(),
        ])
        feedback = []
        for trial in coding_trials:
            details = self.trial_feedback(context, trial, include_code=True)
            if not details:
                continue
            feedback.append(f"#### Coding trial {trial['attempt']}")
            feedback.extend(details)
            if "value_profile" in trial:
                table = accuracy_table({
                    "Base": context["base"]["accuracy"], "Trial": trial["value_profile"],
                })
                feedback.append("The accuracy changes for this trial were:\n\n" + table)
        if feedback:
            prompt += "\n\n".join([
                "\n\n### Previous coding trials",
                "Below are some unsuccessful coding trials for the current Integration Plan. Analyze their implementations "
                "and behavior on the same cases, compare all capability scores, and revise the implementation while following this plan.",
                *feedback,
                "Return a complete diff against Base implementation, not against a previous trial.",
            ])
        return prompt + CODER_OUTPUT.replace("Current implementation", "Base implementation")

    def measured_case_feedback(self, context: dict, proposal: dict,
                               managers: dict, predictions: list, attempts: list[dict]) -> tuple[dict, list[dict] | None]:
        state = self.state
        scores = {prediction.id: prediction.score for prediction in predictions}
        previous = next((item for item in reversed(attempts) if "measurement" in item), None)
        previous_scores = {
            item["case_key"]: item["scores"]["candidate"]
            for item in previous["case_feedback"]["cases"]
        } if previous and "case_feedback" in previous else {}
        feedback = {"components": list(proposal["components"]), "cases": []}
        for selected in context["cases"]:
            sample_id = selected["case_id"]
            controls = {role: selected[f"{role}_score"] for role in ("winner", "reference")}
            score = scores[sample_id]
            previous_score = previous_scores.get(selected["case_key"])
            feedback["cases"].append({
                "case_key": selected["case_key"], "case_id": sample_id, "capability": selected["capability"],
                "scores": {**controls, "candidate": score, "previous_candidate": previous_score},
                "delta_from_winner": score - controls["winner"], "delta_from_reference": score - controls["reference"],
                "delta_from_previous": score - previous_score if previous_score is not None else None,
            })
        try:
            cases = state.build_training_cases(managers)
        except LLMBackendError:
            raise
        except Exception as error:
            feedback["render_error"] = f"{type(error).__name__}: {error}"
            return feedback, None
        by_id = {case["id"]: case for case in cases}
        for item, selected in zip(feedback["cases"], context["cases"]):
            try:
                record = by_id[item["case_id"]]
                predictions = (record["prediction_answer"],
                               *(view["case"]["prediction_answer"] for view in selected["views"]))
                shown = render_case(record, state.embedder, length_metrics_only=True, predictions=predictions)
                item["candidate_view"] = {key: shown[key] for key in (
                    "prediction_answer", "answer_score", "query_plan", "retrieved", "diagnostics")}
                item["candidate_view"]["golden_evidence"] = {
                    key: value for key, value in shown["golden_evidence"].items() if key != "original_text"}
            except LLMBackendError:
                raise
            except Exception as error:
                item["render_error"] = f"{type(error).__name__}: {error}"
        return feedback, cases

    def trial_feedback(self, context: dict, attempt: dict, *, include_code: bool) -> list[str]:
        if not attempt.get("error_feedback") and "measurement" not in attempt:
            return []

        parts = []
        if attempt.get("summary"):
            parts.append("Summary:\n" + attempt["summary"])
        if include_code and attempt.get("code"):
            parts.append("Code:\n" + attempt["code"])

        evidence = attempt.get("case_feedback", {})
        cases = {}
        for case in evidence.get("cases", []):
            if "candidate_view" in case:
                shown = case["candidate_view"]
                output = {
                    key: shown[key]
                    for key in ("prediction_answer", "answer_score", "query_plan", "retrieved")
                }
                extracted = shown["golden_evidence"]["extracted_as"]
                base_extracted = context["case_comparisons"][case["case_key"]]["base"]["extracted_as"]
                same_as_base = json.dumps(extracted) == json.dumps(base_extracted)
                output["extracted_as"] = "same_as_base" if same_as_base else extracted
            else:
                output = {"answer_score": case["scores"]["candidate"]}
                error = case.get("render_error", evidence.get("render_error"))
                if error:
                    output["error"] = "Case rendering failed: " + error.partition(":")[0]

            labels = self.state.capability_labels[case["case_id"]]
            cases[case["case_key"]] = {
                "primary": labels["primary"],
                "secondary": list(labels["secondary"]),
                **output,
            }

        if cases:
            parts.append("Case Results for this trial:\n" + json.dumps(cases, ensure_ascii=False))

        message = attempt.get("error_feedback")
        if message:
            parts.append(f"Error during {attempt['error_stage']}:\n" + message)
        elif "error" in attempt and "value_profile" not in attempt:
            measurement = attempt["measurement"]
            table = accuracy_table({"Base": measurement["parent"], "Trial": measurement["candidate"]})
            parts.append("Training accuracy only:\n\n" + table)

        if "case_feedback_error" in attempt:
            parts.append("Case rendering error:\n" + attempt["case_feedback_error"].partition(":")[0])

        return parts

    def replan_feedback(self, context: dict, integration_history: list[dict]) -> str:
        if not integration_history:
            return ""

        header = [
            "### Previous integration attempts",
            "Below are some previous integration plans and their coding results on the same cases. Compare all capability "
            "scores to identify trade-offs, examine the summaries and case outputs, and distinguish implementation "
            "errors from problems in the integration plan. Revise or remove unsupported or incompatible transfers "
            "instead of repeating unsuccessful directions. Produce a revised plan against the same Base implementation.",
        ]
        parts = []
        for plan_record in integration_history:
            results = []
            message = plan_record.get("error_feedback")
            if message:
                label = "Coding error" if plan_record.get("plan") else "Planning error"
                results.append(label + ":\n" + message)

            for trial in plan_record["attempts"]:
                details = self.trial_feedback(context, trial, include_code=False)
                if details:
                    results.append(f"##### Coding trial {trial['attempt']}")
                    results.extend(details)

            if not results:
                continue

            parts.append(f"#### Attempt {plan_record['attempt']}")
            if plan_record.get("plan"):
                parts.append("Previous plan:\n" + plan_record["plan"]["plan"])
            parts.extend(results)

            measured_trials = [trial for trial in plan_record["attempts"] if "value_profile" in trial]
            if measured_trials:
                profiles = {"Base": context["base"]["accuracy"]}
                for trial in measured_trials:
                    profiles[f"Coding trial {trial['attempt']}"] = trial["value_profile"]
                parts.append("Avg accuracy for these coding trials\n\n" + accuracy_table(profiles))

        return "\n\n".join(header + parts) if parts else ""

    def try_integration(
        self,
        base: EvolutionNode,
        context: dict,
        plan: dict,
        row: dict,
        evaluated_candidates: dict,
    ) -> bool:
        state = self.state
        coding_trials = row["attempts"]
        trial_number = len(coding_trials) + 1
        row["stage"] = "coding"
        row.pop("reason", None)

        prompt = self.coding_prompt(base, context, plan, coding_trials)
        attempt = {
            "attempt": trial_number,
            "base": base.id,
            "prompt": prompt,
            "accepted": False,
        }
        coding_trials.append(attempt)

        try:
            proposal = state.propose_revision(base, prompt, attempt)

            row["stage"] = "train_evaluation"
            train_result = state.evaluate_split(
                proposal["variant"],
                base,
                candidates=evaluated_candidates["managers"],
            )
            scores, managers, predictions = train_result
            evaluated_candidates["managers"].append(managers)
            attempt["measurement"] = {"parent": base.capability_profile, "candidate": scores}

            cases = None
            try:
                attempt["case_feedback"], cases = self.measured_case_feedback(
                    context, proposal, managers, predictions, coding_trials[:-1],
                )
            except LLMBackendError:
                raise
            except Exception as error:
                attempt["case_feedback_error"] = f"{type(error).__name__}: {error}"

            row["stage"] = "full_evaluation"
            evaluation = state.evaluate_variant(
                proposal["variant"],
                base,
                validation_candidates=evaluated_candidates["validation_managers"],
                train_result=train_result,
                train_cases=cases,
            )
            evaluated_candidates["validation_managers"].append(evaluation["validation_managers"])
            attempt["full_evaluation"] = {
                "ok": True,
                "train_acc": evaluation["train_acc"],
                "val_acc": evaluation["val_acc"],
                "value": evaluation["value"],
            }

            child = state.build_candidate_node(
                base, row["iteration"], proposal, plan["plan"], evaluation, phase="integration",
            )
            attempt["value_profile"] = state.specialists.weighted_profile(child)
            reasons = admission_reasons(context["base"]["accuracy"], attempt["value_profile"], self.pooled_counts)
            guard_passed = not reasons
            if child.value <= base.value:
                reasons.append("value must strictly improve over the base")

            attempt["admission"] = {
                "reasons": reasons,
                "value_improved": child.value > base.value,
                "capability_guard_passed": guard_passed,
            }
            if reasons:
                row["reason"] = "; ".join(reasons)
            else:
                child.integration_sources = [
                    {key: value for key, value in source.items() if key != "source"}
                    for source in context["sources"]
                ]
                row["stage"] = "commit"
                state.commit_node(child, evaluation, row)
                attempt["accepted"] = True
                row["chosen_attempt"] = trial_number
        except Exception as error:
            reason_text = short_traceback(error)
            attempt["error_stage"] = row["stage"]
            attempt["error"] = reason_text
            row["reason"] = reason_text
            if "error_feedback" not in attempt:
                attempt["error_feedback"] = agent_error_feedback(error, row["stage"])
            if row["stage"] == "full_evaluation":
                attempt["full_evaluation"] = {"ok": False, "reason": row["reason"]}
            last_line = row["reason"].splitlines()[-1]
            print(f"[integration] iteration {row['iteration']}/trial {trial_number}: {last_line}", flush=True)

        return attempt["accepted"]

    def run_integration(self, start_iteration: int) -> dict:
        base = max(self.state.nodes, key=lambda node: (node.value, node.iteration))
        context = None
        integration_history = []
        stop_reason = "integration budget exhausted"
        evaluated_candidates = {"managers": [], "validation_managers": []}

        for iteration in range(start_iteration, start_iteration + INTEGRATION_ROUNDS):
            if context is None:
                row = {
                    "iteration": iteration,
                    "phase": "integration",
                    "target": None,
                    "parent": base.id,
                    "status": "running",
                    "stage": "selection",
                }
                try:
                    context = self.integration_context(base)
                    row["specialists"] = context["lineage"]["candidates"]["specialists"]
                    selected_case_pairs = (
                        self.select_differential_cases(base) if context["sources"] else {}
                    )
                    if selected_case_pairs:
                        row["stage"] = "case_display"
                        context["cases"] = self.render_paired_cases(selected_case_pairs)
                        context["case_comparisons"] = self.format_case_comparisons(context)
                except Exception as error:
                    row["reason"] = short_traceback(error)
                    print(f"[integration] selection failed: {row['reason'].splitlines()[-1]}", flush=True)
                    self.state.finish_round(self.out_dir, row)
                    if isinstance(error, LLMBackendError):
                        context = None
                        continue
                    stop_reason = row["reason"]
                    break

                if not selected_case_pairs:
                    stop_reason = (
                        "no differential case gap" if context["sources"] else "no distinct specialist source"
                    )
                    row["status"] = "skipped"
                    row["reason"] = stop_reason
                    self.state.finish_round(self.out_dir, row)
                    break

            row = {
                "iteration": iteration,
                "phase": "integration",
                "target": None,
                "parent": base.id,
                "base_reason": "highest historical value",
                "status": "running",
                "stage": "planning",
                "specialists": context["lineage"]["candidates"]["specialists"],
                "selected_cases": context["cases"],
                "attempts": [],
            }
            plan_record = {"attempt": iteration - start_iteration + 1, "attempts": row["attempts"]}

            try:
                plan_record["plan"] = self.generate_integration_plan(base, context, integration_history, row)
                for _ in range(ATTEMPTS):
                    if self.try_integration(base, context, plan_record["plan"], row, evaluated_candidates):
                        break
            except Exception as error:
                row["reason"] = short_traceback(error)
                stage = "integration planning" if row["stage"] == "planning" else row["stage"]
                plan_record["error_feedback"] = agent_error_feedback(error, stage)
                print(f"[integration] iteration {iteration}: {row['reason'].splitlines()[-1]}", flush=True)
            finally:
                integration_history.append(plan_record)
                self.state.finish_round(self.out_dir, row)

            if row["status"] == "committed":
                stop_reason = "accepted integration"
                break

        return self.state.stage_summary(
            "integration",
            self.out_dir,
            start_iteration=start_iteration,
            budget=INTEGRATION_ROUNDS,
            stop_reason=stop_reason,
        )
