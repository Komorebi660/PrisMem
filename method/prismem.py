"""PrisMem capabilities and three-stage memory evolution."""
from pathlib import Path

from benchmark.schema import DataSample

from .runtime import PrisMemManager, load_patch
from .stage1 import ColdStartEvolver
from .stage2 import RefinementEvolver
from .stage3 import IntegrationEvolver
from .evolution import CAPABILITIES, COLD_START_ROUNDS, INTEGRATION_ROUNDS, EvolutionState

__all__ = [
    "PrisMemManager", "evolve_memory", "load_patch",
    "CAPABILITY_SETS", "MIN_ITERATIONS", "configure_capabilities", "evaluation_capabilities",
]

MIN_ITERATIONS = COLD_START_ROUNDS + INTEGRATION_ROUNDS


CAPABILITY_SETS = {
    5: {
        "factual_retrieval": "preserve and recover specific facts, names, exact values, lists, and procedures with the entities, relations, units, and conditions needed to interpret them. Distinguish repeated mentions from distinct occurrences, and combine compatible evidence when details are spread across records.",
        "temporal": "recover event sequences, discussion order, and state changes. Distinguish statement time, actual or planned event time, and the period in which a state applies. Use supported updates and time references to answer from the requested current, historical, comparative, or progression perspective.",
        "preference_extraction": "recover user preferences, instructions, constraints, and needs with their strength, duration, conditions, and scope. Distinguish explicit guidance, supported tendencies, and temporary choices, retaining exceptions and revisions. Apply relevant guidance to the content and presentation of the current response, including new requests.",
        "multi_session_synthesis": "connect evidence across sessions using consistent entity and event identities. Cover the requested aspects, instances, or stages and explain their supported relationships, reasons, and changes. Combine facts for summaries, comparisons, and calculations with consistent scope and units, distinguishing component values from totals and counting distinct instances.",
        "adversarial": "assess support for the question's premises and conclusions. Use source, statement status, time, and scope to distinguish supported updates and different situations from unresolved conflicts. Answer supported parts, qualify uncertainty, and abstain where evidence is insufficient. Keep missing information distinct from explicit negative evidence; retrieval omissions alone do not establish absence.",
    },
    3: {
        "information_retrieval": "Recover and use stored information: explicit facts, names, values, lists, procedures, and user preferences, standing instructions, constraints or needs. This includes applying remembered guidance to a new response. Use as primary when locating and correctly applying the stored information is the central requirement, rather than transforming relationships between events or judging whether evidence supports an answer.",
        "relational_reasoning": "Connect and transform remembered information: order or date events, calculate durations, track which state is valid after updates, or integrate evidence across events/sessions for comparisons, calculations, explanations and summaries. Preserve event/entity identities and temporal scope. Use as primary when answering requires a temporal, state-transition or multi-evidence relationship rather than simply recovering or applying a record.",
        "evidence_assessment": "Assess whether remembered evidence supports the question and a definite answer. Detect incompatible claims, distinguish genuine contradiction from an explained update or difference in scope, handle false premises, and qualify or abstain when support is absent or unresolved. Use as primary when uncertainty, conflict or insufficiency controls the appropriate answer, not merely because any answer should be grounded.",
    },
    7: {
        "factual_retrieval": "Recover explicit facts, names, exact values, lists or procedures with their entities, relations, units and conditions. Use as primary when direct information recovery is central. A fact merely bearing a date is not automatically temporal reasoning. Do not select this as a secondary just because every task involves retrieving something.",
        "temporal_reasoning": "Recover event or discussion order, resolve relative time references, align event dates, compare times, or calculate temporal intervals. Distinguish statement time from actual/planned event time. Use as primary when order, dates in relation to other events, or duration is the requested result. Choosing a superseding attribute value belongs to state_updating.",
        "state_updating": "Track successive compatible revisions to an attribute, plan, status or belief, retaining their effective time and scope. Select the current/latest value or reconstruct the value at a requested historical point; distinguish a valid replacement from an unresolved contradiction. Use as primary when determining which state holds after updates is decisive. A broad developmental summary or a calculation combining several values belongs to multi_session_synthesis.",
        "preference_extraction": "Recover and apply a user's preference, standing instruction, constraint or need with its strength, duration, conditions and scope. Distinguish explicit guidance from a supported tendency and a temporary choice, retaining exceptions and revisions. Use as primary when remembered guidance controls the content or presentation of a response, including a new recommendation or request.",
        "multi_session_synthesis": "Connect evidence across distinct events or sessions to cover requested aspects and explain their supported relationships. Integrate facts for multi-aspect summaries, comparisons, causal explanations or non-temporal calculations; preserve entity/event identities and count distinct occurrences. Use as primary when the answer requires a combined account or derivation, not simply an event ordering, elapsed-time calculation or latest-value lookup. Several snippets alone do not imply this capability.",
        "conflict_resolution": "Recognize incompatible claims or misleading premises and determine whether source, status, scope or a supported update resolves them. If incompatibility remains unresolved, explicitly qualify the answer or ask for clarification rather than silently selecting a claim. Use as primary when conflicting positive evidence controls the answer. Ordinary compatible updates belong to state_updating; missing evidence without incompatible claims belongs to abstention.",
        "abstention": "Recognize that the history does not support a requested fact or conclusion, distinguish missing information from explicit negative evidence, answer any supported parts and decline or qualify the unsupported part. Use as primary when insufficient support or an unsupported premise makes non-invention central. An empty evidence-snippet list alone is not proof that the full history lacks support; consider the reference answer and any evidence limitations.",
    },
}


# Map to the default classification.
NATIVE_CAPABILITIES = {
    "beam": {
        "information_extraction": "factual_retrieval",
        "event_ordering": "temporal_reasoning",
        "temporal_reasoning": "temporal_reasoning",
        "knowledge_update": "state_updating",
        "preference_following": "preference_extraction",
        "instruction_following": "preference_extraction",
        "multi_session_reasoning": "multi_session_synthesis",
        "summarization": "multi_session_synthesis",
        "contradiction_resolution": "conflict_resolution",
        "abstention": "abstention",
    },
    "longmemeval": {
        "single-session-user": "factual_retrieval",
        "single-session-assistant": "factual_retrieval",
        "single-session-preference": "preference_extraction",
        "multi-session": "multi_session_synthesis",
        "temporal-reasoning": "temporal_reasoning",
        "knowledge-update": "state_updating",
        "abstention": "abstention",
    },
    "ama": {
        "A": "factual_retrieval",        # Recall
        "B": "multi_session_synthesis",  # Causal inference across actions and observations
        "C": "state_updating",           # State updating
        "D": "multi_session_synthesis",  # State abstraction across the trajectory
    },
}

CAPABILITY_MERGES = {
    7: {},
    5: {
        "temporal_reasoning": "temporal",
        "state_updating": "temporal",
        "conflict_resolution": "adversarial",
        "abstention": "adversarial",
    },
    3: {
        "factual_retrieval": "information_retrieval",
        "preference_extraction": "information_retrieval",
        "temporal_reasoning": "relational_reasoning",
        "state_updating": "relational_reasoning",
        "multi_session_synthesis": "relational_reasoning",
        "conflict_resolution": "evidence_assessment",
        "abstention": "evidence_assessment",
    },
}


CAPABILITIES.update(CAPABILITY_SETS[5])


def configure_capabilities(number: int) -> None:
    """Select the process-wide taxonomy before classification or evolution starts."""
    definitions = CAPABILITY_SETS[number]
    # Preserve references imported by the evolution stages.
    CAPABILITIES.clear()
    CAPABILITIES.update(definitions)


def evaluation_capabilities(samples: list[DataSample], dataset: str, number: int) -> dict[str, str]:
    """Resolve one capability per question without changing the native type used for splitting."""
    merges = CAPABILITY_MERGES[number]
    by_type = {key: merges.get(name, name) for key, name in NATIVE_CAPABILITIES[dataset].items()}
    result = {}
    for sample in samples:
        native_type = "abstention" if sample.meta_dict.get("abstention") else sample.type
        if native_type not in by_type:
            raise ValueError(f"No {dataset} capability mapping for {sample.id}: {native_type}")
        result[sample.id] = by_type[native_type]
    return result


def evolve_memory(
    train: list[DataSample],
    val: list[DataSample],
    *,
    benchmark,
    llm,
    reflect_llm,
    embedder,
    capability_labels,
    out_dir: str,
    workers: int,
    extract_workers: int,
    judge_workers: int,
    generations: int = 20,
    seed: int = 42,
) -> dict:
    directory = Path(out_dir)
    refinement_rounds = generations - MIN_ITERATIONS
    first_refinement = COLD_START_ROUNDS + 1
    first_integration = first_refinement + refinement_rounds

    # Stage I: Cold start.
    cold_start = ColdStartEvolver(
        train,
        val,
        benchmark=benchmark,
        llm=llm,
        reflect_llm=reflect_llm,
        embedder=embedder,
        capability_labels=capability_labels,
        out_dir=directory / "stage1",
        seed=seed,
        workers=workers,
        extract_workers=extract_workers,
        judge_workers=judge_workers,
    )
    cold_start_summary = cold_start.run_cold_start(COLD_START_ROUNDS)
    best_cold_start_node = next(
        node for node in cold_start.nodes if node.id == cold_start_summary["best_node"]
    )
    state = EvolutionState(cold_start, best_cold_start_node)
    # Release non-selected cold-start memory states before Stage II.
    del cold_start

    # Stage II: Dependency-guided capability refinement.
    refinement_summary = RefinementEvolver(state, directory / "stage2").run_refinement(
        refinement_rounds,
        start_iteration=first_refinement,
    )

    # Stage III: Trace-guided specialist integration.
    integration_summary = IntegrationEvolver(state, directory / "stage3").run_integration(
        first_integration
    )
    best = next(node for node in state.nodes if node.id == integration_summary["best_node"])

    summaries = {
        "stage1": cold_start_summary,
        "stage2": refinement_summary,
        "stage3": integration_summary,
    }
    stage_fields = ("start_iteration", "budget", "best_node", "best_train", "best_val", "best_value")
    return {
        "variant": best.variant.source,
        "best_node": best.id,
        "capabilities": list(CAPABILITIES),
        "seed_train": cold_start_summary["seed_train"],
        "seed_val": cold_start_summary["seed_val"],
        "seed_value": cold_start_summary["seed_value"],
        "best_train": integration_summary["best_train"],
        "best_val": integration_summary["best_val"],
        "best_value": integration_summary["best_value"],
        "budget": generations,
        "seed": seed,
        "stages": {
            name: {key: summary[key] for key in stage_fields}
            for name, summary in summaries.items()
        },
    }
