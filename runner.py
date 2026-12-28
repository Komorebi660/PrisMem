from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import shutil
import sys
import threading
import traceback
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path

from tqdm import tqdm

from benchmark import AMAAdapter, BeamAdapter, LongMemEvalAdapter
from benchmark.schema import BenchmarkAdapter, DataSample, Prediction
from benchmark.utils import load_development_data, split_evolution_samples
from common import atomic_write_text, write_json
from method import PrisMemManager, evolve_memory, load_patch, program
from method.prismem import (
    CAPABILITY_SETS,
    MIN_ITERATIONS,
    configure_capabilities,
    evaluation_capabilities,
)
from method.runtime import EmbeddingClient
from model import LLMBackendError, LLMConfig, get_llm_backend

MAX_EVAL_ROUNDS = 3


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evolve or evaluate PrisMem.")
    parser.add_argument(
        "--mode",
        choices=("train", "validate", "test"),
        required=True,
        help="Evolve a memory program, validate on held-out questions, or run the final test set.",
    )
    parser.add_argument("--dataset", choices=("beam", "longmemeval", "ama"), required=True)
    parser.add_argument("--llm-name", default="Qwen/Qwen3.8-27B")
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="Concurrent histories, questions or annotations (default: %(default)s)",
    )
    parser.add_argument(
        "--extract-workers",
        type=int,
        default=16,
        help="Concurrent extraction tasks per history or embedding requests per call (default: %(default)s)",
    )
    parser.add_argument(
        "--judge-workers",
        type=int,
        default=16,
        help="Concurrent judge requests per evaluation batch (default: %(default)s)",
    )
    parser.add_argument(
        "--store-dir",
        type=Path,
        default=Path("results/prismem") / datetime.now().strftime("%Y%m%d-%H%M%S-%f"),
        help="Output directory (default: results/prismem/<timestamp>)",
    )
    parser.add_argument(
        "--program",
        type=Path,
        help="For validate/test: artifact.json or its directory (default: STORE_DIR/artifact.json)",
    )
    parser.add_argument(
        "--force-rerun",
        action="store_true",
        help="Replace the entire experiment for train, or only the selected evaluation for validate/test",
    )

    training = parser.add_argument_group("train")
    training.add_argument("--iterations", type=int, help="Evolution budget (default: 20)")
    training.add_argument(
        "--capability-number",
        type=int,
        choices=sorted(CAPABILITY_SETS),
        help="Number of capabilities for classification and evolution (default: 5)",
    )
    training.add_argument(
        "--capability-labels",
        type=Path,
        help="Use an existing label file instead of benchmark/capabilities/<dataset>-<number>.json",
    )

    args = parser.parse_args(argv)
    if min(args.workers, args.extract_workers, args.judge_workers) < 1:
        parser.error("--workers, --extract-workers and --judge-workers must be positive")

    args.store_dir = args.store_dir.expanduser().absolute()
    args.skip_validation = args.mode == "validate" and args.dataset == "ama"

    if args.mode == "train":
        if args.program is not None:
            parser.error("--program is only used in validate/test mode")
        if args.iterations is None:
            args.iterations = 20
        if args.iterations < MIN_ITERATIONS:
            parser.error(
                "--iterations must be at least 8: 5 cold-start rounds and up to 3 integration attempts"
            )
        if args.capability_number is None:
            args.capability_number = 5
    elif not args.skip_validation:
        has_train_args = (
            args.iterations is not None
            or args.capability_number is not None
            or args.capability_labels is not None
        )
        if has_train_args:
            parser.error(
                "--iterations, --capability-number and --capability-labels are only used in train mode"
            )

        if args.program is not None:
            artifact = args.program.expanduser()
        else:
            artifact = args.store_dir / "artifact.json"
        if artifact.is_dir():
            artifact = artifact / "artifact.json"
        if artifact.name != "artifact.json" or not artifact.is_file():
            parser.error(
                f"Expected artifact.json at {artifact}; specify --program or an existing training --store-dir"
            )

        args.program = artifact
        if args.mode == "validate" or args.dataset == "ama":
            args.data_split = "test"
        else:
            args.data_split = "all"

    return args


def build_llm(llm_name: str, *, thinking: bool = False):
    config = {"llm_name": llm_name}
    if thinking:
        config.update(
            enable_thinking=True,
            thinking_effort="medium",
            max_out_tokens=65536,
            temperature=None,
            timeout=3600,
        )
    return get_llm_backend(LLMConfig(config))


@contextmanager
def stage_output(directory: Path, *, append_log: bool = False):
    """Redirect stdout/stderr to stdout.log and maintain command.txt and status.json."""
    atomic_write_text(directory / "command.txt", shlex.join([sys.executable, *sys.argv]) + "\n")
    status = {
        "state": "running",
        "started_at": datetime.now().astimezone().isoformat(),
        "finished_at": None,
        "exit_code": None,
        "runner_pid": os.getpid(),
    }
    write_json(directory / "status.json", status, indent=2)
    print(f"Stage: {directory}; log: {directory / 'stdout.log'}", flush=True)

    log_mode = "a" if append_log else "w"
    with (directory / "stdout.log").open(log_mode, encoding="utf-8", buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            try:
                yield
            except BaseException as error:
                exit_code = 130 if isinstance(error, KeyboardInterrupt) else 1
                status["state"] = "failed"
                status["exit_code"] = exit_code
                traceback.print_exc()
                raise
            else:
                status["state"] = "finished"
                status["exit_code"] = 0
            finally:
                status["finished_at"] = datetime.now().astimezone().isoformat()
                write_json(directory / "status.json", status, indent=2)


def artifact_capability_number(metadata: dict) -> int:
    capabilities = metadata.get("capabilities")
    for number, definitions in CAPABILITY_SETS.items():
        if capabilities == list(definitions):
            return number
    raise ValueError(f"Unsupported artifact capabilities: {capabilities}")


def train(args: argparse.Namespace, benchmark: BenchmarkAdapter) -> None:
    store = args.store_dir
    if args.capability_labels is not None and not args.capability_labels.is_file():
        raise FileNotFoundError(f"Missing capability labels: {args.capability_labels}")

    if store.exists() and any(store.iterdir()):
        if not args.force_rerun:
            raise FileExistsError(
                f"Training directory is not empty: {store}. Use --force-rerun or a new store."
            )
        shutil.rmtree(store)
    store.mkdir(parents=True, exist_ok=True)

    with stage_output(store):
        benchmark.judge_llm = build_llm(args.llm_name)
        development, _ = split_evolution_samples(benchmark.load(), args.dataset)
        configure_capabilities(args.capability_number)

        reflect_llm = build_llm(args.llm_name, thinking=True)
        train_samples, val_samples, capability_labels = load_development_data(
            development,
            benchmark=args.dataset,
            capabilities=CAPABILITY_SETS[args.capability_number],
            path=args.capability_labels,
            llm=reflect_llm,
            workers=args.workers,
        )
        # Exclude annotation tokens from evolution accounting.
        reflect_llm.take_usage()

        task_llm = build_llm(args.llm_name)
        embedder = EmbeddingClient(max_workers=args.extract_workers)
        program.OUT_CHAR_BUDGET = program.EVOLUTION_OUT_CHAR_BUDGET
        backends = (task_llm, reflect_llm, benchmark.judge_llm)

        artifact = evolve_memory(
            train_samples,
            val_samples,
            benchmark=benchmark,
            llm=task_llm,
            reflect_llm=reflect_llm,
            embedder=embedder,
            capability_labels=capability_labels,
            generations=args.iterations,
            out_dir=str(store / "evolution"),
            workers=args.workers,
            extract_workers=args.extract_workers,
            judge_workers=args.judge_workers,
        )
        artifact.update(
            method=PrisMemManager.name,
            benchmark=args.dataset,
            length=args.length,
            llm_name=args.llm_name,
            embedding_model=embedder.model,
            evolution_token_usage=sum(llm.take_usage()["total_tokens"] for llm in backends),
        )
        write_json(store / "artifact.json", artifact, indent=2)
        print(f"Evolution complete; artifact: {store}", flush=True)


def evaluate_group(
    group: list[DataSample],
    args: argparse.Namespace,
    benchmark: BenchmarkAdapter,
    save_progress: Callable[[Prediction, int, int], None],
) -> list[DataSample]:
    try:
        llm = build_llm(args.llm_name)
        manager = PrisMemManager(llm, extract_workers=args.extract_workers)
        manager.add(group[0].history)
        memory_add_tokens = llm.take_usage()["total_tokens"]
    except LLMBackendError as error:
        print(f"Deferred add for {group[0].group_id}: {error}", flush=True)
        return list(group)

    failed_samples = []
    for sample in group:
        try:
            retrieved = manager.retrieve(sample.question)
            prompt = manager.construct_prompt(sample.query, retrieved)
            output = llm(prompt)
            qa_tokens = llm.take_usage()["total_tokens"]

            prediction = Prediction(sample=sample, output=output, answer_prompt=prompt)
            benchmark.judge([prediction], workers=args.judge_workers)
        except LLMBackendError as error:
            llm.take_usage()
            print(f"Deferred {sample.id}: {error}", flush=True)
            failed_samples.append(sample)
            continue

        save_progress(prediction, memory_add_tokens, qa_tokens)

    return failed_samples


def evaluate(args: argparse.Namespace, benchmark: BenchmarkAdapter) -> dict:
    evolution_metadata = json.loads(args.program.read_text(encoding="utf-8"))
    if evolution_metadata.get("method") != PrisMemManager.name:
        raise ValueError(f"Expected a PrisMem artifact: {args.program}")

    evolution_metadata.pop("evolution_token_usage", None)

    output_path = args.store_dir / args.mode / args.dataset / "result.json"

    expected_resolved = args.store_dir.resolve() / output_path.relative_to(args.store_dir)
    if output_path.resolve() != expected_resolved or (output_path.parent / "stdout.log").is_symlink():
        raise ValueError(f"Refusing redirected evaluation output: {output_path}")

    samples = benchmark.load()
    if args.data_split == "test":
        _, samples = split_evolution_samples(samples, args.dataset)

    number = artifact_capability_number(evolution_metadata)
    capabilities = CAPABILITY_SETS[number]
    capability_by_id = evaluation_capabilities(samples, args.dataset, number)

    evaluation_metadata = {
        "benchmark": args.dataset,
        "length": args.length,
        "data_split": args.data_split,
        "method": PrisMemManager.name,
    }
    run_identity = {
        **evaluation_metadata,
        "llm_name": args.llm_name,
        "judge_llm_name": args.llm_name,
    }
    samples_by_id = {sample.id: sample for sample in samples}
    group_sizes = Counter(sample.group_id for sample in samples)

    # Track integer fractions of a token so each history's add cost divides evenly across its group.
    units_per_token = math.lcm(*set(group_sizes.values()))
    predictions: dict[str, Prediction] = {}
    token_units = 0

    if not args.force_rerun and output_path.exists():
        snapshot = json.loads(output_path.read_text(encoding="utf-8"))
        previous = snapshot["result"]["evolution"]
        identity_mismatch = (
            snapshot["run_identity"] != run_identity
            or previous["variant"] != evolution_metadata["variant"]
            or artifact_capability_number(previous) != number
        )
        if identity_mismatch:
            raise ValueError(
                "Stored evaluation belongs to a different model, dataset or program; use --force-rerun"
            )

        for stored in snapshot["predictions"]:
            sample_id = stored["id"]
            if sample_id not in samples_by_id or sample_id in predictions:
                raise ValueError(f"Unknown or duplicate stored prediction: {sample_id}")
            predictions[sample_id] = Prediction(
                sample=samples_by_id[sample_id],
                output=stored["output"],
                score=stored["score"],
                answer_prompt=stored.get("answer_prompt"),
            )

        if len(predictions) == len(samples):
            print(f"All {len(samples)} questions already complete; {output_path}")
            return snapshot["result"]

        saved_avg_tokens = snapshot["result"]["avg_token_usage"]
        token_units = round(saved_avg_tokens * len(predictions) * units_per_token)

    pending_samples = [sample for sample in samples if sample.id not in predictions]
    if predictions:
        print(
            f"Resuming: {len(predictions)} complete questions, {len(pending_samples)} remaining.",
            flush=True,
        )

    write_lock = threading.Lock()
    result = {}

    def save_progress(
        prediction: Prediction | None = None,
        memory_add_tokens: int = 0,
        qa_tokens: int = 0,
    ) -> None:
        nonlocal token_units, result
        with write_lock:
            if prediction is not None:
                predictions[prediction.id] = prediction
                group_size = group_sizes[prediction.sample.group_id]
                add_share = memory_add_tokens * (units_per_token // group_size)
                token_units += qa_tokens * units_per_token + add_share

            ordered = sorted(predictions.values(), key=lambda p: p.id)
            scores_by_capability = {name: [] for name in capabilities}
            for pred in ordered:
                scores_by_capability[capability_by_id[pred.id]].append(pred.score)

            total = len(ordered)
            by_capability = {}
            for name, values in scores_by_capability.items():
                by_capability[name] = {
                    "score": sum(values) / len(values) if values else None,
                    "total": len(values),
                }

            result = {
                **evaluation_metadata,
                "score": sum(p.score for p in ordered) / total if total else 0.0,
                "evolution": evolution_metadata,
                "total": total,
                "by_capability": by_capability,
                "avg_token_usage": token_units / (total * units_per_token) if total else 0.0,
            }

            serialized_predictions = []
            for pred in ordered:
                entry = {
                    "id": pred.id,
                    "output": pred.output,
                    "answer": pred.answer,
                    "score": pred.score,
                }
                if pred.answer_prompt is not None:
                    entry["answer_prompt"] = pred.answer_prompt
                serialized_predictions.append(entry)

            payload = {
                "run_identity": run_identity,
                "result": result,
                "predictions": serialized_predictions,
            }
            write_json(output_path, payload, indent=2)

    with stage_output(output_path.parent, append_log=bool(predictions)):
        configure_capabilities(number)
        if args.mode == "test" and args.dataset != "ama":
            program.OUT_CHAR_BUDGET = program.TEST_OUT_CHAR_BUDGET
        else:
            program.OUT_CHAR_BUDGET = program.EVOLUTION_OUT_CHAR_BUDGET

        load_patch(evolution_metadata["variant"])
        benchmark.judge_llm = build_llm(args.llm_name)
        save_progress()

        if pending_samples:
            evaluate_pending_groups(args, benchmark, pending_samples, save_progress)
        return result


def evaluate_pending_groups(
    args: argparse.Namespace,
    benchmark: BenchmarkAdapter,
    pending_samples: list[DataSample],
    save_progress: Callable[[Prediction, int, int], None],
) -> None:
    for round_number in range(1, MAX_EVAL_ROUNDS + 1):
        groups: dict[str, list[DataSample]] = {}
        for sample in pending_samples:
            groups.setdefault(sample.group_id, []).append(sample)

        failed_samples = []
        desc = f"{PrisMemManager.name} {round_number}/{MAX_EVAL_ROUNDS}"
        with tqdm(total=len(pending_samples), desc=desc) as progress:
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                futures = {
                    executor.submit(evaluate_group, group, args, benchmark, save_progress): len(group)
                    for group in groups.values()
                }
                try:
                    for future in as_completed(futures):
                        failed_samples.extend(future.result())
                        progress.update(futures[future])
                except BaseException:
                    for future in futures:
                        future.cancel()
                    raise

        if not failed_samples:
            return

        pending_samples = sorted(failed_samples, key=lambda sample: sample.id)
        print(f"Round {round_number}: {len(pending_samples)} questions deferred.", flush=True)

    raise LLMBackendError(
        f"Failed after {MAX_EVAL_ROUNDS} rounds: {[sample.id for sample in pending_samples]}"
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.skip_validation:
        print("Skipping validation: AMA-bench uses its held-out trajectories for test only.")
        return

    if args.dataset == "beam":
        args.length = "1M" if args.mode == "test" else "100K"
        benchmark = BeamAdapter(chat_size=args.length)
    elif args.dataset == "longmemeval":
        args.length = "m" if args.mode == "test" else "s"
        benchmark = LongMemEvalAdapter(variant=args.length)
    else:
        args.length = "default"
        benchmark = AMAAdapter()

    if args.mode == "train":
        train(args, benchmark)
    else:
        result = evaluate(args, benchmark)
        print(f"Completed {result['total']} questions; score={result['score']:.4f}")


if __name__ == "__main__":
    main()
