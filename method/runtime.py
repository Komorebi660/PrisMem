"""Run memory programs on histories and queries, reusing compatible traces."""
from __future__ import annotations

import copy
import hashlib
import os
import sys
import time
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from threading import Lock, RLock, current_thread
from typing import Any
import numpy as np
import requests

from common import TokenBatcher, generate_json, group_turns, json_text, parallel_map, turn_text
from model import LLMBackendError

from . import program as programs
from .program import SEED_SOURCE, CompiledProgram, Variant, compile_program, error_stage, typed_payload


MIN_SEG_CHARS = 2400
MAX_SEG_CHARS = 16000
DRIFT_BELOW = 0.65
GROUP_TIMEOUT = 1200


class EmbeddingClient:
    """Batched client for the vLLM /v1/embeddings endpoint."""

    def __init__(
        self,
        base_url: str = os.getenv("EMB_BASE_URL", "http://127.0.0.1:8001/v1"),
        model: str = os.getenv("EMB_MODEL_NAME", "Qwen/Qwen3-Embedding-8B"),
        batch_size: int = 64,
        *,
        max_workers: int,
    ):
        self.url = base_url.rstrip("/") + "/embeddings"
        self.model = model
        self.batch_size = batch_size
        self.max_workers = max_workers
        self._dim: int | None = None
        self._cache: dict[str, np.ndarray] = {}
        self._lock = Lock()

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return an (N, dim) float32 array of L2-normalized embeddings."""
        if not texts:
            with self._lock:
                dim = self._dim or 0
            return np.zeros((0, dim), dtype=np.float32)

        ordered_embeddings: list[np.ndarray | None] = [None] * len(texts)
        uncached_indices = []
        uncached_texts = []
        keys = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts]

        with self._lock:
            for index, key in enumerate(keys):
                cached = self._cache.get(key)
                if cached is not None:
                    ordered_embeddings[index] = cached
                else:
                    uncached_indices.append(index)
                    uncached_texts.append(texts[index])

        chunks = [
            uncached_texts[start:start + self.batch_size]
            for start in range(0, len(uncached_texts), self.batch_size)
        ]
        batches = parallel_map(self._request_embeddings, chunks, max_workers=self.max_workers)

        with self._lock:
            for start, embeddings in zip(range(0, len(uncached_texts), self.batch_size), batches):
                for offset, embedding in enumerate(embeddings):
                    index = uncached_indices[start + offset]
                    ordered_embeddings[index] = embedding
                    self._cache[keys[index]] = embedding

        return np.vstack(ordered_embeddings)  # type: ignore[arg-type]

    def _request_embeddings(self, texts: list[str]) -> np.ndarray:
        payload = {"model": self.model, "input": [t[:30000] for t in texts]}
        last_err: Exception | None = None

        for attempt in range(3):
            try:
                resp = requests.post(self.url, json=payload, timeout=300)
                resp.raise_for_status()
                # Sort by response index to guarantee alignment with input texts.
                data = sorted(resp.json()["data"], key=lambda item: item["index"])
                embeddings = np.asarray([item["embedding"] for item in data], dtype=np.float32)

                with self._lock:
                    if self._dim is None:
                        self._dim = embeddings.shape[1]

                norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                return embeddings / norms
            except (requests.RequestException, KeyError, ValueError, TypeError, IndexError) as exc:
                last_err = exc
                time.sleep(5 * (attempt + 1))

        raise LLMBackendError(f"Embedding request failed after retries: {last_err}")


class TaskBudget:
    """Count wall time while a worker executes candidate non-LLM code."""

    current = ContextVar("prismem_task_budget", default=None)
    # Serialize sys.settrace installation across worker threads.
    _trace_lock = Lock()

    def __init__(self):
        self.elapsed = 0.0
        self.updated = time.monotonic()
        self.active = 0
        self.lock = RLock()
        self.error: Exception | None = None

    def _advance(self, change: int) -> float:
        with self.lock:
            now = time.monotonic()
            if self.active:
                self.elapsed += now - self.updated
            self.updated = now
            self.active += change
            return self.elapsed

    def check(self) -> None:
        with self.lock:
            if self.error is not None:
                raise self.error
            if self._advance(0) > GROUP_TIMEOUT:
                raise TimeoutError(
                    f"the implementation exceeded {GROUP_TIMEOUT // 60} minutes on one task"
                )

    def run(self, fn, *args):
        self.check()
        token = self.current.set(self)
        previous_trace = sys.gettrace()
        checks = 0
        internal = {id(method.__func__.__code__) for method in (self.check, self._advance, self.run)}
        internal.add(id(type(self).paused.__func__.__wrapped__.__code__))

        def interrupt(frame, event, arg):
            nonlocal checks
            checks += 1
            if (checks & 1023) == 0 and self.current.get() is self:
                self.check()
            return interrupt

        def calls(frame, event, arg):
            return None if id(frame.f_code) in internal else interrupt

        self._advance(1)
        try:
            with self._trace_lock:
                sys.settrace(calls)
            result = fn(*args)
            self.check()
            return result
        except Exception as error:
            with self.lock:
                self.error = self.error or error
            raise
        finally:
            try:
                with self._trace_lock:
                    sys.settrace(previous_trace)
            finally:
                self._advance(-1)
                self.current.reset(token)

    @classmethod
    @contextmanager
    def paused(cls):
        budget = cls.current.get()
        if budget is None:
            yield
            return

        budget.check()
        previous_trace = sys.gettrace()
        with cls._trace_lock:
            sys.settrace(None)
        token = cls.current.set(None)
        budget._advance(-1)

        try:
            yield
        except Exception as error:
            with budget.lock:
                budget.error = budget.error or error
            raise
        finally:
            budget._advance(1)
            cls.current.reset(token)
            with cls._trace_lock:
                sys.settrace(previous_trace)


class Backend:
    """LLM and embedding interface exposed to evolved memory programs."""

    def __init__(self, llm, embedder: EmbeddingClient):
        self.llm = llm
        self.embedder = embedder

    def check_time_budget(self) -> None:
        budget = TaskBudget.current.get()
        if budget is not None:
            budget.check()

    def ask(
        self,
        prompt: str,
        system_prompt: str | None = None,
        json_object: bool = False,
    ) -> str:
        self.check_time_budget()
        with TaskBudget.paused():
            return self.llm.run(prompt, system_prompt=system_prompt, json_object=json_object)

    def embed(self, texts: list[str]) -> np.ndarray:
        self.check_time_budget()
        return self.embedder.encode(texts)


def build_segments(history: list[list[dict]], embedder: EmbeddingClient) -> list[dict]:
    """Split sessions at semantic drift, the character cap, and session boundaries."""
    segments = []
    for session_index, session in enumerate(history):
        if session and session[0].get("time"):
            date = f"{session[0]['time']:%Y-%m-%d}"
        else:
            date = "unknown date"

        turns = group_turns(session)
        texts = [turn_text(block) for block in turns]
        vectors = embedder.encode(texts)

        segment_texts: list[str] = []
        messages: list[dict] = []
        segment_chars = 0
        centroid = None

        for block, text, vector in zip(turns, texts, vectors):
            drifted = (
                centroid is not None
                and float(vector @ centroid) < DRIFT_BELOW
                and segment_chars >= MIN_SEG_CHARS
            )
            if segment_texts and (drifted or segment_chars + len(text) > MAX_SEG_CHARS):
                segments.append({
                    "text": "\n\n".join(segment_texts),
                    "messages": messages,
                    "session": session_index,
                    "date": date,
                })
                segment_texts = []
                messages = []
                segment_chars = 0
                centroid = None

            segment_texts.append(text)
            for message in block:
                messages.append({"role": message["role"], "content": message["content"]})
            segment_chars += len(text)

            if centroid is None:
                total = vector
            else:
                total = centroid * (len(segment_texts) - 1) + vector
            norm = float(np.linalg.norm(total)) or 1.0
            centroid = total / norm

        if segment_texts:
            segments.append({
                "text": "\n\n".join(segment_texts),
                "messages": messages,
                "session": session_index,
                "date": date,
            })

    for segment in segments:
        segment["raw_text"] = f"[SESSION {segment['session'] + 1} | {segment['date']}]\n{segment['text']}"
    return segments


def _extract_segment(program: CompiledProgram, segment: dict, backend: Backend) -> list[dict]:
    texts = TokenBatcher(backend.llm.llm_name).batch_segment(segment)

    def validate(payload):
        units = payload.get("memory_units") if isinstance(payload, dict) else None
        if not isinstance(units, list) or (len(texts) == 1 and len(units) < 2):
            raise ValueError('"memory_units" must be a list containing several objects')
        validated = [
            typed_payload(
                program.memory_unit_cls,
                program.memory_unit_fields,
                unit,
                f"memory_units[{position}]",
            )
            for position, unit in enumerate(units)
        ]
        return {"memory_units": validated}

    # Keep source segments intact for evidence matching; split only LLM requests.
    ask = partial(backend.ask, json_object=True)
    units = []
    for text in texts:
        prompt = (
            f"{program.extraction_instruction}\n\n"
            f"Text: {text}\n\n"
            "Each MemoryUnit must conform to this schema:\n"
            f"{program.memory_unit_schema}\n\n"
            "Output ONLY one valid JSON object with a \"memory_units\" field containing a list of "
            "several MemoryUnit objects matching the schema. For example: {\"memory_units\": [...]}. "
            "No explanation."
        )
        payload, error = generate_json(ask, prompt, validate)
        if payload is None:
            print(f"[memory/extract] Discarding segment after three failed attempts: {error}", flush=True)
            return []
        units.extend(payload["memory_units"])

    if len(units) < 2:
        print("[memory/extract] Discarding segment with fewer than two memory units", flush=True)
        return []
    return units


def _index_session(
    program: CompiledProgram,
    memory,
    session: dict,
    extractions: list[list[dict]],
    backend: Backend,
) -> None:
    with error_stage("extract"):
        units = [
            program.memory_unit_cls(**payload)
            for index in session["segment_indices"]
            for payload in extractions[index]
        ]

    with error_stage("index"):
        backend.check_time_budget()
        result = memory.index(units, session["raw_text"])
        backend.check_time_budget()
        if result is not None:
            raise TypeError("Memory.index must return None")


def extract_and_index_memory(
    program: CompiledProgram,
    memory,
    segments: list[dict],
    backend: Backend,
    *,
    workers: int,
) -> dict:
    """Extract units per segment, then incrementally index each source session."""
    worker = current_thread().name.rsplit("_", 1)[-1]
    completed = 0
    progress_lock = Lock()
    budget = TaskBudget.current.get()
    print(f"[memory/extract] worker={worker} completed_segments=0/{len(segments)}", flush=True)

    def extract(segment):
        nonlocal completed
        if budget is not None:
            result = budget.run(_extract_segment, program, segment, backend)
        else:
            result = _extract_segment(program, segment, backend)

        with progress_lock:
            completed += 1
            if completed == 1 or completed % 25 == 0 or completed == len(segments):
                print(
                    f"[memory/extract] worker={worker} completed_segments={completed}/{len(segments)}",
                    flush=True,
                )
        return result

    with error_stage("extract"), TaskBudget.paused():
        extractions = parallel_map(extract, segments, max_workers=workers)

    by_session: dict[int, list[int]] = {}
    for index, segment in enumerate(segments):
        by_session.setdefault(segment["session"], []).append(index)

    print(f"[memory/index] worker={worker} sessions_to_index={len(by_session)}", flush=True)
    sessions = []
    for session_id, indices in by_session.items():
        date = segments[indices[0]]["date"]
        body = "\n\n".join(segments[index]["text"] for index in indices)
        raw_text = f"[SESSION {session_id + 1} | {date}]\n{body}"
        session = {"session": session_id, "raw_text": raw_text, "segment_indices": indices}
        _index_session(program, memory, session, extractions, backend)
        sessions.append(session)

    return {
        "segments": segments,
        "sessions": sessions,
        "extractions": extractions,
        "questions": {},
    }


_ACTIVE: Variant | None = None


def load_patch(source: str) -> None:
    """Validate and install a memory program for benchmark evaluation."""
    global _ACTIVE
    compile_program(source)
    _ACTIVE = Variant(source)


class PrisMemManager:
    name = "prismem"

    def __init__(
        self,
        llm,
        embedder: EmbeddingClient | None = None,
        variant: Variant | None = None,
        *,
        extract_workers: int,
    ):
        self.extract_workers = extract_workers
        self.backend = Backend(llm, embedder or EmbeddingClient(max_workers=extract_workers))
        self.variant = variant or _ACTIVE or Variant(SEED_SOURCE)
        self.program = compile_program(self.variant.source)
        with error_stage("init"):
            self.memory = self.program.memory_cls(self.backend)
        self.trace: dict[str, Any] = {}

    def copy_for_variant(self, variant: Variant) -> PrisMemManager:
        recompute_from = variant.reuse_stage(self.variant)
        if recompute_from in ("extraction", "index"):
            manager = PrisMemManager(
                self.backend.llm,
                self.backend.embedder,
                variant,
                extract_workers=self.extract_workers,
            )
            if recompute_from == "extraction":
                manager.trace = extract_and_index_memory(
                    manager.program,
                    manager.memory,
                    self.trace["segments"],
                    manager.backend,
                    workers=self.extract_workers,
                )
            else:
                manager.trace = copy.deepcopy({**self.trace, "questions": {}})
                for session in manager.trace["sessions"]:
                    _index_session(
                        manager.program,
                        manager.memory,
                        session,
                        manager.trace["extractions"],
                        manager.backend,
                    )
            return manager

        # Reuse indexed memory state directly without re-running Memory.__init__.
        manager = object.__new__(PrisMemManager)
        manager.extract_workers = self.extract_workers
        manager.backend = Backend(self.backend.llm, self.backend.embedder)
        manager.variant = variant
        manager.program = compile_program(variant.source)

        copy_memo = {
            id(self.backend): manager.backend,
            id(self.backend.llm): manager.backend.llm,
            id(self.backend.embedder): manager.backend.embedder,
            id(self.program.memory_unit_cls): manager.program.memory_unit_cls,
        }
        trace = {**self.trace, "questions": {}} if recompute_from == "query" else self.trace
        manager.memory, manager.trace = copy.deepcopy((self.memory, trace), copy_memo)
        manager.memory.__class__ = manager.program.memory_cls

        if recompute_from == "answer":
            for question in manager.trace["questions"].values():
                for key in ("answer_prompt", "prediction_answer", "accuracy"):
                    question.pop(key, None)

        return manager

    def add(self, history: list[list[dict]]) -> None:
        segments = build_segments(history, self.backend.embedder)
        self.trace = extract_and_index_memory(
            self.program, self.memory, segments, self.backend, workers=self.extract_workers,
        )

    def retrieve_with_trace(self, question: str) -> dict[str, str]:
        program = self.program
        prompt = (
            f"{program.query_instruction}\n\n"
            f"Question: {question}\n\n"
            "The query must be a JSON object matching this schema:\n"
            f"{program.query_schema}\n\n"
            "Respond with the JSON only."
        )
        with error_stage("query_plan"):
            payload, error = generate_json(
                partial(self.backend.ask, json_object=True), prompt,
                lambda payload: typed_payload(program.query_cls, program.query_fields, payload, "Query"),
            )
            if payload is None:
                print(f"[memory/query] No valid query after three attempts: {error}", flush=True)
                return {"query_plan": "", "retrieved": ""}
            query_plan = json_text(payload)
            query = program.query_cls(**payload)
        with error_stage("retrieve"):
            self.backend.check_time_budget()
            retrieved = self.memory.retrieve(query)
            self.backend.check_time_budget()
            if not isinstance(retrieved, str):
                raise TypeError("Memory.retrieve must return str")
            if len(retrieved) > programs.OUT_CHAR_BUDGET:
                raise ValueError(
                    f"Memory.retrieve returned {len(retrieved)} characters, above {programs.OUT_CHAR_BUDGET}"
                )
        return {"query_plan": query_plan, "retrieved": retrieved}

    def retrieve(self, question: str) -> str:
        return self.retrieve_with_trace(question)["retrieved"]

    def construct_prompt(self, query: str, retrieved: str) -> str:
        memory = retrieved.strip() or "No relevant memory was retrieved."
        return (
            f"<retrieved_memory>\n{memory}\n</retrieved_memory>\n\n"
            f"{self.program.answer_instruction}\n\n"
            f"Question: {query}\n\n"
            "Response: "
        )
