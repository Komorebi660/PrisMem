"""Memory program compilation, validation, and revision tracking."""
from __future__ import annotations

import ast
import copy
import dataclasses
import difflib
import hashlib
import inspect
import io
import json
import linecache
import math
import os
import re
import subprocess
import sys
import time
import tokenize
import traceback
import types
import typing
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any
import numpy as np


EVOLUTION_OUT_CHAR_BUDGET = 8000
TEST_OUT_CHAR_BUDGET = 16000
OUT_CHAR_BUDGET = EVOLUTION_OUT_CHAR_BUDGET
COMPONENTS = (
    "memory_unit_schema",
    "query_schema",
    "extraction_instruction",
    "query_instruction",
    "answer_instruction",
    "init",
    "index",
    "retrieve",
    "helpers",
)


@dataclass(frozen=True)
class SchemaField:
    name: str
    kind: str
    optional: bool
    default_text: str | None
    description: str


@dataclass(frozen=True)
class CompiledProgram:
    memory_unit_cls: type
    query_cls: type
    memory_cls: type
    memory_unit_fields: tuple[SchemaField, ...]
    query_fields: tuple[SchemaField, ...]
    memory_unit_schema: str
    query_schema: str
    extraction_instruction: str
    query_instruction: str
    answer_instruction: str


_ALLOWED_IMPORTS = frozenset(
    ("json", "re", "math", "hashlib", "collections", "dataclasses",
     "typing", "datetime", "textwrap", "numpy")
)
_INSTRUCTIONS = {
    "extraction_instruction": "MemoryExtractionInstruction",
    "query_instruction": "QueryPlanningInstruction",
    "answer_instruction": "AnswerInstruction",
}


def _schema_fields(cls: type, namespace: dict[str, Any]) -> tuple[SchemaField, ...]:
    try:
        hints = typing.get_type_hints(cls, globalns=namespace, localns=namespace)
    except Exception as error:
        raise ValueError(f"{cls.__name__} has invalid field annotations: {error}") from error

    specs = []
    for item in dataclasses.fields(cls):
        if item.name not in hints:
            raise ValueError(f"{cls.__name__}.{item.name} must have a type annotation")

        annotation = hints[item.name]
        optional = False
        origin = typing.get_origin(annotation)
        arguments = typing.get_args(annotation)

        if origin is typing.Union or origin is types.UnionType:
            remaining = tuple(argument for argument in arguments if argument is not type(None))
            if len(remaining) != 1 or len(remaining) == len(arguments):
                raise ValueError(f"{cls.__name__}.{item.name} has an unsupported union type")
            annotation = remaining[0]
            optional = True
            origin = typing.get_origin(annotation)
            arguments = typing.get_args(annotation)

        if annotation in (str, int, float, bool):
            kind = annotation.__name__
        elif origin is list and arguments == (str,):
            kind = "list[str]"
        else:
            raise ValueError(
                f"{cls.__name__}.{item.name} must use str, int, float, bool, list[str], "
                "or an Optional form"
            )

        if item.default is not dataclasses.MISSING:
            default_text = repr(item.default)
        elif item.default_factory is not dataclasses.MISSING:
            default_text = "<factory>"
        else:
            default_text = None

        description = item.metadata.get("description", "")
        specs.append(
            SchemaField(
                item.name,
                kind,
                optional,
                default_text,
                str(description) if description else "",
            )
        )

    if not specs:
        raise ValueError(f"{cls.__name__} must define at least one field")
    return tuple(specs)


def _render_schema(cls: type, fields: tuple[SchemaField, ...]) -> str:
    examples = {"str": '"..."', "int": "0", "float": "0.0", "bool": "true", "list[str]": "[]"}
    lines = [f"// {cls.__name__}", "{"]
    for position, item in enumerate(fields):
        type_name = f"Optional[{item.kind}]" if item.optional else item.kind
        details = [type_name]
        if item.default_text == "<factory>":
            details.append("optional")
        elif item.default_text is not None:
            details.append(f"default: {item.default_text}")
        if item.description:
            details.append(item.description)
        comma = "," if position + 1 < len(fields) else ""
        lines.append(
            f'  "{item.name}": {examples[item.kind]}{comma}  // {", ".join(details)}'
        )
    lines.append("}")
    return "\n".join(lines)


def _validate_payload(
    payload: Any, fields: tuple[SchemaField, ...], label: str
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object")
    validated = {}
    for item in fields:
        if item.name not in payload:
            if item.default_text is None:
                raise ValueError(f"{label} is missing required field {item.name!r}")
            continue
        value = payload[item.name]
        if value is None and item.optional:
            validated[item.name] = None
            continue
        valid = {
            "str": type(value) is str,
            "int": type(value) is int,
            "float": type(value) in (int, float),
            "bool": type(value) is bool,
            "list[str]": isinstance(value, list) and all(type(part) is str for part in value),
        }[item.kind]
        if not valid:
            raise ValueError(f"{label}.{item.name} must be {item.kind}")
        if item.kind == "float" and not math.isfinite(float(value)):
            raise ValueError(f"{label}.{item.name} must be finite")
        validated[item.name] = float(value) if item.kind == "float" else value
    return validated


def typed_payload(
    cls: type,
    fields: tuple[SchemaField, ...],
    payload: Any,
    label: str,
) -> dict[str, Any]:
    validated = _validate_payload(payload, fields, label)
    if len(validated) == len(fields) and not hasattr(cls, "__post_init__"):
        return validated
    instance = cls(**validated)
    complete = {item.name: getattr(instance, item.name) for item in fields}
    return _validate_payload(complete, fields, label)


def _validate_method_signature(
    memory_cls: type,
    namespace: dict[str, Any],
    name: str,
    parameters: tuple[str, ...],
) -> dict[str, Any]:
    method = memory_cls.__dict__.get(name)
    if not inspect.isfunction(method) or inspect.iscoroutinefunction(method):
        raise ValueError(f"Memory.{name} must be a synchronous instance method")
    signature = inspect.signature(method)
    actual = tuple(signature.parameters)
    if actual != parameters or any(
        parameter.kind not in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        for parameter in signature.parameters.values()
    ):
        raise ValueError(f"Memory.{name} must have parameters {', '.join(parameters)}")
    try:
        hints = typing.get_type_hints(method, globalns=namespace, localns=namespace)
    except Exception as error:
        raise ValueError(f"Memory.{name} has invalid annotations: {error}") from error
    return hints


def compile_program(source: str) -> CompiledProgram:
    if not isinstance(source, str) or not source.strip():
        raise TypeError("memory program source must be a non-empty string")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            disallowed = [alias.name for alias in node.names if alias.name not in _ALLOWED_IMPORTS]
            if disallowed:
                raise ValueError(f"import {disallowed[0]} is not allowed")
        elif isinstance(node, ast.ImportFrom):
            if node.level or node.module not in _ALLOWED_IMPORTS:
                raise ValueError(f"import from {node.module or '.'} is not allowed")
    lowered = source.lower()
    leaked = next(
        (word for word in ("golden", "case[", "sample.", "source_ids", "source_chat_ids")
         if word in lowered),
        None,
    )
    if leaked:
        raise ValueError(f"memory code refers to forbidden evaluation-side text {leaked!r}")

    namespace: dict[str, Any] = {
        "OUT_CHAR_BUDGET": OUT_CHAR_BUDGET,
        "__name__": "prismem_variant",
    }
    name = f"<variant:{hash(source) & 0xffffffff:08x}>"
    linecache.cache[name] = (len(source), None, source.splitlines(True), name)
    exec(compile(tree, name, "exec", dont_inherit=True), namespace)

    classes = {}
    for class_name in ("MemoryUnit", "Query", "Memory"):
        cls = namespace.get(class_name)
        if not inspect.isclass(cls):
            raise ValueError(f"memory program must define class {class_name}")
        classes[class_name] = cls
    for class_name in ("MemoryUnit", "Query"):
        if not dataclasses.is_dataclass(classes[class_name]):
            raise ValueError(f"{class_name} must be a dataclass")
    instructions = {}
    for key, constant in _INSTRUCTIONS.items():
        value = namespace.get(constant)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{constant} must be a non-empty string")
        instructions[key] = value

    memory_cls = classes["Memory"]
    _validate_method_signature(memory_cls, namespace, "__init__", ("self", "backend"))
    index_hints = _validate_method_signature(
        memory_cls, namespace, "index", ("self", "units", "raw_text")
    )
    retrieve_hints = _validate_method_signature(
        memory_cls, namespace, "retrieve", ("self", "query")
    )
    unit_annotation = index_hints.get("units")
    if (typing.get_origin(unit_annotation) is not list
            or typing.get_args(unit_annotation) != (classes["MemoryUnit"],)
            or index_hints.get("raw_text") is not str
            or index_hints.get("return") is not type(None)):
        raise ValueError(
            "Memory.index must be annotated as "
            "index(self, units: list[MemoryUnit], raw_text: str) -> None"
        )
    if (retrieve_hints.get("query") is not classes["Query"]
            or retrieve_hints.get("return") is not str):
        raise ValueError(
            "Memory.retrieve must be annotated as retrieve(self, query: Query) -> str"
        )

    memory_unit_fields = _schema_fields(classes["MemoryUnit"], namespace)
    query_fields = _schema_fields(classes["Query"], namespace)
    return CompiledProgram(
        classes["MemoryUnit"],
        classes["Query"],
        memory_cls,
        memory_unit_fields,
        query_fields,
        _render_schema(classes["MemoryUnit"], memory_unit_fields),
        _render_schema(classes["Query"], query_fields),
        instructions["extraction_instruction"],
        instructions["query_instruction"],
        instructions["answer_instruction"],
    )


def _smoke_payload(fields: tuple[SchemaField, ...]) -> dict[str, Any]:
    examples = {"str": "smoke test", "int": 1, "float": 1.0, "bool": False,
                "list[str]": ["smoke test"]}
    return {
        item.name: copy.deepcopy(examples[item.kind])
        for item in fields if item.default_text is None
    }


def smoke_program(program: CompiledProgram) -> None:
    class SmokeBackend:
        def ask(self, prompt, system_prompt=None, json_object=False):
            return "{}"

        def embed(self, texts):
            return np.ones((len(texts), 1), dtype=np.float32)

    memory = program.memory_cls(SmokeBackend())
    payload = typed_payload(
        program.memory_unit_cls,
        program.memory_unit_fields,
        _smoke_payload(program.memory_unit_fields),
        "MemoryUnit",
    )
    units = [program.memory_unit_cls(**copy.deepcopy(payload)) for _ in range(2)]
    for indexed_units, raw_text in (
        (units, "[SESSION 1 | 2026-01-01]\nsmoke test raw text"),
        ([], "[SESSION 2 | 2026-01-02]\nempty smoke test session"),
    ):
        if memory.index(indexed_units, raw_text) is not None:
            raise ValueError("Memory.index must return None")
    query_payload = typed_payload(
        program.query_cls,
        program.query_fields,
        _smoke_payload(program.query_fields),
        "Query",
    )
    query = program.query_cls(**query_payload)
    retrieved = memory.retrieve(query)
    if not isinstance(retrieved, str):
        raise ValueError("Memory.retrieve must return str")
    if len(retrieved) > OUT_CHAR_BUDGET:
        raise ValueError(f"Memory.retrieve returned {len(retrieved)} characters")


_COMPLEXITY_ERROR = (
    "The local complexity check took too long. Please optimize runtime efficiency."
)


def _check_resource_limits(program: CompiledProgram) -> None:
    unit_count = 1707
    batch_count = 108
    dimension = 4096
    max_calls = 256
    max_texts = 2 * unit_count + 256

    class LocalBackend:
        def __init__(self):
            self.calls = 0
            self.texts = 0
            self.vectors = {}

        def check(self):
            if self.calls > max_calls or self.texts > max_texts:
                raise TimeoutError(_COMPLEXITY_ERROR)

        def ask(self, prompt, system_prompt=None, json_object=False):
            self.calls += 1
            self.check()
            return "{}"

        def embed(self, texts):
            texts = list(texts)
            self.calls += 1
            self.texts += len(texts)
            self.check()

            rows = []
            for text in texts:
                key = str(text)
                vector = self.vectors.get(key)
                if vector is None:
                    digest = hashlib.sha256(key.encode()).digest()
                    vector = np.zeros(dimension, dtype=np.float32)
                    vector[0] = 0.8
                    positions = set()
                    for offset in range(0, 16, 4):
                        raw_index = int.from_bytes(digest[offset:offset + 4], "little")
                        position = 1 + raw_index % (dimension - 1)
                        while position in positions:
                            position = 1 + position % (dimension - 1)
                        positions.add(position)
                        vector[position] = 0.3
                    self.vectors[key] = vector
                rows.append(vector)

            if not rows:
                return np.empty((0, dimension), dtype=np.float32)
            return np.stack(rows)

    def make_payload(fields, number, prefix):
        values = {}
        for position, item in enumerate(fields):
            text = f"{prefix} {number} {item.name}"
            if position == 0:
                text += " " + "x" * 180
            values[item.name] = {
                "str": text,
                "int": number % 7,
                "float": (number % 7) / 7,
                "bool": bool(number % 2),
                "list[str]": [text, f"{prefix} alternate {number}"],
            }[item.kind]
        return values

    backend = LocalBackend()
    units = [
        program.memory_unit_cls(**make_payload(program.memory_unit_fields, number, "unit"))
        for number in range(unit_count)
    ]
    queries = [
        program.query_cls(**make_payload(program.query_fields, number, "query"))
        for number in (1, 2)
    ]
    raw_texts = [
        f"[SESSION {number + 1} | 2026-01-01]\n" + "raw context " * 80
        for number in range(batch_count)
    ]

    started = time.process_time()
    memory = program.memory_cls(backend)

    def check():
        backend.check()
        if time.process_time() - started > 5:
            raise TimeoutError(_COMPLEXITY_ERROR)

    for number, raw_text in enumerate(raw_texts):
        start = number * unit_count // batch_count
        stop = (number + 1) * unit_count // batch_count
        if memory.index(units[start:stop], raw_text) is not None:
            raise ValueError("Memory.index must return None")
        check()

    for query in queries:
        retrieved = memory.retrieve(query)
        if not isinstance(retrieved, str):
            raise ValueError("Memory.retrieve must return str")
        if len(retrieved) > OUT_CHAR_BUDGET:
            raise ValueError(f"Memory.retrieve returned {len(retrieved)} characters")
        check()


@contextmanager
def error_stage(stage: str) -> typing.Iterator[None]:
    """Attach the failing stage name to an exception without wrapping it."""
    try:
        yield
    except Exception as error:
        if not hasattr(error, "prismem_stage"):
            setattr(error, "prismem_stage", stage)
        raise


def program_error_feedback(error: Exception, stage: str, *, message: str | None = None) -> str:
    """Format a concise error message showing only frames from the candidate program."""
    stage_by_method = {
        "Memory.__init__": "init",
        "Memory.index": "index",
        "Memory.retrieve": "retrieve",
        "MemoryUnit.__post_init__": "extract",
        "Query.__post_init__": "query_plan",
    }
    locations = []
    for frame, line in traceback.walk_tb(error.__traceback__):
        code = frame.f_code
        if not code.co_filename.startswith("<variant:"):
            continue
        name = code.co_qualname
        if not locations and stage == "validation":
            stage = stage_by_method.get(name, stage)
        source = linecache.getline(code.co_filename, line).strip()
        location = f"{name}, line {line}:"
        if source:
            location += f"\n    {source}"
        if not locations or location != locations[-1]:
            locations.append(location)

    candidate_stages = ("validation", "init", "extract", "index", "query_plan", "retrieve")
    if message is None:
        message = type(error).__name__
        if isinstance(error, SyntaxError):
            message += f": {error.msg}"
        elif locations or stage in candidate_stages or isinstance(error, TimeoutError):
            message = traceback.format_exception_only(error)[0].split("\n", 1)[0]

    if locations:
        return f"[{stage}] Candidate program error:\n" + "\n".join([*locations, message])
    return f"[{stage}] {message}"


def _validate_candidate_source(source: str) -> tuple[str, str]:
    try:
        program = compile_program(source)
        smoke_program(program)
        _check_resource_limits(program)
    except SyntaxError as error:
        lines = source.splitlines()
        error_line = error.lineno or 1
        first_line = max(error_line - 3, 1)
        snippet_lines = []
        for number, text in enumerate(lines[first_line - 1:error_line + 2], first_line):
            marker = ">" if number == error_line else " "
            snippet_lines.append(f"{marker} {number:4d} {text}")
        quoted = "\n".join(snippet_lines)
        problem = f"code does not compile: {error.msg}\n\n{quoted}"
        return problem, f"[compile] {problem}"
    except Exception as error:
        problem = str(error) or type(error).__name__
        return problem, program_error_feedback(error, "validation")
    return "", ""


_GATE_MARKER = "__PRISMEM_GATE_RESULT__"


def check_patch(parent: Variant, variant: Variant, timeout: float = 60) -> tuple[str, str]:
    """Validate a candidate variant in a subprocess and return (reason, agent_feedback)."""
    if parent.source == variant.source:
        problem = "your diff applied but changed nothing"
        return problem, f"[patch] {problem}"

    environment = os.environ.copy()
    for name in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        environment[name] = "1"

    try:
        result = subprocess.run(
            [sys.executable, __file__],
            input=variant.source,
            text=True,
            capture_output=True,
            timeout=timeout,
            env=environment,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return _COMPLEXITY_ERROR, f"[validation] {_COMPLEXITY_ERROR}"
    except OSError as error:
        return f"the local complexity check could not start: {error}", "[validation] The check could not start."

    if result.returncode:
        detail = (result.stderr or result.stdout).strip().splitlines()
        problem = "the local complexity check failed"
        if detail:
            problem += f": {detail[-1]}"
        return problem, "[validation] The local complexity check failed."

    for line in reversed(result.stdout.splitlines()):
        if line.startswith(_GATE_MARKER):
            try:
                result_pair = json.loads(line[len(_GATE_MARKER):])
            except json.JSONDecodeError:
                break
            valid_pair = (
                isinstance(result_pair, list)
                and len(result_pair) == 2
                and all(isinstance(item, str) for item in result_pair)
            )
            if valid_pair:
                problem, feedback = result_pair
                return problem, feedback
            break

    problem = "the local complexity check returned no valid result"
    return problem, f"[validation] {problem}"


SEED_SOURCE = Path(__file__).with_name("initial_seed.py").read_text(encoding="utf-8").strip() + "\n"


def apply_diff(source: str, diff: str) -> str:
    """Apply unified diff hunks by matching quoted context rather than line numbers."""
    hunks: list[list[tuple[str, str]]] = []
    for line in diff.splitlines():
        if line.startswith("@@"):
            hunks.append([])
        elif hunks and not line.startswith(("\\", "```")):
            if line[:1] in ("-", "+", " "):
                hunks[-1].append((line[0], line[1:]))
            else:
                hunks[-1].append((" ", line))

    if not hunks:
        raise ValueError("your code is not a unified diff: it has no @@ hunk header")

    lines = source.splitlines()

    def indent(text: str) -> int:
        return len(text) - len(text.lstrip())

    def place(piece: list[tuple[str, str]]) -> str:
        changed = [position for position, (kind, _) in enumerate(piece) if kind != " "]
        if not changed:
            return ""

        nonempty_indices = [position for position, line in enumerate(lines) if line.strip()]
        normalized_source = [" ".join(lines[position].split()) for position in nonempty_indices]
        max_match_count = 0

        # Try the widest context window first, trimming outer context lines only if needed.
        choices = [
            (head, tail)
            for head in range(changed[0] + 1)
            for tail in range(changed[-1] + 1, len(piece) + 1)
        ]
        choices.sort(key=lambda ends: ends[0] - ends[1])

        for head, tail in choices:
            block = [(kind, text) for kind, text in piece[head:tail] if text.strip()]
            expected_lines = [" ".join(text.split()) for kind, text in block if kind != "+"]
            if not expected_lines:
                continue

            match_positions = [
                start
                for start in range(len(normalized_source) - len(expected_lines) + 1)
                if normalized_source[start:start + len(expected_lines)] == expected_lines
            ]
            if len(match_positions) != 1:
                max_match_count = max(max_match_count, len(match_positions))
                continue

            first_match = match_positions[0]
            start = nonempty_indices[first_match]
            stop = nonempty_indices[first_match + len(expected_lines) - 1] + 1
            matched = [lines[position] for position in range(start, stop) if lines[position].strip()]

            first_expected = next(text for kind, text in block if kind != "+")
            indent_delta = indent(matched[0]) - indent(first_expected)
            matched_index = 0
            rebuilt = []
            for kind, text in piece[head:tail]:
                if not text.strip():
                    rebuilt.append("")
                elif kind == "+":
                    rebuilt.append(" " * max(indent(text) + indent_delta, 0) + text.strip())
                else:
                    indent_delta = indent(matched[matched_index]) - indent(text)
                    if kind == " ":
                        rebuilt.append(matched[matched_index])
                    matched_index += 1

            lines[start:stop] = rebuilt
            return ""

        if max_match_count:
            return f"matches {max_match_count} places in the implementation"
        return "is nowhere in the implementation"

    for hunk in hunks:
        problem = place(hunk)
        if not problem:
            continue

        # If a combined hunk fails to match as one block, split into contiguous edit runs.
        changed_positions = [position for position, (kind, _) in enumerate(hunk) if kind != " "]
        runs: list[list[int]] = []
        for position in changed_positions:
            if runs and position == runs[-1][-1] + 1:
                runs[-1].append(position)
            else:
                runs.append([position])

        pieces = []
        for order, run in enumerate(runs):
            left_bound = runs[order - 1][-1] + 1 if order > 0 else 0
            right_bound = runs[order + 1][0] if order + 1 < len(runs) else len(hunk)
            piece_start = max(run[0] - 3, left_bound)
            piece_end = min(run[-1] + 4, right_bound)
            pieces.append(hunk[piece_start:piece_end])

        if len(pieces) > 1:
            all_applied = True
            for piece in pieces:
                problem = place(piece)
                if problem:
                    hunk = piece
                    all_applied = False
                    break
            if all_applied:
                continue

        has_context = any(kind != "+" and text.strip() for kind, text in hunk)
        if not has_context:
            problem = "has no context line to locate it by"
        rendered_hunk = "\n".join(kind + text for kind, text in hunk)
        raise ValueError(f"this part of your diff {problem}:\n\n{rendered_hunk}")

    return "\n".join(lines) + "\n"


def revision_description(
    summary: str,
    components: tuple[str, ...],
    parent: Variant,
    candidate: Variant,
) -> str:
    """Describe an applied change using intent, modified components, and normalized code."""
    changed = {"-": [], "+": []}
    diff_lines = difflib.unified_diff(
        parent.source.splitlines(),
        candidate.source.splitlines(),
        fromfile="parent",
        tofile="candidate",
        lineterm="",
    )
    for line in diff_lines:
        if line.startswith(("---", "+++")) or line[:1] not in changed:
            continue
        changed[line[0]].append(line[1:].lstrip())

    def code_tokens(code_lines: list[str]) -> str:
        source = "\n".join(code_lines)
        ignored = {
            tokenize.COMMENT,
            tokenize.NL,
            tokenize.NEWLINE,
            tokenize.INDENT,
            tokenize.DEDENT,
            tokenize.ENDMARKER,
        }
        try:
            tokens = tokenize.generate_tokens(io.StringIO(source).readline)
            parts = []
            for token in tokens:
                if token.type in ignored:
                    continue
                if token.type in (tokenize.STRING, tokenize.NUMBER):
                    parts.append("<literal>")
                else:
                    parts.append(token.string)
            return " ".join(parts)
        except (IndentationError, tokenize.TokenError):
            return " ".join(source.split())

    description = (
        f"Summary: {summary.strip()}\n"
        f"Modified components: {', '.join(components)}\n"
        "Changed code:\n"
        f"Removed: {code_tokens(changed['-'])}\n"
        f"Added: {code_tokens(changed['+'])}"
    )

    instruction_components = [name for name in components if name.endswith("_instruction")]
    if instruction_components:
        exact = []
        for name in instruction_components:
            exact.append(f"{name} before: {parent.components[name]}")
            exact.append(f"{name} after: {candidate.components[name]}")
        description += "\nExact instruction changes:\n" + "\n".join(exact)

    return description


@dataclass(frozen=True)
class Variant:
    source: str

    @cached_property
    def components(self) -> dict[str, str]:
        """Extract evolvable components and a shell representing remaining helper code."""
        tree = ast.parse(self.source)
        lines = self.source.splitlines()
        nodes: dict[str, ast.AST] = {}

        classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
        if "MemoryUnit" in classes:
            nodes["memory_unit_schema"] = classes["MemoryUnit"]
        if "Query" in classes:
            nodes["query_schema"] = classes["Query"]

        memory = classes.get("Memory")
        if memory is not None:
            method_components = {"__init__": "init", "index": "index", "retrieve": "retrieve"}
            for node in memory.body:
                is_func = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                if is_func and node.name in method_components:
                    nodes[method_components[node.name]] = node

        constant_components = {constant: component for component, constant in _INSTRUCTIONS.items()}
        for node in tree.body:
            names = []
            if isinstance(node, ast.Assign):
                names = [target.id for target in node.targets if isinstance(target, ast.Name)]
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                names = [node.target.id]
            for name in names:
                if name in constant_components:
                    nodes[constant_components[name]] = node

        def bounds(node: ast.AST) -> tuple[int, int]:
            decorators = getattr(node, "decorator_list", ())
            start = min([node.lineno, *(decorator.lineno for decorator in decorators)])
            return start - 1, node.end_lineno

        components = {}
        for name in COMPONENTS[:-1]:
            node = nodes.get(name)
            if node is None:
                components[name] = ""
            else:
                start, stop = bounds(node)
                components[name] = "\n".join(lines[start:stop])

        shell = list(lines)
        ordered_nodes = sorted(nodes.items(), key=lambda item: bounds(item[1])[0], reverse=True)
        for name, node in ordered_nodes:
            start, stop = bounds(node)
            shell[start:stop] = [f"<{name}>"]
        components["helpers"] = "\n".join(shell)
        return components

    def apply_patch(self, answer: str) -> Variant:
        if "@@" in answer:
            return Variant(apply_diff(self.source, answer))
        if not answer.strip():
            raise ValueError('your answer carried no code: the diff belongs in the JSON "code" string')
        if re.search(r"^[-+] ", answer, re.M):
            raise ValueError(
                "your diff has no @@ header; open every hunk with a line like @@ -18,3 +18,3 @@"
            )
        raise ValueError("your code must be a unified diff with at least one @@ hunk header")

    def changed_components(self, other: Variant) -> list[str]:
        return [name for name in COMPONENTS if self.components[name] != other.components[name]]

    def reuse_stage(self, previous: Variant) -> str:
        if self.source == previous.source:
            return "identical"
        changed = set(previous.changed_components(self))
        if changed & {"memory_unit_schema", "extraction_instruction"}:
            return "extraction"
        if changed & {"init", "index", "helpers"}:
            return "index"
        if changed & {"query_schema", "query_instruction", "retrieve"}:
            return "query"
        if changed == {"answer_instruction"}:
            return "answer"
        return "extraction"


if __name__ == "__main__":
    print(_GATE_MARKER + json.dumps(_validate_candidate_source(sys.stdin.read())))
