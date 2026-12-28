"""Shared text batching, structured model responses and file I/O."""
from __future__ import annotations

import ast
import json
import os
import re
import tempfile
import typing
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any


def parallel_map(fn, items: typing.Iterable, max_workers: int) -> list:
    """Map independent calls concurrently, preserving order."""
    if not items:
        return []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        return list(ex.map(fn, items))


def extract_json(text: str, default: Any = None) -> Any:
    if not text:
        return default

    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Decode from the first JSON container start, ignoring surrounding prose or fences.
    start = re.search(r"[\[{]", text)
    if start is None:
        return default

    text = text[start.start():]
    try:
        parsed, _ = json.JSONDecoder().raw_decode(text)
        return parsed
    except json.JSONDecodeError:
        pass

    # Fallback for Python-style literals (single quotes, True/False/None).
    closer = "}" if text[0] == "{" else "]"
    end = text.rfind(closer)
    try:
        return ast.literal_eval(text[:end + 1])
    except (SyntaxError, ValueError):
        return default


def json_text(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def generate_json(ask: typing.Callable[[str], str], prompt: str, validator) -> tuple[dict | None, str]:
    """Return the validated JSON object or the final rejection reason."""
    def reject_constant(value):
        raise ValueError(f"non-finite JSON number {value}")

    current_prompt = prompt
    for attempt in range(3):
        response = ask(current_prompt)
        try:
            parsed = json.loads(response, parse_constant=reject_constant)
            return validator(parsed), ""
        except (TypeError, ValueError) as error:
            if attempt == 2:
                return None, str(error)

            current_prompt = (
                f"{prompt}\n\n### Retry feedback\n\n"
                "The previous response was rejected because:\n"
                f"{error}\n\nPrevious response:\n{response[:4000]}\n\n"
                "Return one corrected JSON object matching the requested format and declared schema. "
                "Do not include markdown, code fences, commentary, or explanation."
            )


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        delete=False,
    )
    try:
        with temporary as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary.name, path)
    except BaseException:
        Path(temporary.name).unlink(missing_ok=True)
        raise


def write_json(path: Path, obj: Any, *, indent: int = 1) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=indent))


def blocks(text: str, width: int = 2400, overlap: int = 400) -> list[str]:
    """Split retrieval text into paragraph-aware overlapping blocks."""
    result = []
    for paragraph in re.split(r"\n[ \t]*\n", str(text)):
        paragraph = paragraph.strip()
        if not paragraph:
            continue

        start = 0
        while start < len(paragraph):
            end = min(start + width, len(paragraph))
            if end < len(paragraph):
                midpoint = start + width // 2
                cut = max(
                    paragraph.rfind(" ", midpoint, end),
                    paragraph.rfind("\n", midpoint, end),
                )
                if cut >= 0:
                    end = cut + 1

            result.append(paragraph[start:end].strip())
            if end == len(paragraph):
                break
            start = max(end - overlap, start + 1)

    return result


@lru_cache(maxsize=8)
def _text_encoder(model_name: str):
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(hf_hub_download(model_name, "tokenizer.json"))
    return lambda text: tokenizer.encode(text, add_special_tokens=False).ids


class TokenBatcher:
    """Group rendered text into batches that fit the model's token budget."""

    def __init__(self, model_name: str, max_tokens: int = 32_000):
        self.encode = _text_encoder(model_name)
        self.max_tokens = max_tokens

    def batch_texts(
        self,
        parts: list[str],
        *,
        header: str = "",
        separator: str = "\n\n",
    ) -> typing.Iterator[tuple[slice, str]]:
        """Yield each batch's slice of the input list and its rendered text."""
        sizes = [len(self.encode(part)) for part in parts]
        header_size = len(self.encode(header))
        gap = len(self.encode(separator))

        start = 0
        while start < len(parts):
            end = start + 1
            size = header_size + sizes[start]
            while end < len(parts) and size + gap + sizes[end] <= self.max_tokens:
                size += gap + sizes[end]
                end += 1

            # Tokenization can shift across boundaries; refine on the rendered string.
            text = header + separator.join(parts[start:end])
            if len(self.encode(text)) > self.max_tokens:
                while end > start + 1 and len(self.encode(text)) > self.max_tokens:
                    end -= 1
                    text = header + separator.join(parts[start:end])
                if len(self.encode(text)) > self.max_tokens:
                    raise ValueError(f"Text block {start} exceeds the token budget")
            else:
                while end < len(parts):
                    candidate = text + separator + parts[end]
                    if len(self.encode(candidate)) > self.max_tokens:
                        break
                    text = candidate
                    end += 1

            yield slice(start, end), text
            start = end

    def batch_segment(self, segment: dict) -> list[str]:
        """Keep whole turns when possible and repeat the session header on every batch."""
        raw = segment["raw_text"]
        if len(self.encode(raw)) <= self.max_tokens:
            return [raw]

        from semantic_text_splitter import TextSplitter

        header = raw.split("\n", 1)[0] + "\n"
        parts = []
        for turn in group_turns(segment["messages"]):
            text = turn_text(turn)
            if len(self.encode(header + text)) <= self.max_tokens:
                parts.append(text)
                continue

            for message in turn:
                prefix = message["role"].capitalize() + ": "
                splitter = TextSplitter.from_callback(
                    lambda chunk: len(self.encode(header + prefix + chunk)),
                    self.max_tokens,
                    trim=False,
                )
                for chunk in splitter.chunks(message["content"]):
                    parts.append(prefix + chunk)

        return [text for _, text in self.batch_texts(parts, header=header, separator="\n")]


def group_turns(session: list[dict]) -> list[list[dict]]:
    """Pair consecutive user and assistant messages within one session."""
    messages = [m for m in session if m.get("content")]
    groups: list[list[dict]] = []
    for message in messages:
        if groups and groups[-1][-1]["role"] == "user" and message["role"] == "assistant":
            groups[-1].append(message)
        else:
            groups.append([message])
    return groups


def turn_text(block: list[dict]) -> str:
    """Render a block of messages (from group_turns) as ``Role: content`` lines."""
    return "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in block)
