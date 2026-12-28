"""Match evidence to memory traces and render diagnostic cases for reflection."""
from __future__ import annotations

import json
import re
import numpy as np
from nltk.stem.snowball import SnowballStemmer

from benchmark.schema import DataSample
from common import blocks, json_text

from .runtime import PrisMemManager


LENGTH_METRICS = {
    "chars_per_unit": "the average generated MemoryUnit JSON length; larger and smaller values each have recall and precision trade-offs",
    "retrieved_chars": "the average real-question retrieval length; larger and smaller values each have recall and precision trade-offs",
}

METRIC_DEFINITIONS = {
    "evidence_extracted": "how closely golden evidence is represented by generated MemoryUnits from its source segment",
    "evidence_oracle_retrieved": "how reachable golden evidence is through Query generation and Memory.retrieve when the evidence itself is used as the question",
    "evidence_retrieved": "how much golden evidence Memory.retrieve returns for the real question",
    **LENGTH_METRICS,
}


_DISPLAY_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+(?:\.\d+)*")
_DISPLAY_STOP = frozenset((
    "a an the i im ive my me you your user users assistant assistants "
    "is are was were be been being have has had do does did to of in on at "
    "for from with and or as it its this that these those can could would "
    "should will may might how what when where which who why please help "
    "want trying using use their they them about some any also sure make "
    "get asked asks request requested question answer based mentioned "
    "mention provide give across sessions session throughout conversations "
    "different through know"
).split())
_STEM = SnowballStemmer("english").stem


def _stem_keywords(text: str) -> set[str]:
    return {
        _STEM(word)
        for word in _DISPLAY_WORD.findall(str(text).lower())
        if word not in _DISPLAY_STOP
    }


_MONTH_STEMS = _stem_keywords(
    "January February March April May June July August September October November December "
    "Jan Feb Mar Apr Jun Jul Aug Sep Sept Oct Nov Dec"
)


def _split_evidence_points(text: str) -> list[str]:
    points = []
    for part in re.split(r"(```[\s\S]*?```|~~~[\s\S]*?~~~)", text):
        if part.startswith(("```", "~~~")):
            points.append(part)
        else:
            clauses = re.split(
                r"(?<=[.!?;])\s+|,\s+(?=(?:and|but|so|which|who|where|especially|since)\b)|\n\s*\n",
                part,
            )
            points.extend(clauses)
    return [point.strip() for point in points if _stem_keywords(point)]


def _weight_reference_points(
    question: str,
    golden_answer: str,
    evidence=(),
    predictions=(),
) -> tuple[list[str], list[float]]:
    references = {}
    for snippet in (question, golden_answer, *evidence):
        points = _split_evidence_points(snippet)
        for point in points:
            references[point] = max(references.get(point, 0.0), 1.0 / len(points))

    answers = sorted(set(predictions) - {""})
    for answer in answers:
        points = _split_evidence_points(answer)
        for point in points:
            weight = 0.5 / len(answers) / len(points)
            references[point] = max(references.get(point, 0.0), weight)

    rendered = [point if point == question else question + "\n" + point for point in references]
    return rendered, list(references.values())


def _select_relevant_units(
    pool: list[dict],
    refs: list[str],
    render,
    limit: int,
    *,
    weights: list[float],
    required=(),
    semantic=None,
) -> list[int]:
    unit_keywords = [item["features"] for item in pool]
    reference_keywords = [_stem_keywords(ref) for ref in refs]

    # Compute lexical (and optional semantic) relevance between units and reference aspects.
    scores = [
        [2 * len(words & target) / (len(words) + len(target) or 1) for target in reference_keywords]
        for words in unit_keywords
    ]
    if semantic is not None:
        scores = [
            [
                0.75 * float(semantic[unit_index, ref_index]) + 0.25 * score
                for ref_index, score in enumerate(row)
            ]
            for unit_index, row in enumerate(scores)
        ]

    topics = [
        {word for word in target if not word[0].isdigit()} - _MONTH_STEMS
        for target in reference_keywords
    ]
    all_topics = set().union(*topics)
    topics = [topic or all_topics for topic in topics]
    best_scores = [max((row[index] for row in scores), default=0.0) for index in range(len(refs))]

    for unit_index, row in enumerate(scores):
        for ref_index, score in enumerate(row):
            lexical_match = bool(unit_keywords[unit_index] & topics[ref_index])
            semantic_match = semantic is not None and float(semantic[unit_index, ref_index]) >= 0.6
            if (not lexical_match and not semantic_match) or score < 0.5 * best_scores[ref_index]:
                row[ref_index] = 0.0

    # Extract value/qualifier state signatures so distinct states (e.g. updates/negations) are kept.
    qualifier_pattern = (
        r"\b(?:not|no|never|without|unless|if|except|only|would|could|should|will|might|may|"
        r"plan\w*|propos\w*|schedul\w*|reschedul\w*|cancel\w*|postpon\w*|example|hypothetical)\b|\w+n't\b"
    )
    states = []
    features = []
    for item, words in zip(pool, unit_keywords):
        body = item["body"]
        scope = item.get("scope", "")
        values = tuple(
            word for word in _DISPLAY_WORD.findall(body.lower())
            if word[0].isdigit() or _STEM(word) in _MONTH_STEMS
        )
        qualifiers = set(re.findall(qualifier_pattern, (body + " " + scope).lower()))
        source = tuple(re.findall(r"\b(?:user|assistant|system)\b|\d{4}[-/]\d{2}[-/]\d{2}", scope.lower()))

        unit_states = []
        for topic in topics:
            if values or qualifiers:
                unit_states.append((tuple(sorted(words & topic)), values, tuple(sorted(qualifiers)), source))
            else:
                unit_states.append(None)
        states.append(unit_states)
        features.append(words | {"status:" + word for word in qualifiers})

    selected = list(dict.fromkeys(required))
    covered = [set() for _ in refs]
    covered_states = [set() for _ in refs]

    def cover(unit_index: int) -> None:
        for ref_index, score in enumerate(scores[unit_index]):
            if score > 0:
                covered[ref_index].update(features[unit_index])
                covered_states[ref_index].add(states[unit_index][ref_index])

    for unit_index in selected:
        cover(unit_index)

    # Pass 1: give each aspect its strongest direct support within budget.
    for ref_index in range(len(refs)):
        strongest = max((row[ref_index] for row in scores), default=0.0)
        current_best = max((scores[index][ref_index] for index in selected), default=0.0)
        if current_best >= strongest:
            continue

        options = []
        for unit_index, row in enumerate(scores):
            if unit_index not in selected and row[ref_index] > 0:
                size = len(render(selected + [unit_index]))
                if size <= limit:
                    options.append((row[ref_index], -size, -unit_index, unit_index))
        if options:
            unit_index = max(options)[3]
            selected.append(unit_index)
            cover(unit_index)

    # Pass 2: add complementary distinct states (e.g. updates, conflicts, dates).
    while True:
        added = False
        length = len(render(selected))
        for ref_index in range(len(refs)):
            options = []
            for unit_index, row in enumerate(scores):
                if unit_index in selected or row[ref_index] <= 0:
                    continue
                state = states[unit_index][ref_index]
                if state is None or state in covered_states[ref_index]:
                    continue
                size = len(render(selected + [unit_index]))
                if size <= limit:
                    score = row[ref_index]
                    density = score / max(1, size - length)
                    options.append((density, score, -unit_index, unit_index, size))

            if options:
                best = max(options)
                unit_index = best[3]
                length = best[4]
                selected.append(unit_index)
                cover(unit_index)
                added = True

        if not added:
            break

    # Pass 3: greedily fill remaining budget by weighted uncovered feature gain per character.
    while True:
        options = []
        length = len(render(selected))
        for unit_index, row in enumerate(scores):
            if unit_index in selected:
                continue
            unit_features = features[unit_index]
            gain = sum(
                weight * score * len(unit_features - covered[ref_index]) / max(1, len(unit_features))
                for ref_index, (weight, score) in enumerate(zip(weights, row))
            )
            if gain > 0:
                size = len(render(selected + [unit_index]))
                if size <= limit:
                    density = gain / max(1, size - length)
                    options.append((density, gain, -unit_index, unit_index))

        if not options:
            return selected

        unit_index = max(options)[3]
        selected.append(unit_index)
        cover(unit_index)


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged = []
    for start, end in sorted(set(spans)):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _render_excerpt(text: str, spans: list[tuple[int, int]]) -> str:
    parts = []
    previous = 0
    for start, end in _merge_spans(spans):
        if start > previous:
            parts.append("...")
        parts.append(text[start:end].strip())
        previous = end
    if previous < len(text):
        parts.append("...")
    return "\n".join(parts)


def _parse_source_units(text: str) -> list[dict]:
    """Bind source headers and qualifications without splitting fenced code blocks."""
    headers: dict[str, tuple[int, int]] = {}
    records: list[dict] = []
    current: dict | None = None
    fence: str | None = None
    record_prefix: tuple[int, int] | None = None
    last_date: str | None = None
    last_record_end = -1

    dependent = re.compile(
        r"(?i)^\s*(?:however\b|but\b|unless\b|except\b|note\b|only\b|provided\b|otherwise\b|```|~~~"
        r"|(?:it|its|they|their|them|this|that|these|those|he|his|she|her)\b"
        r"|(?:and\s+)?if\b)"
    )

    def current_headers() -> list[tuple[int, int]]:
        result = list(headers.values())
        if record_prefix is not None:
            result.append(record_prefix)
        return result

    def flush() -> None:
        nonlocal current
        if current is None:
            return
        body = text[current["body"][0]:current["body"][1]]
        same_scope = bool(records) and all(
            span in records[-1]["headers"]
            or records[-1]["body"][0] <= span[0] < span[1] <= records[-1]["body"][1]
            for span in current["headers"]
        )
        if dependent.match(body) and same_scope:
            records[-1]["body"] = (records[-1]["body"][0], current["body"][1])
        else:
            records.append(current)
        current = None

    for line in re.finditer(r"[^\n]*(?:\n|$)", text):
        if line.end() == line.start():
            continue

        value = line.group().strip()
        span = line.span()
        mark = re.match(r"^(`{3,}|~{3,})", value)

        if fence is not None:
            current["body"] = (current["body"][0], line.end())
            if mark and mark.group()[0] == fence[0] and len(mark.group()) >= len(fence):
                fence = None
            continue

        if mark:
            fence = mark.group()
            if current is None:
                current = {"body": span, "headers": current_headers()}
            else:
                current["body"] = (current["body"][0], line.end())
            continue

        if not value:
            flush()
            continue

        role = re.match(r"^\s*\[?(?:user|assistant|system)\]?:\s*", line.group(), re.I)
        if role or re.fullmatch(r"\[?(?:user|assistant|system)\]?:?", value, re.I):
            flush()
            old_role = headers.get("role")
            headers = {
                key: item_span
                for key, item_span in headers.items()
                if key not in ("role", "example", "list")
                and (old_role is None or item_span[0] < old_role[0])
            }
            end = line.start() + role.end() if role else line.end()
            headers["role"] = (line.start(), end)
            record_prefix = None
            span = (end, line.end())
            value = text[end:line.end()].strip()
            if not value:
                continue

        kind = None
        level = 0
        heading = re.match(r"^(#{1,6})\s+", value)
        if heading or re.match(r"^={3,}.*={3,}$", value):
            level = len(heading.group(1)) if heading else 0
            kind = f"section{level}"
        elif re.match(r"^Subject:\s*", value, re.I):
            kind = "subject"
        elif re.match(r"^\[SESSION\b.*\]$", value, re.I) or re.match(r"^\[\d{4}[-/]\d{2}[-/]\d{2}\]$", value):
            kind = "session"

        if kind:
            flush()
            if kind.startswith("section"):
                headers = {
                    key: item_span
                    for key, item_span in headers.items()
                    if not key.startswith("section") or int(key[7:]) < level
                }
                headers.pop("list", None)
            elif kind == "session":
                headers.clear()
                record_prefix = None
                last_date = None
            headers[kind] = span
            continue

        prefix = re.match(r"^\s*((?:\[[^\]\n]+\]\s*)+)\S", text[span[0]:span[1]])
        if prefix:
            flush()
            headers.pop("example", None)
            headers.pop("list", None)
            own_date = re.search(r"\d{4}[-/]\d{2}[-/]\d{2}", prefix.group(1))
            own_role = re.search(r"\b(user|assistant|system)\b", prefix.group(1), re.I)

            if own_date:
                if "session" in headers:
                    start, end = headers["session"]
                    if own_date.group() not in text[start:end]:
                        headers.pop("session")
                date_changed = last_date is not None and own_date.group() != last_date
                if date_changed and "role" in headers and headers["role"][1] <= last_record_end:
                    headers.pop("role")
                last_date = own_date.group()

            if own_role:
                headers.pop("role", None)

            record_prefix = (span[0] + prefix.start(1), span[0] + prefix.end(1))
            span = (record_prefix[1], span[1])
            value = text[span[0]:span[1]].strip()
            last_record_end = line.end()

        example = re.search(
            r"(?i)(?:\b(?:for example|here(?:'s| is) (?:an? )?example|hypothetical (?:example|scenario))\b|^example\b)",
            value,
        )
        if value.endswith(":") or example:
            flush()
            if example:
                current = {"body": span, "headers": current_headers()}
                flush()
            headers["example" if example else "list"] = span
            continue

        if current is None:
            current = {"body": span, "headers": current_headers()}
        else:
            current["body"] = (current["body"][0], span[1])

    flush()

    pool = []
    for item in records:
        start, end = item["body"]
        parts = [(start, end)]
        if not re.search(r"(?m)^\s*(```|~~~)", text[start:end]):
            edges = [start]
            for match in re.finditer(r"(?<=[.!?;])\s+|\n(?=\s*(?:[-*+]|\d+[.)])\s+)", text[start:end]):
                if not re.search(r"(?:^|\n)\s*\d+\.$", text[start:start + match.start()]):
                    edges.append(start + match.end())
            edges.append(end)

            parts = []
            for left, right in zip(edges, edges[1:]):
                if not text[left:right].strip():
                    continue
                if parts and dependent.match(text[left:right]):
                    parts[-1] = (parts[-1][0], right)
                else:
                    parts.append((left, right))

        candidates = [(body, item["headers"]) for body in parts]
        for left, right in parts:
            if re.search(r"(?m)^\s*(```|~~~)", text[left:right]):
                continue
            cuts = [left]
            for match in re.finditer(r",\s+(?=(?:(?:and|but)\s+)?[a-z]{3,}ed\b)", text[left:right], re.I):
                cuts.append(left + match.end())
            cuts.append(right)

            if len(cuts) > 2:
                for i, (a, b) in enumerate(zip(cuts, cuts[1:])):
                    source_headers = item["headers"] + ([(left, cuts[1])] if i else [])
                    candidates.append(((a, b), source_headers))

        for body, source_headers in candidates:
            spans = _merge_spans([*source_headers, body])
            value = re.sub(r"^\s*(?:[-*+]|\d+[.)])\s+", "", text[body[0]:body[1]])
            scope = " ".join(text[s:e] for s, e in source_headers)
            pool.append({
                "spans": spans,
                "features": _stem_keywords(scope + " " + value),
                "body": value,
                "scope": scope,
                "body_span": body,
                "headers": source_headers,
            })

    return pool


def _split_oversized_units(text: str, units: list[dict], limit: int) -> list[dict]:
    """Recover complete prose and contextual code from oversized mixed units."""
    edge = r"(?<=[.!?;])\s+|(?<=,)\s+(?=(?:and\s+(?:I|we|you|they|he|she|it)\b|but\b))"
    dependent = (r"(?i)^\s*(?:however\b|but\b|unless\b|except\b|note\b|only\b|provided\b|otherwise\b|(?:and\s+)?if\b"
                 r"|(?:it|its|they|their|them|this|that|these|those|he|his|she|her)\b)")
    recovered = []
    for item in units:
        if len(_render_excerpt(text, item["spans"])) <= limit:
            continue
        start, end = item["body_span"]
        fences, fence = [], None
        for line in re.finditer(r"[^\n]*(?:\n|$)", text[start:end]):
            value = line.group().strip()
            mark = re.match(r"^(`{3,}|~{3,})", value)
            if fence is None:
                if mark:
                    fence, opening = mark.group(), start + line.start()
            elif (mark and mark.group()[0] == fence[0] and len(mark.group()) >= len(fence)
                  and not value[len(mark.group()):].strip()):
                fences.append((opening, start + line.end(), True))
                fence = None
        if fence is not None:
            fences.append((opening, end, False))
        if not fences:
            continue

        def candidate(parts):
            spans = _merge_spans([*item["headers"], *parts])
            body = "\n".join(text[start:end] for start, end in parts)
            return {"spans": spans, "features": _stem_keywords(_render_excerpt(text, spans)),
                    "body": body,
                    "scope": " ".join(text[start:end] for start, end in item["headers"])}

        paragraphs, previous = [], start
        for opening, close, _ in [*fences, (end, end, False)]:
            edges = [previous] + [previous + match.end() for match in re.finditer(
                r"\n[ \t]*\n", text[previous:opening],
            )] + [opening]
            for left, right in zip(edges, edges[1:]):
                if not text[left:right].strip():
                    continue
                if paragraphs and re.match(dependent, text[left:right]):
                    paragraphs[-1].append((left, right))
                else:
                    paragraphs.append([(left, right)])
            previous = close
        prose = []
        for parts in paragraphs:
            unit = candidate(parts)
            if len(_render_excerpt(text, unit["spans"])) <= limit:
                prose.append(unit)
                continue
            clauses = []
            for part_start, part_end in parts:
                cuts = [part_start + match.end() for match in re.finditer(edge, text[part_start:part_end])]
                edges = [part_start, *cuts, part_end]
                for left, right in zip(edges, edges[1:]):
                    if not text[left:right].strip():
                        continue
                    if clauses and re.match(dependent, text[left:right]):
                        clauses[-1].append((left, right))
                    else:
                        clauses.append([(left, right)])
            prose.extend(candidate(parts) for parts in clauses)

        previous = start
        for i, (opening, close, complete) in enumerate(fences):
            if not complete:
                continue
            boundary = fences[i + 1][0] if i + 1 < len(fences) else end
            following = text[close:boundary]
            first = close + len(following) - len(following.lstrip())
            cuts = [first] + [first + match.end() for match in re.finditer(
                edge + r"|\n\s*\n", text[first:boundary],
            )] + [boundary]
            right = 1
            while right < len(cuts) - 1 and re.match(dependent, text[cuts[right]:cuts[right + 1]]):
                right += 1
            code = candidate([(previous, cuts[right])])
            if len(_render_excerpt(text, code["spans"])) <= limit:
                recovered.append(code)
                prose = [part for part in prose if not any(
                    previous <= a < b <= opening for a, b in part["spans"]
                )]
            previous = close
        recovered.extend(prose)
    return recovered


def _select_relevant_excerpt(
    text: str, question: str, golden_answer: str, limit: int = 2400, *, evidence=(), predictions=(), embedder=None,
) -> str:
    """Select relevant source spans within the complete displayed character budget."""
    text = str(text)
    if not text:
        return text
    if limit < 5:
        return "..."[:max(limit, 0)]
    units = _parse_source_units(text)
    units.extend(_split_oversized_units(text, units, limit))
    unique = {tuple(item["spans"]): item for item in units if len(_render_excerpt(text, item["spans"])) <= limit}
    pool = list(unique.values())
    refs, weights = _weight_reference_points(question, golden_answer, evidence, predictions)

    def render(chosen):
        return _render_excerpt(text, [span for i in chosen for span in pool[i]["spans"]])

    semantic = None
    if embedder is not None and pool and refs:
        vectors = embedder.encode([item["body"] for item in pool] + refs)
        semantic = vectors[:len(pool)] @ vectors[len(pool):].T
    chosen = _select_relevant_units(pool, refs, render, limit, semantic=semantic, weights=weights)
    return render(chosen) if chosen else "[No complete relevant source unit fits this budget.]"[:limit]


def locate_unique_evidence(segments: list[dict], samples: list[DataSample]) -> dict[str, list[tuple[str, int]]]:
    """Match evidence to a unique segment, normalizing the shared history once per group."""
    normalized = [" ".join(segment["raw_text"].split()).lower() for segment in segments]
    localized = {}
    for sample in samples:
        found = []
        for snippet in dict.fromkeys(sample.golden_snippets):
            needle = " ".join(snippet.split()).lower()
            matches = [position for position, text in enumerate(normalized) if needle in text]
            if len(matches) == 1:
                found.append((snippet, matches[0]))
        localized[sample.id] = found
    return localized


def _build_source_cases(manager: PrisMemManager, samples: list[DataSample]) -> list[dict]:
    """Link evidence to source-segment units without similarity or oracle measurements."""
    trace = manager.trace
    segments = trace["segments"]
    normalized = [" ".join(segment["raw_text"].split()).lower() for segment in segments]
    lengths = [len(json_text(unit)) for units in trace["extractions"] for unit in units]
    chars_per_unit = sum(lengths) / max(len(lengths), 1)

    cases = []
    for sample in samples:
        question = trace["questions"][sample.id]
        evidence = []
        for snippet in dict.fromkeys(sample.golden_snippets):
            needle = " ".join(snippet.split()).lower()
            matches = [index for index, text in enumerate(normalized) if needle and needle in text]
            for segment in matches or [None]:
                units = trace["extractions"][segment] if segment is not None else []
                if segment is None:
                    status = "unlocated"
                elif units:
                    status = "units"
                else:
                    status = "empty"
                evidence.append({
                    "original_text": snippet,
                    "segment": segment,
                    "source_units": units,
                    "extraction_status": status,
                })

        retrieved = question["retrieved"]
        cases.append({
            "id": sample.id,
            "question": sample.question,
            "golden_answer": sample.answer,
            "prediction_answer": question["prediction_answer"],
            "accuracy": question["accuracy"],
            "query_plan": question["query_plan"],
            "retrieved": retrieved,
            "golden_evidence": evidence,
            "metrics": {
                "chars_per_unit": chars_per_unit,
                "retrieved_chars": float(len(retrieved)),
            },
        })

    return cases


def build_diagnostic_cases(
    manager: PrisMemManager,
    samples: list[DataSample],
    *,
    length_metrics_only: bool = False,
) -> list[dict]:
    """Build diagnostics exclusively from harness-visible trace values."""
    if length_metrics_only:
        return _build_source_cases(manager, samples)

    trace = manager.trace
    embedder = manager.backend.embedder
    extracted_texts = [[json_text(unit) for unit in units] for units in trace["extractions"]]
    all_extracted = list(dict.fromkeys(text for texts in extracted_texts for text in texts))
    embedder.encode(all_extracted)
    extracted_vectors = [embedder.encode(texts) for texts in extracted_texts]
    unit_lengths = [len(text) for texts in extracted_texts for text in texts]
    chars_per_unit = float(np.mean(unit_lengths or [0.0]))

    traced = [(sample, trace["questions"][sample.id]) for sample in samples]
    retrieved_blocks = {sample.id: blocks(question["retrieved"]) for sample, question in traced}
    oracle_blocks = {
        sample.id: [blocks(entry["retrieved"]) for entry in question["oracle"]]
        for sample, question in traced
    }

    scoring_texts = [entry["original_text"] for _, question in traced for entry in question["oracle"]]
    scoring_texts.extend(block for texts in retrieved_blocks.values() for block in texts)
    scoring_texts.extend(
        block for groups in oracle_blocks.values() for texts in groups for block in texts
    )
    embedder.encode(list(dict.fromkeys(scoring_texts)))

    def match(vector: np.ndarray, vectors: np.ndarray) -> tuple[float, int | None]:
        if len(vectors) == 0:
            return 0.0, None
        similarities = vectors @ vector
        best = int(np.argmax(similarities))
        return float(similarities[best]), best

    cases = []
    for sample, question_trace in traced:
        found = question_trace["oracle"]
        snippet_vectors = embedder.encode([entry["original_text"] for entry in found])
        retrieved = question_trace["retrieved"]
        retrieved_vectors = embedder.encode(retrieved_blocks[sample.id])

        scores = {
            "evidence_extracted": [],
            "evidence_oracle_retrieved": [],
            "evidence_retrieved": [],
        }
        evidence = []
        for entry, vector, oracle_texts in zip(found, snippet_vectors, oracle_blocks[sample.id]):
            segment = entry["segment"]
            units = trace["extractions"][segment]
            extracted_score, best = match(vector, extracted_vectors[segment])
            oracle_score, _ = match(vector, embedder.encode(oracle_texts))
            retrieved_score, _ = match(vector, retrieved_vectors)

            scores["evidence_extracted"].append(extracted_score)
            scores["evidence_oracle_retrieved"].append(oracle_score)
            scores["evidence_retrieved"].append(retrieved_score)
            evidence.append({
                "original_text": entry["original_text"],
                "segment": segment,
                "source_units": units,
                "best_unit": units[best] if best is not None else None,
            })

        metrics = {
            "chars_per_unit": chars_per_unit,
            "retrieved_chars": float(len(retrieved)),
        }
        if evidence:
            for name, values in scores.items():
                metrics[name] = float(np.mean(values))

        cases.append({
            "id": sample.id,
            "question": sample.question,
            "golden_answer": sample.answer,
            "prediction_answer": question_trace["prediction_answer"],
            "accuracy": question_trace["accuracy"],
            "query_plan": question_trace["query_plan"],
            "retrieved": retrieved,
            "golden_evidence": evidence,
            "metrics": metrics,
        })

    return cases


def _format_memory_unit(payload: dict, question: str, evidence: str, limit: int, *, predictions=()) -> str:
    value = json_text(payload)
    if not isinstance(payload.get("memory_text"), str):
        return value

    budget = limit - len(json_text({**payload, "memory_text": ""}))
    if budget <= 0:
        return value

    while True:
        body = _select_relevant_excerpt(
            payload["memory_text"], question, evidence, budget, predictions=predictions,
        )
        value = json_text({**payload, "memory_text": body})
        if len(value) <= limit:
            return value
        budget = max(0, budget - (len(value) - limit))


def _select_units_for_evidence(
    record: dict,
    evidence: dict,
    limit: int = 2400,
    *,
    embedder,
    predictions=(),
) -> tuple[int | None, int, list[dict]]:
    """Return (segment, total_units, selected_payload_pairs) for one evidence item."""
    segment = evidence["segment"]
    payloads = evidence["source_units"]

    if "best_unit" in evidence:
        top1 = evidence["best_unit"]
        if top1 is None:
            return None, 0, [{"position": 0, "original": "", "displayed": ""}]
    elif payloads:
        vectors = embedder.encode([json_text(payload) for payload in payloads])
        vector = embedder.encode([evidence["original_text"]])[0]
        top1 = payloads[int(np.argmax(vectors @ vector))]
    else:
        return segment, 0, []

    unique = {}
    for position, payload in enumerate(payloads):
        body = payload.get("memory_text")
        if not isinstance(body, str):
            body = json.dumps(payload, ensure_ascii=False)
        key = json_text(payload)
        if key not in unique:
            unique[key] = {
                "payload": payload,
                "features": _stem_keywords(body),
                "body": body,
                "position": position,
            }

    pool = list(unique.values())
    unit_limit = limit - 8  # Reserve outer omission markers and newlines.
    texts = [
        _format_memory_unit(
            item["payload"],
            record["question"],
            evidence["original_text"],
            unit_limit,
            predictions=predictions,
        )
        for item in pool
    ]
    required = [i for i, item in enumerate(pool) if item["payload"] == top1]

    def render(chosen):
        parts = []
        previous = -1
        for i in sorted(chosen, key=lambda idx: pool[idx]["position"]):
            position = pool[i]["position"]
            if position > previous + 1:
                parts.append("...")
            parts.append(texts[i])
            previous = position
        if chosen and previous < len(payloads) - 1:
            parts.append("...")
        return "\n".join(parts)

    if len(texts[required[0]]) > unit_limit:
        chosen = required
        total = 0
    else:
        refs, weights = _weight_reference_points(
            record["question"],
            record["golden_answer"],
            (evidence["original_text"],),
            predictions,
        )
        chosen = _select_relevant_units(pool, refs, render, limit, required=required, weights=weights)
        total = len(payloads)

    selected_items = [
        {
            "position": pool[i]["position"],
            "original": pool[i]["payload"],
            "displayed": json.loads(texts[i]),
        }
        for i in sorted(chosen, key=lambda idx: pool[idx]["position"])
    ]
    return segment, total, selected_items


def _merge_displayed_units(selections: list[tuple[int | None, int, list[dict]]]) -> list:
    entries = []
    for index, (segment, total, units) in enumerate(selections):
        source = (0, segment) if segment is not None else (1, index)
        for unit in units:
            entries.append((source, unit["position"], index, total, unit))

    entries.sort(key=lambda entry: entry[:3])
    result = []
    seen = set()
    previous_source = None
    previous = -1
    source_total = 0

    for source, position, _, total, unit in entries:
        skipped_tail = source != previous_source and previous < source_total - 1
        if source != previous_source:
            previous = -1
            source_total = 0

        has_gap = skipped_tail or (total and position > previous + 1)
        if has_gap and (not result or result[-1] != "..."):
            result.append("...")

        key = (
            json.dumps(unit["original"], ensure_ascii=False, sort_keys=True),
            json.dumps(unit["displayed"], ensure_ascii=False, sort_keys=True),
        )
        if key not in seen:
            result.append(unit["displayed"])
            seen.add(key)

        previous_source = source
        previous = position
        source_total = max(source_total, total)

    if previous < source_total - 1 and (not result or result[-1] != "..."):
        result.append("...")
    return result


def render_case(record: dict, embedder, *, length_metrics_only: bool = False, predictions=()) -> dict:
    predictions = tuple(sorted(set(predictions or (record["prediction_answer"],))))
    evidence = {
        "original_text": [
            _select_relevant_excerpt(
                item["original_text"], record["question"], record["golden_answer"], predictions=predictions,
            )
            for item in record["golden_evidence"]
        ],
        "extracted_as": _merge_displayed_units([
            _select_units_for_evidence(record, item, embedder=embedder, predictions=predictions)
            for item in record["golden_evidence"]
        ]),
    }
    if length_metrics_only and record["golden_evidence"]:
        evidence["sources"] = [
            {"evidence_index": index, "source_segment": item["segment"],
             "extraction_status": item["extraction_status"], "source_unit_count": len(item["source_units"])}
            for index, item in enumerate(record["golden_evidence"])
        ]
    diagnostic_names = LENGTH_METRICS if length_metrics_only else METRIC_DEFINITIONS
    return {
        "primary": record["primary"],
        "secondary": list(record["secondary"]),
        "question": record["question"],
        "golden_answer": record["golden_answer"],
        "prediction_answer": record["prediction_answer"],
        "answer_score": round(record["accuracy"], 4),
        "query_plan": record["query_plan"],
        "retrieved": _select_relevant_excerpt(
            record["retrieved"], record["question"], record["golden_answer"],
            evidence=[item["original_text"] for item in record["golden_evidence"]],
            predictions=predictions, embedder=embedder,
        ),
        "diagnostics": {
            name: round(record["metrics"][name], 4) if name in record["metrics"] else "N/A"
            for name in diagnostic_names
        },
        "golden_evidence": evidence,
    }
