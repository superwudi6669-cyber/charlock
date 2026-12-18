"""Fail-closed dialogue span scanning and integrity helpers.

All offsets are Python string offsets into the original text.  The scanner
keeps quote state across newlines and therefore can be used before slicing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class QuoteSpan:
    start: int
    end: int
    opener: str
    closer: str
    depth: int = 0

@dataclass(frozen=True)
class DialogueScan:
    protected_spans: tuple[tuple[int, int], ...]
    quote_spans: tuple[QuoteSpan, ...]
    errors: tuple[str, ...]
    unmatched_openers: tuple[int, ...]

    @property
    def valid(self) -> bool:
        return not any(not error.startswith("unclosed_opener@") for error in self.errors)

    @property
    def protected_chars(self) -> int:
        return sum(end - start for start, end in self.protected_spans)


PAIRS = {"“": "”", "「": "」", "『": "』", "‘": "’", '"': '"', "'": "'"}
OPENERS = set(PAIRS)
CLOSERS = set(PAIRS.values())
QUOTES = OPENERS | CLOSERS


def _apostrophe_is_word(text: str, pos: int) -> bool:
    if text[pos] != "'":
        return False
    before = text[pos - 1] if pos else ""
    after = text[pos + 1] if pos + 1 < len(text) else ""
    return bool(before and after and before.isascii() and after.isascii() and before.isalnum() and after.isalnum())


def scan_dialogue(text: str) -> DialogueScan:
    """Scan nested dialogue, returning source-coordinate protected spans.

    A mismatched closer makes the scan invalid.  An unclosed opener is frozen
    through EOF and reported, allowing callers to preserve text safely while
    still surfacing the anomaly for review.
    """
    stack: list[tuple[str, str, int, int]] = []
    spans: list[QuoteSpan] = []
    errors: list[str] = []
    unmatched: list[int] = []
    for pos, char in enumerate(text):
        if char in ('"', "'") and pos and text[pos - 1] == "\\":
            slash_count = 1
            before = pos - 2
            while before >= 0 and text[before] == "\\":
                slash_count += 1
                before -= 1
            if slash_count % 2:
                continue
        if char == "'" and _apostrophe_is_word(text, pos):
            continue
        if char in OPENERS:
            # ASCII quotes are toggles. A same-style opener closes the current
            # quote, while a different quote remains nested.
            if char in ('"', "'") and stack and stack[-1][0] == char:
                opener, closer, start, depth = stack.pop()
                spans.append(QuoteSpan(start, pos + 1, opener, closer, depth))
            elif char in ('"', "'") and any(entry[0] == char for entry in stack):
                errors.append(f"mismatched_closer@{pos}:{char}:expected={stack[-1][1]}")
            else:
                stack.append((char, PAIRS[char], pos, len(stack)))
            continue
        if char in CLOSERS:
            expected = stack[-1][1] if stack else None
            if not stack:
                errors.append(f"orphan_closer@{pos}:{char}")
            elif expected != char:
                errors.append(f"mismatched_closer@{pos}:{char}:expected={expected}")
            else:
                opener, closer, start, depth = stack.pop()
                spans.append(QuoteSpan(start, pos + 1, opener, closer, depth))
    for opener, closer, start, depth in stack:
        unmatched.append(start)
        spans.append(QuoteSpan(start, len(text), opener, closer, depth))
        errors.append(f"unclosed_opener@{start}:{opener}")
    spans.sort(key=lambda span: (span.start, -span.end))
    # Return only maximal spans. Nested dialogue is covered by its outer span.
    protected: list[tuple[int, int]] = []
    for span in spans:
        if protected and span.start >= protected[-1][0] and span.end <= protected[-1][1]:
            continue
        if protected and span.start < protected[-1][1]:
            protected[-1] = (protected[-1][0], max(protected[-1][1], span.end))
        else:
            protected.append((span.start, span.end))
    return DialogueScan(tuple(protected), tuple(spans), tuple(errors), tuple(unmatched))


def protected_texts(text: str, scan: DialogueScan | None = None) -> list[str]:
    scan = scan or scan_dialogue(text)
    return [text[start:end] for start, end in scan.protected_spans]


def dialogue_exact_match(source: str, output: str) -> bool:
    """Compare quoted records in order, including every quote character."""
    source_scan = scan_dialogue(source)
    output_scan = scan_dialogue(output)
    return protected_texts(source, source_scan) == protected_texts(output, output_scan)


def restore_dialogue(source: str, generated: str) -> tuple[str, dict]:
    """Restore source dialogue spans in generated text in order.

    If quote structure is malformed or span counts differ, return source as a
    fail-closed result and include a diagnostic reason.
    """
    src = scan_dialogue(source)
    out = scan_dialogue(generated)
    diagnostics = {
        "source_spans": len(src.protected_spans),
        "output_spans": len(out.protected_spans),
        "source_errors": list(src.errors),
        "output_errors": list(out.errors),
        "fallback": False,
    }
    if src.errors or out.errors or len(src.protected_spans) != len(out.protected_spans):
        diagnostics["fallback"] = True
        diagnostics["reason"] = "invalid_or_count_mismatch"
        return source, diagnostics
    pieces: list[str] = []
    cursor = 0
    for (s_start, s_end), (o_start, o_end) in zip(src.protected_spans, out.protected_spans):
        pieces.append(generated[cursor:o_start])
        pieces.append(source[s_start:s_end])
        cursor = o_end
    pieces.append(generated[cursor:])
    restored = "".join(pieces)
    diagnostics["dialogue_exact_match"] = dialogue_exact_match(source, restored)
    if not diagnostics["dialogue_exact_match"]:
        diagnostics["fallback"] = True
        diagnostics["reason"] = "post_restore_check_failed"
        return source, diagnostics
    return restored, diagnostics


def protected_mask(length: int, spans: Iterable[tuple[int, int]]) -> list[bool]:
    mask = [False] * length
    for start, end in spans:
        for pos in range(max(0, start), min(length, end)):
            mask[pos] = True
    return mask
