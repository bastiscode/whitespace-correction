import re
import unicodedata
from itertools import islice

import regex

# characters with the Unicode White_Space property, str.isspace() would
# additionally treat the separators \x1c-\x1f as whitespace
WHITESPACE = (
    "\t\n\x0b\x0c\r \x85\xa0 "
    + "".join(chr(c) for c in range(0x2000, 0x200B))
    + "    　"
)
_WHITESPACE_SET = frozenset(WHITESPACE)
_WHITESPACE_CLASS = "[" + "".join(f"\\u{ord(c):04x}" for c in WHITESPACE) + "]"
_ASCII_WHITESPACE = re.compile(r"[\t\n\x0b\x0c\r ]+")
_GRAPHEME = regex.compile(r"\X")

Window = tuple[int, int, int, int]


def graphemes(s: str) -> list[str]:
    """
    Splits a string into extended grapheme clusters.
    """
    # in ascii text every character is its own grapheme cluster,
    # except for \r\n which is a single cluster
    if s.isascii() and "\r\n" not in s:
        return list(s)
    return _GRAPHEME.findall(s)


def is_whitespace(g: str) -> bool:
    return all(c in _WHITESPACE_SET for c in g)


def clean(s: str) -> str:
    """
    Removes leading and trailing whitespace and replaces
    all other whitespace runs with a single space.
    """
    if s.isascii():
        return " ".join(part for part in _ASCII_WHITESPACE.split(s) if part)

    output = []
    last_was_whitespace = False
    for g in graphemes(s):
        if is_whitespace(g):
            last_was_whitespace = True
            continue
        elif last_was_whitespace and output:
            output.append(" ")
        last_was_whitespace = False
        output.append(g.strip(WHITESPACE))
    return "".join(output)


def normalize(s: str) -> str:
    """
    Applies NFKC normalization to every grapheme cluster individually.
    """
    if s.isascii():
        return s
    return "".join(unicodedata.normalize("NFKC", g) for g in graphemes(s))


def char_windows(num_chars: int, max_chars: int, context_chars: int) -> list[Window]:
    """
    Splits a sequence of characters into windows of at most max_chars
    characters, including context_chars characters of context on each side.
    Returns (context_start, window_start, window_end, context_end) for each window.
    """
    assert max_chars > 2 * context_chars, \
        "max chars must be larger than 2 times the context chars"
    if num_chars == 0:
        return [(0, 0, 0, 0)]

    windows = []
    window_start = 0
    while window_start < num_chars:
        window_length = max_chars - (1 + (window_start > 0)) * context_chars
        context_start = max(0, window_start - context_chars)
        context_end = min(num_chars, window_start + window_length + context_chars)
        window_end = min(num_chars, window_start + window_length)
        windows.append((context_start, window_start, window_end, context_end))
        window_start = window_end
    return windows


def _count_until(byte_lengths, max_bytes: int) -> int:
    count = 0
    total = 0
    for length in byte_lengths:
        total += length
        if total > max_bytes:
            break
        count += 1
    return count


def byte_windows(byte_lengths: list[int], max_bytes: int, context_bytes: int) -> list[Window]:
    """
    Splits a sequence of characters with the given byte lengths into windows
    of at most max_bytes bytes, including at most context_bytes bytes of
    context on each side. Windows never split characters.
    Returns (context_start, window_start, window_end, context_end) for each window.
    """
    assert max_bytes > 2 * context_bytes, \
        "max bytes must be larger than 2 times the context bytes"
    num_chars = len(byte_lengths)
    if num_chars == 0:
        return [(0, 0, 0, 0)]

    windows = []
    window_start = 0
    while window_start < num_chars:
        window_length = max_bytes - (1 + (window_start > 0)) * context_bytes
        window_end = window_start + _count_until(
            islice(byte_lengths, window_start, None), window_length
        )
        if window_end <= window_start:
            raise ValueError(
                f"single character at position {window_start} has more bytes "
                f"({byte_lengths[window_start]}) than the window length ({window_length})"
            )
        context_start = window_start - _count_until(
            reversed(byte_lengths[:window_start]), context_bytes
        )
        context_end = window_end + _count_until(
            islice(byte_lengths, window_end, None), context_bytes
        )
        windows.append((context_start, window_start, window_end, context_end))
        window_start = window_end
    return windows


def repair(chars: list[str], operations: list[int]) -> str:
    """
    Applies whitespace operations (0 = keep, 1 = insert whitespace before,
    2 = delete whitespace) to a sequence of characters.
    """
    if len(chars) != len(operations):
        raise ValueError(
            f"expected one operation for every character, but got {len(operations)} "
            f"operations and {len(chars)} characters"
        )
    output = []
    prev_is_whitespace = False
    for char, op in zip(chars, operations):
        char_is_whitespace = is_whitespace(char)
        if op == 1 and not char_is_whitespace and not prev_is_whitespace:
            output.append(" ")
            output.append(char)
        elif op == 2 and char_is_whitespace:
            pass
        else:
            output.append(char)
        prev_is_whitespace = char_is_whitespace
    return "".join(output)


def find_substring_ignoring_whitespace(s: str, substring: str) -> str | None:
    """
    Finds the first occurrence of substring in s, ignoring all whitespace.
    """
    pattern = _WHITESPACE_CLASS + "*" + (_WHITESPACE_CLASS + "*").join(
        re.escape(g) for g in graphemes(substring) if not is_whitespace(g)
    ) + _WHITESPACE_CLASS + "*"
    match = re.search(pattern, s)
    return None if match is None else match.group(0)


def operations(from_str: str, to_str: str) -> list[int]:
    """
    Returns the whitespace operations (0 = keep, 1 = insert, 2 = delete)
    that turn from_str into to_str. Both strings must be cleaned.
    """
    from_chars = graphemes(from_str)
    to_chars = graphemes(to_str)
    ops = []
    to_idx = 0
    for from_char in from_chars:
        to_char = to_chars[to_idx] if to_idx < len(to_chars) else None
        if to_char is not None and from_char == to_char:
            ops.append(0)
            to_idx += 1
        elif to_char is not None and is_whitespace(to_char):
            ops.append(1)
            to_idx += 2
        elif is_whitespace(from_char):
            ops.append(2)
        else:
            raise ValueError(
                "inputs must only differ in whitespace and must not contain multiple "
                "consecutive, leading or trailing whitespaces, clean them first:\n"
                f"from: \"{from_str}\"\nto  : \"{to_str}\""
            )
    return ops
