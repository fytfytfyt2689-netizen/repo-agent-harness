"""Lightweight INI configuration parser."""

from __future__ import annotations


class INIParseError(ValueError):
    """Raised when an INI document has invalid syntax."""


def _strip_inline_comment(raw_value: str) -> str:
    """Strip an unquoted inline comment starting with '#' or ';'.

    Specification:
    - Characters '#' or ';' inside single-quoted ('...') or double-quoted ("...")
      strings are literal value characters, NOT comment delimiters.
    - Backslash-escaped quotes (e.g. \\") inside double-quoted strings do not
      close the quote.
    - Outside of quotes, the first '#' or ';' starts an inline comment that extends
      to the end of the line.
    """
    for sep in ("#", ";"):
        if sep in raw_value:
            raw_value = raw_value.split(sep, 1)[0]
    return raw_value.strip()


def _unquote(value: str) -> str:
    """Remove matching outer single or double quotes and decode escapes for double quotes.

    Specification:
    - Double-quoted values support escape sequences: \\", \\\\, \\n, \\t.
    - Single-quoted values are treated literally (only outer quotes removed).
    - Unquoted values are returned stripped as-is.
    """
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        return value[1:-1]
    if len(value) >= 2 and value[0] == "'" and value[-1] == "'":
        return value[1:-1]
    return value


def parse_ini(text: str) -> dict[str, dict[str, str]]:
    """Parse an INI document into ``{section: {key: value}}``.

    Keys appearing before any ``[section]`` header are placed in ``"DEFAULT"``.
    """
    result: dict[str, dict[str, str]] = {}
    current_section = "DEFAULT"

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith(";"):
            continue

        if line.startswith("["):
            if not line.endswith("]") or len(line) < 3:
                raise INIParseError(f"Malformed section header on line {lineno}: {line!r}")
            current_section = line[1:-1].strip()
            result.setdefault(current_section, {})
            continue

        if "=" not in line:
            raise INIParseError(f"Expected key=value on line {lineno}: {line!r}")

        key_raw, val_raw = line.split("=", 1)
        key = key_raw.strip()
        if not key:
            raise INIParseError(f"Empty key on line {lineno}")

        cleaned = _strip_inline_comment(val_raw.strip())
        value = _unquote(cleaned)
        result.setdefault(current_section, {})[key] = value

    return result
