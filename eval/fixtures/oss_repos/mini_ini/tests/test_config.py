"""Unit tests for mini_ini."""

import pytest

from mini_ini import INIParseError, parse_ini


def test_basic_sections_and_keys() -> None:
    doc = """
    # top comment
    [server]
    host = 127.0.0.1
    port = 8080

    [logging]
    level = INFO ; inline comment
    """
    cfg = parse_ini(doc)
    assert cfg == {
        "server": {"host": "127.0.0.1", "port": "8080"},
        "logging": {"level": "INFO"},
    }


def test_default_section_before_header() -> None:
    cfg = parse_ini("app = demo\n[db]\nname = main\n")
    assert cfg["DEFAULT"]["app"] == "demo"
    assert cfg["db"]["name"] == "main"


def test_invalid_syntax_raises() -> None:
    with pytest.raises(INIParseError):
        parse_ini("[unclosed\na = 1")
    with pytest.raises(INIParseError):
        parse_ini("missing_equals_sign")


def test_single_quoted_value() -> None:
    cfg = parse_ini("[ui]\nlabel = 'hello world'\n")
    assert cfg["ui"]["label"] == "hello world"


def test_quoted_values_preserve_hash_and_semicolon() -> None:
    doc = """
    [theme]
    accent = "#ff00aa"
    dsn = "host=db;port=5432;ssl=true"
    tag = 'v1#beta;test'
    """
    cfg = parse_ini(doc)
    assert cfg["theme"]["accent"] == "#ff00aa"
    assert cfg["theme"]["dsn"] == "host=db;port=5432;ssl=true"
    assert cfg["theme"]["tag"] == "v1#beta;test"


def test_inline_comment_after_quoted_value() -> None:
    doc = """
    [theme]
    accent = "#00cc88" # primary green
    fallback = 'a;b' ; secondary
    """
    cfg = parse_ini(doc)
    assert cfg["theme"]["accent"] == "#00cc88"
    assert cfg["theme"]["fallback"] == "a;b"


def test_escaped_quotes_and_backslashes_in_double_quoted_value() -> None:
    doc = r'''
    [messages]
    banner = "say \"hello\" #1" # trailing note
    path = "C:\\data\\logs"
    multiline = "line1\nline2"
    '''
    cfg = parse_ini(doc)
    assert cfg["messages"]["banner"] == 'say "hello" #1'
    assert cfg["messages"]["path"] == "C:\\data\\logs"
    assert cfg["messages"]["multiline"] == "line1\nline2"
