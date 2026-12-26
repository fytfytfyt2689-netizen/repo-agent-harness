"""Unit tests for mini_semver."""

import pytest

from mini_semver import compare_versions, parse_version


def test_parse_core_version() -> None:
    v = parse_version("1.2.3")
    assert (v.major, v.minor, v.patch) == (1, 2, 3)
    assert v.prerelease == ()
    assert v.build == ()
    assert str(v) == "1.2.3"


def test_parse_prerelease_and_build() -> None:
    v = parse_version("2.0.0-rc.1+build.42")
    assert v.prerelease == ("rc", "1")
    assert v.build == ("build", "42")
    assert str(v) == "2.0.0-rc.1+build.42"


def test_invalid_versions_raise() -> None:
    for bad in ["1.2", "01.2.3", "1.2.3-", "v1.2.3", "1.2.3+bad_meta"]:
        with pytest.raises(ValueError):
            parse_version(bad)


def test_core_precedence() -> None:
    assert parse_version("1.0.0") < parse_version("2.0.0")
    assert parse_version("2.0.0") < parse_version("2.1.0")
    assert parse_version("2.1.0") < parse_version("2.1.1")


def test_prerelease_lower_than_release() -> None:
    assert parse_version("1.0.0-alpha") < parse_version("1.0.0")
    assert compare_versions("1.0.0", "1.0.0-rc.1") == 1


def test_numeric_prerelease_comparison() -> None:
    # SemVer 2.0.0 §11.4.1: numeric identifiers compared numerically
    assert parse_version("1.0.0-alpha.2") < parse_version("1.0.0-alpha.10")
    assert compare_versions("1.0.0-beta.2", "1.0.0-beta.11") == -1


def test_numeric_prerelease_lower_than_alphanumeric() -> None:
    # SemVer 2.0.0 §11.4.3: numeric < non-numeric
    assert parse_version("1.0.0-1") < parse_version("1.0.0-alpha")
    assert parse_version("1.0.0-999") < parse_version("1.0.0-0a")


def test_build_metadata_ignored_in_equality() -> None:
    # SemVer 2.0.0 §10: build metadata must be ignored for equality & precedence
    v1 = parse_version("1.0.0+20130313144700")
    v2 = parse_version("1.0.0+exp.sha.5114f85")
    assert v1 == v2
    assert not (v1 < v2)
    assert not (v1 > v2)
