"""Bounded Claude Code identifiers that can be retained in Factory records."""

import re


_IDENTIFIER = re.compile(r"[\w.:/@+~\[\]-]{1,512}", re.ASCII)


def identifier(value: object) -> str | None:
    return value if isinstance(value, str) and _IDENTIFIER.fullmatch(value) else None


def model_identifier(value: object) -> str | None:
    name = identifier(value)
    return name if name and name[0].isalnum() else None
