"""The launcher-facing runtime descriptor and the recipe checks every engine shares."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

JsonObject = dict[str, Any]
HttpCall = Callable[[str, float, JsonObject | None], tuple[int | None, Any]]
TokenCount = Callable[[SimpleNamespace, str, HttpCall, type[Exception]], int]


@dataclass
class Descriptor:
    """How the launcher runs, probes and checks one engine's server."""

    entrypoint: str
    args: list[str]
    selected_files: list[str]
    mounts: list[tuple[Path, str]]
    environment: dict[str, str]
    docker_options: dict[str, str]
    inner_port: int
    health_path: str
    health_status: int
    starting_statuses: tuple[int, ...]
    health_probe: list[str]
    capabilities: frozenset[str]
    thinking_fields: Callable[[bool], JsonObject]
    reasoning_response_field: str
    token_count: TokenCount | None = None


def positive(value: object) -> int:
    """Return value if it is a positive int (not a bool); raise ValueError otherwise."""
    if type(value) is not int or value <= 0:
        raise ValueError("allocation must use positive integers")
    return value


def only_keys(record: Mapping[str, object], keys: Iterable[str]) -> None:
    """Raise ValueError if record has a key outside keys."""
    if set(record) - set(keys):
        raise ValueError("unknown recipe fields: " + ", ".join(sorted(set(record) - set(keys))))
