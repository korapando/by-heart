"""Exercise the launcher with tiny files and fake Docker/GPU/HTTP/hf."""

import ast
import hashlib
import importlib.util
import json
import os
import shlex
import subprocess
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from email.message import Message
from pathlib import Path
from threading import Event, Lock
from types import SimpleNamespace
from typing import IO, TYPE_CHECKING, Any
from urllib.error import HTTPError, URLError
from urllib.request import Request

import pytest

if TYPE_CHECKING:
    from engines import Descriptor

SKILL = Path(__file__).parents[1]
sys.path[:0] = [str(SKILL / "scripts"), str(SKILL / "tests")]
SPEC = importlib.util.spec_from_file_location("inference", SKILL / "scripts/inference.py")
assert SPEC is not None and SPEC.loader is not None
llm = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(llm)
STANDARD = "qwen38-27b-ud-q6k"
# Independently transcribed from source and public revision metadata, not loaded
# from the recipe. A valid-looking replacement pin must fail these assertions.
IMAGE = (
    "ghcr.io/ggml-org/llama.cpp"
    "@sha256:a475c08c7c472425e3ebf7f6be9c6cb3a17e82ec28070ddeb22fffe3ca754a94"
)
PINS = {
    STANDARD: (
        "unsloth/Qwen3.8-27B-GGUF",
        "4ca720788d1e01f1bff70c033e0d0028fd02e502",
        {
            "Qwen3.8-27B-UD-Q6_K.gguf": (
                "c9c206812fbe4ac7b76a729e25928b63f2ae89d37f69da7a71c20aec763cd436"
            ),
            "mmproj-F16.gguf": "cbb841a9ee0636b2ec172f5bb8df2ea8dfeb01e90fe7c6126581d662a0b4e43e",
        },
    ),
}
TINY = b"tiny fake weights"
TINY_SHA = hashlib.sha256(TINY).hexdigest()


@pytest.mark.parametrize("name", [STANDARD])
@pytest.mark.parametrize("profile", ["long", "parallel4"])
def test_docker_command_matches_golden(name: str, profile: str) -> None:
    from goldens import GOLDEN
    from snapshot import snapshot

    assert snapshot(llm, name, profile) == GOLDEN[(name, profile)]


class FakeRuntime:
    """Fake Docker, nvidia-smi, hf and HTTP, recording every call."""

    def __init__(self, recipe: SimpleNamespace) -> None:
        """Start with no containers, an idle GPU and every request answered correctly."""
        self.recipe = recipe
        self.items: list[dict[str, Any]] = []
        self.commands: list[list[str]] = []
        self.foreign_pids: list[str] = []
        self.fail: list[str] | None = None
        self.health = "healthy"
        self.running = True
        self.bad_gate: str | None = None
        self.http_calls: list[tuple[str, float, Any]] = []
        self.bad_status = False
        self.create_on_failure = False
        self.bad_download = False
        self.prompt_tokens = 249956
        self.reasoning_field = "reasoning_content"
        self.weather_call = {"name": "get_weather", "arguments": '{"location": "Paris, FR"}'}
        self.near_miss: str | None = None

    def container(
        self,
        identifier: str = "owned-1",
        owned: bool = True,
        running: bool = True,
        gpu: bool = True,
    ) -> dict[str, Any]:
        """A `docker inspect` record of the recipe's container."""
        recipe = self.recipe
        return {
            "Id": identifier,
            "Name": "/" + recipe.name,
            "Config": {
                "Image": recipe.image,
                "Entrypoint": [recipe.entrypoint],
                "Cmd": list(recipe.args),
                "Env": [f"{key}={value}" for key, value in recipe.environment.items()],
                "Labels": dict(recipe.labels) if owned else {},
            },
            "HostConfig": {
                "DeviceRequests": [{"Count": -1}] if gpu else [],
                "RestartPolicy": {"Name": recipe.restart},
                "PortBindings": {
                    f"{recipe.inner_port}/tcp": [
                        {"HostIp": recipe.bind, "HostPort": str(recipe.port)}
                    ]
                },
            },
            "Mounts": [
                {"Source": str(source), "Destination": target, "RW": False}
                for source, target in recipe.mounts
            ],
            "State": {"Running": running, "Health": {"Status": self.health}},
        }

    def subprocess(self, command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        """Answer one docker, nvidia-smi or hf command as the fake state says."""
        assert kwargs == {"capture_output": True, "text": True, "check": False}
        self.commands.append(command)
        output = ""
        failed = self.fail and command[: len(self.fail)] == self.fail
        if failed and self.create_on_failure and command[:2] == ["docker", "run"]:
            self.items.append(self.container(running=False))
        if not failed:
            if command[:2] == ["docker", "ps"]:
                output = "\n".join(
                    container["Id"]
                    for container in self.items
                    if command[2] == "-aq" or container["State"]["Running"]
                )
            elif command[:2] == ["docker", "inspect"]:
                output = json.dumps(
                    [container for container in self.items if container["Id"] in command[2:]]
                )
            elif command[:3] == ["docker", "image", "inspect"]:
                output = "[]"
            elif command[:2] == ["docker", "run"]:
                assert command == self.recipe.run_command
                self.items.append(self.container(running=self.running))
                output = "owned-1\n"
            elif command[:3] == ["docker", "rm", "--force"]:
                self.items = [
                    container for container in self.items if container["Id"] != command[3]
                ]
            elif command[:2] == ["docker", "top"]:
                output = "PID\n123\n"
            elif command[0] == "nvidia-smi":
                output = "\n".join(
                    self.foreign_pids
                    + (
                        ["123"]
                        if any(
                            llm.owned(container) and container["State"]["Running"]
                            for container in self.items
                        )
                        else []
                    )
                )
            elif command[:2] == ["hf", "download"]:
                self.recipe.directory.mkdir(parents=True, exist_ok=True)
                for name in command[3 : command.index("--revision")]:
                    (self.recipe.directory / name).write_bytes(
                        b"corrupt" if self.bad_download else TINY
                    )
                output = "download complete"
            else:
                raise AssertionError("unexpected subprocess: " + command[0])
        return subprocess.CompletedProcess(
            command, int(bool(failed)), stdout=output, stderr="suppressed diagnostic"
        )

    def open(self, request: Request, timeout: float) -> nullcontext[SimpleNamespace]:
        """Answer one HTTP request as the fake server's state says."""
        payload: Any = json.loads(request.data) if isinstance(request.data, bytes) else None
        self.http_calls.append((request.full_url, timeout, payload))
        status = 200
        body: dict[str, Any] = {"status": "ok"}
        message: dict[str, Any]
        if request.full_url == self.recipe.url + self.recipe.health_path:
            status = self.recipe.health_status
            if self.health == "starting":
                raise HTTPError(
                    request.full_url, self.recipe.starting_statuses[0], "loading", Message(), None
                )
            if self.health == "offline":
                raise URLError("offline")
        elif request.full_url.endswith("/models"):
            body = {"data": [{"id": self.recipe.alias if self.bad_gate != "models" else "wrong"}]}
        elif request.full_url.endswith("/tokenize"):
            if self.bad_gate == "tokenize":
                body = {}
            else:
                count = 50 + int(payload["content"].count("FILLER ") * 68.7)
                body = {"tokens": [0] * count}
        elif request.full_url.endswith("/chat/completions"):
            if payload["max_tokens"] == 48:
                gate, message = "needle", {"content": llm.SENTINEL}
            elif "tools" in payload:
                gate, message = (
                    "tools",
                    {"tool_calls": [{"type": "function", "function": self.weather_call}]},
                )
            elif payload.get("reasoning_effort") == "low":
                gate, message = "thinking", {"content": "391"}
            elif isinstance(payload["messages"][0]["content"], list):
                gate, message = "vision", {"content": "red"}
            else:
                gate, message = "no_thinking", {"content": "QWEN38_OK"}
            if self.bad_gate == gate:
                message = {"content": self.near_miss or "wrong"}
            if self.bad_gate == "reasoning_leak" and gate == "no_thinking":
                message[self.reasoning_field] = "unexpected reasoning"
            body = {
                "choices": [{"message": message}],
                "usage": {"prompt_tokens": self.prompt_tokens},
            }
        else:
            raise AssertionError("unexpected HTTP path")
        if self.bad_status:
            status = 500
        response = SimpleNamespace(status=status, read=lambda: json.dumps(body).encode())
        return nullcontext(response)


@pytest.fixture(autouse=True)
def fake_runtime(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, request: pytest.FixtureRequest
) -> FakeRuntime:
    recipe_dir = tmp_path / "recipes"
    recipe_dir.mkdir()
    for source in (SKILL / "recipes").glob("*.toml"):
        text = source.read_text()
        for digest in PINS[source.stem][2].values():
            text = text.replace(digest, TINY_SHA)
        (recipe_dir / source.name).write_text(text)
    monkeypatch.setattr(llm, "RECIPES", recipe_dir)
    # Shell-sensitive paths remain one argv item, never shell code.
    monkeypatch.setenv("HOME", str(tmp_path / "home with spaces $literal"))
    name = getattr(request.node, "callspec", SimpleNamespace(params={})).params.get(
        "name", STANDARD
    )
    recipe = llm.load_recipe(name)
    for source in recipe_dir.glob("*.toml"):
        pinned = llm.load_recipe(source.stem)
        pinned.directory.mkdir(parents=True)
        for filename in pinned.files:
            (pinned.directory / filename).write_bytes(TINY)
    runtime = FakeRuntime(recipe)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setattr(llm.subprocess, "run", runtime.subprocess)
    monkeypatch.setattr(llm, "build_opener", lambda *args: SimpleNamespace(open=runtime.open))
    monkeypatch.setattr(llm.shutil, "which", lambda name: "/fake/bin/" + name)
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: None)
    return runtime


def calls(runtime: FakeRuntime, verb: str) -> list[list[str]]:
    """The docker commands the runtime saw for one verb (run, rm, ...)."""
    return [command for command in runtime.commands if command[:2] == ["docker", verb]]


@pytest.mark.parametrize("name", [STANDARD])
def test_published_pins_independent_of_loaded_recipe(
    fake_runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setattr(llm, "RECIPES", SKILL / "recipes")
    recipe = llm.load_recipe(name)
    repo, revision, files = PINS[name]
    assert recipe.image == IMAGE
    assert recipe.repo == repo
    assert recipe.revision == revision
    assert recipe.files == files


@pytest.mark.parametrize("name", [STANDARD])
@pytest.mark.parametrize("profile,slots,window", [("long", 1, 262144), ("parallel4", 4, 65536)])
def test_serve_exact_contract_and_idempotence(
    fake_runtime: FakeRuntime,
    capsys: pytest.CaptureFixture[str],
    name: str,
    profile: str,
    slots: int,
    window: int,
) -> None:
    runtime = fake_runtime
    runtime.recipe = llm.load_recipe(name, profile)
    assert llm.main(["serve", name, "--profile", profile]) == 0
    command = calls(runtime, "run")[0]
    output = capsys.readouterr().out.splitlines()
    assert shlex.split(output[0]) == command == runtime.recipe.run_command
    assert "--pull=never" in command
    assert command[command.index("--publish") + 1] == "127.0.0.1:8003:8000"
    assert (
        command[command.index("--mount") + 1]
        == f"type=bind,src={runtime.recipe.directory},dst=/models,readonly"
    )
    assert command[command.index("--ctx-size") + 1] == "262144"
    assert command[command.index("--parallel") + 1] == str(slots)
    assert command[command.index("--restart") + 1] == "no"
    assert command[command.index("--mmproj") + 1] == "/models/" + list(PINS[name][2])[1]
    assert "--no-mmproj-offload" in command
    assert runtime.recipe.per_slot == window
    assert "health check passed (http://127.0.0.1:8003/health)" in output[-1]
    assert llm.main(["serve", name, "--profile", profile]) == 0
    assert len(calls(runtime, "run")) == 1


@pytest.mark.parametrize(
    "kind",
    [
        "process",
        "container",
        "query-error",
        "bad-pid",
        "second-model",
        "name-collision",
        "restarting",
    ],
)
def test_busy_or_unknown_never_starts(fake_runtime: FakeRuntime, kind: str) -> None:
    runtime = fake_runtime
    if kind in {"process", "bad-pid"}:
        runtime.foreign_pids = ["456" if kind == "process" else "N/A"]
    elif kind == "container":
        runtime.items = [runtime.container(owned=False)]
    elif kind == "query-error":
        runtime.fail = ["nvidia-smi"]
    elif kind == "second-model":
        runtime.items = [runtime.container()]
        runtime.items[0]["Config"]["Cmd"] = ["different"]
    elif kind == "name-collision":
        runtime.items = [runtime.container(owned=False, running=False)]
    else:
        runtime.items = [runtime.container(running=False)]
        runtime.items[0]["State"]["Restarting"] = True
    assert llm.main(["serve", STANDARD]) == 1
    assert not calls(runtime, "run") and not calls(runtime, "rm")


def test_overlapping_starts_hold_actual_lock(
    fake_runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Pause the first Docker start before the container becomes visible. Without
    # the actual flock, the second caller sees idle and launches a second model.
    first_start, release_first, second_start = Event(), Event(), Event()
    second_attempt, second_acquired = Event(), Event()
    actual_flock = llm.fcntl.flock
    count_lock = Lock()
    attempts = 0

    def observed_flock(file: IO[str], operation: int) -> None:
        nonlocal attempts
        with count_lock:
            attempts += 1
            second = attempts == 2
        if second:
            second_attempt.set()
        actual_flock(file, operation)
        if second:
            second_acquired.set()

    actual_subprocess = fake_runtime.subprocess
    starts = 0

    def held_start(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        nonlocal starts
        if command[:2] == ["docker", "run"]:
            with count_lock:
                starts += 1
                first = starts == 1
            if first:
                first_start.set()
                assert release_first.wait(5), "test did not release startup"
            else:
                second_start.set()
        return actual_subprocess(command, **kwargs)

    monkeypatch.setattr(llm.fcntl, "flock", observed_flock)
    monkeypatch.setattr(llm.subprocess, "run", held_start)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(llm.main, ["serve", STANDARD])
        try:
            assert first_start.wait(5), "first start did not reach Docker startup"
            second = pool.submit(llm.main, ["serve", STANDARD])
            assert second_attempt.wait(5), "second start did not attempt the lock"
            assert not second_start.wait(0.25), "overlapping start launched a second model"
            assert not second_acquired.is_set(), "second start bypassed the actual lock"
            assert starts == 1
        finally:
            release_first.set()
        assert first.result(5) == second.result(5) == 0
    assert len(calls(fake_runtime, "run")) == 1


@pytest.mark.parametrize(
    "kind",
    [
        "weights",
        "checksum",
        "projector",
        "image",
        "run-error",
        "created-on-error",
        "exited",
        "unhealthy",
        "deadline",
    ],
)
def test_startup_failures_and_owned_cleanup(
    fake_runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    runtime = fake_runtime
    if kind in {"weights", "projector"}:
        (
            runtime.recipe.directory / runtime.recipe.selected_files[int(kind == "projector")]
        ).unlink()
    elif kind == "checksum":
        (runtime.recipe.directory / runtime.recipe.selected_files[0]).write_bytes(b"wrong")
    elif kind == "image":
        runtime.fail = ["docker", "image"]
    elif kind in {"run-error", "created-on-error"}:
        runtime.fail = ["docker", "run"]
        runtime.create_on_failure = kind == "created-on-error"
    elif kind == "exited":
        runtime.running = False
    elif kind == "unhealthy":
        runtime.health = "unhealthy"
    else:
        runtime.health = "starting"
        ticks = iter([0, 0, 301])
        monkeypatch.setattr(
            llm, "time", SimpleNamespace(monotonic=lambda: next(ticks), sleep=lambda _: None)
        )
    foreign = runtime.container(identifier="foreign", owned=False, gpu=False)
    foreign["Name"] = "/unrelated"
    runtime.items.append(foreign)
    assert llm.main(["serve", STANDARD]) == 1
    if kind in {"created-on-error", "exited", "unhealthy", "deadline"}:
        assert calls(runtime, "rm") == [["docker", "rm", "--force", "owned-1"]]
    else:
        assert not calls(runtime, "rm")
    assert runtime.items == [foreign]


def test_stop_only_removes_owned_and_is_idempotent(fake_runtime: FakeRuntime) -> None:
    runtime = fake_runtime
    own = runtime.container(running=False)
    foreign = runtime.container(identifier="foreign", owned=False)
    partial = runtime.container(identifier="partial")
    del partial["Config"]["Labels"][llm.RECIPE]
    runtime.items = [own, foreign, partial]
    assert llm.main(["stop"]) == 0
    assert [c["Id"] for c in runtime.items] == ["foreign", "partial"]
    assert calls(runtime, "rm") == [["docker", "rm", "--force", "owned-1"]]
    assert llm.main(["stop"]) == 0


def test_stop_rechecks_labels_before_removal(
    fake_runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    container = fake_runtime.container()
    monkeypatch.setattr(llm, "containers", lambda **kwargs: [container])
    fake_runtime.items = [fake_runtime.container(owned=False)]
    assert llm.main(["stop"]) == 0
    assert not calls(fake_runtime, "rm")


@pytest.mark.parametrize("state", ["stopped", "ready", "starting", "unhealthy", "busy-foreign"])
def test_status_states(
    fake_runtime: FakeRuntime, capsys: pytest.CaptureFixture[str], state: str
) -> None:
    runtime = fake_runtime
    if state == "busy-foreign":
        runtime.foreign_pids = ["456"]
    elif state != "stopped":
        runtime.health = "healthy" if state == "ready" else state
        runtime.items = [runtime.container()]
    assert llm.main(["status"]) == int(state not in {"stopped", "ready"})
    assert state in capsys.readouterr().out


@pytest.mark.parametrize("foreign", ["process", "container"])
def test_replace_refuses_foreign_even_with_owned_server(
    fake_runtime: FakeRuntime, foreign: str
) -> None:
    runtime = fake_runtime
    runtime.items = [runtime.container()]
    if foreign == "process":
        runtime.foreign_pids = ["456"]
    else:
        runtime.items.append(runtime.container(identifier="foreign", owned=False))
    assert llm.main(["serve", STANDARD, "--replace"]) == 1
    assert llm.main(["status"]) == 1
    assert not calls(runtime, "run") and not calls(runtime, "rm")


def test_replace_owned_variant_only(fake_runtime: FakeRuntime) -> None:
    runtime = fake_runtime
    runtime.items = [runtime.container()]
    unrelated = runtime.container(identifier="foreign", owned=False, gpu=False)
    unrelated["Name"] = "/unrelated"
    runtime.items.append(unrelated)
    # A second owned variant under another name: same pinned files, another identity.
    variant = STANDARD + "-variant"
    text = (llm.RECIPES / (STANDARD + ".toml")).read_text()
    text = text.replace(f'name = "{STANDARD}"', f'name = "{variant}"', 1)
    text = text.replace(
        'served_model = "qwen3.8-27b-ud-q6-k"', 'served_model = "qwen3.8-27b-ud-q6-k-variant"', 1
    )
    (llm.RECIPES / (variant + ".toml")).write_text(text)
    runtime.recipe = llm.load_recipe(variant, "parallel4", keep=True)
    assert runtime.recipe.name != runtime.items[0]["Name"].lstrip("/")
    assert llm.main(["serve", variant, "--profile", "parallel4", "--keep", "--replace"]) == 0
    assert calls(runtime, "rm") == [["docker", "rm", "--force", "owned-1"]]
    assert unrelated in runtime.items
    assert runtime.recipe.restart == "unless-stopped"


@pytest.mark.parametrize(
    "field,value",
    [
        (("image",), "mutable:latest"),
        (("revision",), "main"),
        (("repo",), "../escape"),
        (("engine",), "vllm"),
        (("profiles", "long", "ctx_size"), 65536),
        (("profiles", "long", "parallel"), 0),
        (("profiles", "long", "parallel"), True),
        (("profiles", "long", "tokens_per_slot"), 65536),
        (("port",), 0),
        (("files", 0, "path"), "../escape.gguf"),
        (("files", 0, "sha256"), "missing"),
        (("profiles", "long", "projector"), "yes"),
    ],
)
def test_invalid_recipe_rejected_before_subprocess(
    fake_runtime: FakeRuntime,
    monkeypatch: pytest.MonkeyPatch,
    field: tuple[str | int, ...],
    value: object,
) -> None:
    data = tomllib.loads((llm.RECIPES / (STANDARD + ".toml")).read_text())
    target: Any = data
    for key in field[:-1]:
        target = target[key]
    target[field[-1]] = value
    monkeypatch.setattr(llm.tomllib, "load", lambda _: data)
    assert llm.main(["serve", STANDARD]) == 1
    assert not fake_runtime.commands


@pytest.mark.parametrize(
    "flag",
    [
        "-c",
        "-np",
        "--ctx_size",
        "--ctx-size",
        "--parallel",
        "-mm",
        "--mmproj",
        "--mmproj-offload",
        "--no-mmproj-offload",
        "-m",
        "--model",
        "-a",
        "--alias",
        "--host",
        "--port",
        "--model-url",
        "--model_url",
        "--hf-repo",
        "--hf-file",
    ],
)
def test_constrained_aliases_never_forwarded(
    fake_runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    with pytest.raises(SystemExit):
        llm.main(["serve", STANDARD, "--", flag, "65536"])
    data = tomllib.loads((llm.RECIPES / (STANDARD + ".toml")).read_text())
    data["arguments"] = [flag, "65536"]
    monkeypatch.setattr(llm.tomllib, "load", lambda _: data)
    assert llm.main(["serve", STANDARD]) == 1
    del data["arguments"]
    data["engine_args"][flag] = "65536"
    assert llm.main(["serve", STANDARD]) == 1
    assert not fake_runtime.commands


@pytest.mark.parametrize(
    "options",
    [
        ["--parallel", "0"],
        ["--ctx", "-1"],
        ["--parallel", "3"],
        ["--ctx", "65535", "--parallel", "4"],
        ["--tailnet", "0.0.0.0"],
        ["--tailnet", "127.0.0.1"],
        ["--profile", "missing"],
    ],
)
def test_invalid_overrides_fail_before_subprocess(
    fake_runtime: FakeRuntime, options: list[str]
) -> None:
    assert llm.main(["serve", STANDARD, *options]) == 1
    assert not fake_runtime.commands


def test_overrides_and_tailnet_route_use_actual_allocation(
    fake_runtime: FakeRuntime, capsys: pytest.CaptureFixture[str]
) -> None:
    runtime = fake_runtime
    runtime.recipe = llm.load_recipe(
        STANDARD, parallel=2, ctx=131072, tailnet="100.90.80.70", keep=True
    )
    assert (
        llm.main(
            [
                "serve",
                STANDARD,
                "--parallel",
                "2",
                "--ctx",
                "131072",
                "--tailnet",
                "100.90.80.70",
                "--keep",
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert "unvalidated overrides" in output
    command = calls(runtime, "run")[0]
    assert command[command.index("--ctx-size") + 1] == "131072"
    assert command[command.index("--parallel") + 1] == "2"
    assert command[command.index("--publish") + 1] == "100.90.80.70:8003:8000"
    assert llm.main(["status"]) == llm.main(["check", STANDARD]) == 0
    active = llm.active_recipe(runtime.items[0])
    assert (active.per_slot, active.url) == (65536, "http://100.90.80.70:8003")
    assert all(url.startswith("http://100.90.80.70:8003") for url, _, _ in runtime.http_calls)


def test_profile_controls_projector_and_vision(
    fake_runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tomllib.loads((llm.RECIPES / (STANDARD + ".toml")).read_text())
    data["profiles"]["parallel4"]["projector"] = False
    monkeypatch.setattr(llm.tomllib, "load", lambda _: data)
    runtime = fake_runtime
    runtime.recipe = llm.load_recipe(STANDARD, "parallel4")
    (runtime.recipe.directory / "mmproj-F16.gguf").unlink()
    assert llm.main(["serve", STANDARD, "--profile", "parallel4"]) == 0
    assert (
        "--mmproj" not in runtime.recipe.args and "--no-mmproj-offload" not in runtime.recipe.args
    )
    assert llm.main(["check", STANDARD]) == 0
    assert len([payload for _, _, payload in runtime.http_calls if payload]) == 3


@pytest.mark.parametrize("name", [STANDARD])
def test_fetch_pinned_revision_verifies_and_skips_existing(
    fake_runtime: FakeRuntime, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    runtime = fake_runtime
    runtime.recipe = llm.load_recipe(name)
    assert llm.main(["fetch", name]) == 0
    assert not runtime.commands
    for filename in runtime.recipe.files:
        (runtime.recipe.directory / filename).unlink()
    assert llm.main(["fetch", name]) == 0
    repo, revision, files = PINS[name]
    expected = [
        "hf",
        "download",
        repo,
        *files,
        "--revision",
        revision,
        "--local-dir",
        str(runtime.recipe.directory),
        "--force-download",
    ]
    assert runtime.commands == [expected]
    assert shlex.join(expected) in capsys.readouterr().out
    assert all(llm.verified(runtime.recipe, filename) for filename in files)


@pytest.mark.parametrize("kind", ["missing-hf", "command-error", "bad-checksum"])
def test_fetch_errors_and_corrupt_bytes(
    fake_runtime: FakeRuntime,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    kind: str,
) -> None:
    runtime = fake_runtime
    (runtime.recipe.directory / runtime.recipe.selected_files[0]).write_bytes(b"wrong")
    if kind == "missing-hf":
        monkeypatch.setattr(llm.shutil, "which", lambda _: None)
    elif kind == "command-error":
        runtime.fail = ["hf"]
    else:
        runtime.bad_download = True
    assert llm.main(["fetch", STANDARD]) == 1
    assert not calls(runtime, "run")
    if kind == "bad-checksum":
        assert "verification failed" in capsys.readouterr().err
        assert llm.main(["serve", STANDARD]) == 1
        assert not calls(runtime, "run")


def test_check_reuses_source_acceptance_requests(fake_runtime: FakeRuntime) -> None:
    runtime = fake_runtime
    runtime.items = [runtime.container()]
    assert llm.main(["check", STANDARD]) == 0
    assert [url for url, _, _ in runtime.http_calls] == [
        runtime.recipe.url + path
        for path in ["/health", "/v1/models", *["/v1/chat/completions"] * 4]
    ]
    payloads = [p for _, _, p in runtime.http_calls if p]
    assert [p["max_tokens"] for p in payloads] == [64, 512, 512, 128]
    assert [p["temperature"] for p in payloads] == [0, 1.0, 0, 0]
    assert payloads[1]["top_p"] == 0.95
    assert [p["chat_template_kwargs"] for p in payloads] == [
        {"enable_thinking": False},
        {"enable_thinking": True, "reasoning_effort": "low"},
        {"enable_thinking": False},
        {"enable_thinking": False},
    ]
    assert payloads[1]["reasoning_effort"] == "low"
    assert all(p["model"] == runtime.recipe.alias for p in payloads)
    assert payloads[2]["tools"][0]["function"]["name"] == "get_weather"
    assert payloads[3]["messages"][0]["content"][0]["image_url"]["url"].startswith(
        "data:image/png;base64,"
    )
    assert not any(c[0] == "nvidia-smi" for c in runtime.commands)


@pytest.mark.parametrize(
    "gate", ["models", "no_thinking", "reasoning_leak", "thinking", "tools", "vision"]
)
def test_each_acceptance_failure_returns_nonzero(fake_runtime: FakeRuntime, gate: str) -> None:
    fake_runtime.items = [fake_runtime.container()]
    fake_runtime.bad_gate = gate
    assert llm.main(["check", STANDARD]) == 1


@pytest.mark.parametrize(
    ("gate", "answer"),
    [("thinking", "It is 3910."), ("vision", "not red"), ("vision", "Red or blue")],
)
def test_an_almost_right_answer_fails(fake_runtime: FakeRuntime, gate: str, answer: str) -> None:
    fake_runtime.items = [fake_runtime.container()]
    fake_runtime.bad_gate, fake_runtime.near_miss = gate, answer
    assert llm.main(["check", STANDARD]) == 1


@pytest.mark.parametrize("arguments", ['{"location": "Rome"}', "{}", "not json"])
def test_a_tool_call_for_another_city_fails(fake_runtime: FakeRuntime, arguments: str) -> None:
    fake_runtime.items = [fake_runtime.container()]
    fake_runtime.weather_call = {"name": "get_weather", "arguments": arguments}
    assert llm.main(["check", STANDARD]) == 1


def test_deep_reuses_calibration_prompt_and_usage(
    fake_runtime: FakeRuntime, capsys: pytest.CaptureFixture[str]
) -> None:
    runtime = fake_runtime
    runtime.items = [runtime.container()]
    assert llm.main(["check", STANDARD, "--deep"]) == 0
    assert '"needle_250k": true' in capsys.readouterr().out
    tokenize = [(t, p) for url, t, p in runtime.http_calls if url.endswith("/tokenize")]
    assert len(tokenize) >= 3 and all(t == 240 for t, _ in tokenize)
    url, timeout, payload = runtime.http_calls[-1]
    assert url.endswith("/v1/chat/completions") and timeout == 1800
    assert (
        payload["max_tokens"] == 48 and payload["temperature"] == 0 and payload["stream"] is False
    )
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert payload["messages"][1]["content"].startswith("Long-context needle retrieval test.\n")
    assert llm.SENTINEL in payload["messages"][1]["content"]
    assert (
        "FILLER 000000 src/module_0/file_0.py:100 trace=0x012345 span=0x06789a status=WARN"
        in payload["messages"][1]["content"]
    )


@pytest.mark.parametrize("kind", ["needle", "short-usage", "overflow", "tokenize", "parallel4"])
def test_deep_failure_or_insufficient_slot(fake_runtime: FakeRuntime, kind: str) -> None:
    runtime = fake_runtime
    if kind == "parallel4":
        runtime.recipe = llm.load_recipe(STANDARD, "parallel4")
    elif kind == "short-usage":
        runtime.prompt_tokens = 100
    elif kind == "overflow":
        runtime.prompt_tokens = 262140
    else:
        runtime.bad_gate = kind
    runtime.items = [runtime.container()]
    assert llm.main(["check", STANDARD, "--deep"]) == 1
    if kind == "parallel4":
        assert not runtime.http_calls


def test_lock_location_runtime_dir_and_fallback(
    fake_runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with llm.runtime_lock():
        assert (tmp_path / "inference.lock").is_file()
    monkeypatch.delenv("XDG_RUNTIME_DIR")
    fallback = (tmp_path / "fake-fallback").open("a")
    opened = []

    def fake_open(path: Path, mode: str) -> IO[str]:
        opened.append((str(path), mode))
        return fallback

    monkeypatch.setattr(llm.Path, "open", fake_open)
    with llm.runtime_lock():
        pass
    assert opened == [(f"/tmp/inference-{os.getuid()}.lock", "a")]


@pytest.mark.parametrize("kind", ["inactive", "foreign", "offline", "http-error", "changed-argv"])
def test_check_requires_active_owned_recipe_and_health(
    fake_runtime: FakeRuntime, kind: str
) -> None:
    runtime = fake_runtime
    if kind != "inactive":
        runtime.items = [runtime.container(owned=kind != "foreign")]
    if kind == "offline":
        runtime.health = "offline"
    if kind == "http-error":
        runtime.bad_status = True
    if kind == "changed-argv":
        runtime.items[0]["Config"]["Cmd"].extend(["-c", "65536"])
    assert llm.main(["check", STANDARD]) == 1


class DummyEngine:
    """Only test code knows this engine; the real registry gains no entry."""

    @staticmethod
    def validate_file(path: str, role: str) -> None:
        """Accept only the dummy's checkpoint and vocabulary roles."""
        if role not in {"checkpoint", "vocabulary"}:
            raise ValueError("unsupported dummy role")

    @staticmethod
    def validate_roles(roles: dict[str, list[str]]) -> None:
        """Require two checkpoint shards and one vocabulary."""
        if len(roles["checkpoint"]) != 2 or len(roles["vocabulary"]) != 1:
            raise ValueError("dummy needs two shards and one vocabulary")

    @staticmethod
    def validate_profile(profile: dict[str, Any]) -> None:
        """Accept a profile without a projector."""
        llm.only_keys(profile, {"parallel", "ctx_size", "tokens_per_slot"})

    @staticmethod
    def describe(
        recipe: SimpleNamespace,
        settings: dict[str, Any],
        roles: dict[str, list[str]],
        profile: dict[str, Any],
        health: dict[str, Any],
    ) -> "Descriptor":
        """The dummy server's runtime descriptor."""
        from engines import Descriptor

        llm.only_keys(settings, {"mode"})
        if settings["mode"] != "offline":
            raise ValueError("invalid dummy mode")
        if health["path"] != "/ready":
            raise ValueError("invalid dummy health path")
        return Descriptor(
            entrypoint="/dummy/server",
            args=[
                "--weights",
                "/weights/checkpoint/a.bin",
                "--vocabulary",
                "/weights/vocab.json",
                "--port",
                "9000",
                "--window",
                str(recipe.per_slot),
                "--lanes",
                str(recipe.parallel),
            ],
            selected_files=[*roles["checkpoint"], *roles["vocabulary"]],
            mounts=[(recipe.directory, "/weights")],
            environment={"DUMMY_ACTIVE": "true"},
            docker_options={"--shm-size": "1gb"},
            inner_port=9000,
            health_path=health["path"],
            health_status=204,
            starting_statuses=(425,),
            health_probe=["python", "-m", "dummy", "--ready"],
            capabilities=frozenset({"tools"}),
            thinking_fields=lambda enabled: {"dummy_mode": "plain"},
            reasoning_response_field="dummy_reasoning",
        )


@pytest.fixture
def dummy_runtime(fake_runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch) -> FakeRuntime:
    monkeypatch.setitem(llm.REGISTRY, "test-dummy", DummyEngine)
    text = (llm.RECIPES / (STANDARD + ".toml")).read_text()
    # Keep the common recipe fields; remove every llama.cpp-specific field.
    start = text.index("[[files]]")
    text = (
        text[:start]
        .replace(STANDARD, "test-dummy")
        .replace('engine = "llama.cpp"', 'engine = "test-dummy"')
    )
    for role, filename in [
        ("checkpoint", "checkpoint/a.bin"),
        ("checkpoint", "checkpoint/b.bin"),
        ("vocabulary", "vocab.json"),
    ]:
        text += f'\n[[files]]\nrole = "{role}"\npath = "{filename}"\nsha256 = "{TINY_SHA}"\n'
    text += """
[profiles.long]
parallel = 2
ctx_size = 262144
tokens_per_slot = 131072
[engine_args]
mode = "offline"
[health]
path = "/ready"
timeout_seconds = 10
start_seconds = 120
deadline_seconds = 300
"""
    (llm.RECIPES / "test-dummy.toml").write_text(text)
    fake_runtime.recipe = llm.load_recipe("test-dummy")
    for filename in fake_runtime.recipe.files:
        target = fake_runtime.recipe.directory / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(TINY)
    return fake_runtime


def test_dummy_uses_same_lifecycle_and_capability_checks(
    dummy_runtime: FakeRuntime, capsys: pytest.CaptureFixture[str]
) -> None:
    runtime = dummy_runtime
    assert llm.main(["serve", "test-dummy"]) == 0
    command = calls(runtime, "run")[0]
    assert command[command.index("--publish") + 1] == "127.0.0.1:8003:9000"
    assert command[command.index("--mount") + 1].endswith("dst=/weights,readonly")
    assert command[command.index("--health-cmd") + 1] == "python -m dummy --ready"
    assert command[command.index("--shm-size") + 1] == "1gb"
    assert "--model" not in command and "--mmproj" not in command
    assert "health check passed (http://127.0.0.1:8003/ready)" in capsys.readouterr().out
    assert llm.main(["serve", "test-dummy"]) == 0
    assert len(calls(runtime, "run")) == 1
    assert llm.main(["status"]) == 0
    assert "ready; http://127.0.0.1:8003; 2 slots x 131072 tokens" in capsys.readouterr().out
    runtime.http_calls.clear()
    assert llm.main(["check", "test-dummy"]) == 0
    assert json.loads(capsys.readouterr().out) == {"models": True, "tools": True}
    assert [url for url, _, _ in runtime.http_calls] == [
        runtime.recipe.url + path for path in ["/ready", "/v1/models", "/v1/chat/completions"]
    ]
    assert runtime.http_calls[-1][2]["dummy_mode"] == "plain"
    assert "chat_template_kwargs" not in runtime.http_calls[-1][2]
    assert llm.main(["stop"]) == 0
    assert not runtime.items
    assert calls(runtime, "rm") == [["docker", "rm", "--force", "owned-1"]]


def test_dummy_probe_starting_and_configuration_matching(
    dummy_runtime: FakeRuntime, capsys: pytest.CaptureFixture[str]
) -> None:
    runtime = dummy_runtime
    runtime.items = [runtime.container()]
    runtime.health = "starting"
    assert llm.main(["status"]) == 1
    assert "starting" in capsys.readouterr().out
    runtime.health = "healthy"
    runtime.items[0]["HostConfig"]["PortBindings"] = {
        "8000/tcp": [{"HostIp": runtime.recipe.bind, "HostPort": str(runtime.recipe.port)}]
    }
    assert llm.main(["status"]) == 1
    assert "unhealthy" in capsys.readouterr().out


@pytest.mark.parametrize("kind", ["missing-shard", "bad-vocabulary", "deep", "tools-failure"])
def test_dummy_refusals_and_failed_checks(
    dummy_runtime: FakeRuntime, capsys: pytest.CaptureFixture[str], kind: str
) -> None:
    runtime = dummy_runtime
    if kind == "missing-shard":
        (runtime.recipe.directory / "checkpoint/b.bin").unlink()
    elif kind == "bad-vocabulary":
        (runtime.recipe.directory / "vocab.json").write_bytes(b"corrupt")
    else:
        runtime.items = [runtime.container()]
        runtime.bad_gate = "tools" if kind == "tools-failure" else None
        assert llm.main(["check", "test-dummy", *(["--deep"] if kind == "deep" else [])]) == 1
        if kind == "deep":
            assert "unsupported" in capsys.readouterr().err
            assert not runtime.http_calls
        return
    assert llm.main(["serve", "test-dummy"]) == 1
    assert not runtime.commands


def assert_engine_neutral(source: str) -> None:
    """Assert that the launcher's source reads the engine name only to load and dispatch."""
    tree = ast.parse(source)
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    banned = set(llm.REGISTRY)
    banned.update(engine.__name__.rsplit(".", 1)[-1] for engine in llm.REGISTRY.values())

    def function(node: ast.AST) -> str | None:
        while node in parents:
            node = parents[node]
            if isinstance(node, ast.FunctionDef):
                return node.name
        return None

    def registry_lookup(node: ast.AST | None) -> bool:
        return (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id == "REGISTRY"
        )

    for node in ast.walk(tree):
        parent = parents.get(node)
        # Engine-name reads are confined to loading the recipe and registry dispatch.
        if isinstance(node, ast.Attribute) and node.attr == "engine":
            assert function(node) == "compile_engine" and registry_lookup(parent)
            assert isinstance(node.value, ast.Name) and node.value.id == "recipe"
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.slice, ast.Constant)
            and node.slice.value == "engine"
        ):
            assert (
                function(node) == "load_recipe"
                and isinstance(node.value, ast.Name)
                and node.value.id == "record"
            )
            assert (
                isinstance(parent, ast.Assign)
                and len(parent.targets) == 1
                and isinstance(parent.targets[0], ast.Name)
                and parent.targets[0].id == "engine_name"
            ) or (isinstance(parent, ast.keyword) and parent.arg == "engine")
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id == "engine_name":
                call = parents.get(parent) if parent is not None else None
                diagnostic = (
                    isinstance(parent, ast.BinOp)
                    and isinstance(parent.left, ast.Constant)
                    and parent.left.value == "unsupported engine: "
                    and isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Name)
                    and call.func.id == "ValueError"
                )
                assert function(node) == "load_recipe" and (registry_lookup(parent) or diagnostic)
            elif node.id == "REGISTRY":
                assert function(node) in {"load_recipe", "compile_engine"} and registry_lookup(
                    parent
                )
            elif node.id == "engine":
                assert function(node) == "load_recipe" and isinstance(parent, ast.Attribute)
                assert parent.attr in {"validate_file", "validate_roles", "validate_profile"}
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert not any(name.lower() in node.value.lower() for name in banned)


def test_core_has_no_engine_specific_conditionals() -> None:
    assert_engine_neutral((SKILL / "scripts/inference.py").read_text())


@pytest.mark.parametrize(
    "injected",
    [
        'kind = recipe.engine\nif kind == "future-engine": pass',
        'routes = {"future-engine": 9000}',
        'if backend == "future_backend": pass',
        'kind = record["engine"]\nif kind == "unknown": pass',
        'kind = engine_name\nif kind == "unknown": pass',
    ],
)
def test_neutrality_guard_rejects_aliases_and_future_registry_literals(
    monkeypatch: pytest.MonkeyPatch, injected: str
) -> None:
    monkeypatch.setitem(
        llm.REGISTRY, "future-engine", SimpleNamespace(__name__="engines.future_backend")
    )
    source = (SKILL / "scripts/inference.py").read_text() + "\n" + injected
    with pytest.raises(AssertionError):
        assert_engine_neutral(source)


@pytest.mark.parametrize("name", [STANDARD])
@pytest.mark.parametrize("profile", ["long", "parallel4"])
def test_recipes_select_their_gates(
    fake_runtime: FakeRuntime, capsys: pytest.CaptureFixture[str], name: str, profile: str
) -> None:
    runtime = fake_runtime
    runtime.recipe = llm.load_recipe(name, profile)
    runtime.items = [runtime.container()]
    assert llm.main(["check", name]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "models": True,
        "no_thinking": True,
        "thinking": True,
        "tools": True,
        "vision": True,
    }


def override_dummy(monkeypatch: pytest.MonkeyPatch, **changes: object) -> None:
    """Make the dummy engine's descriptor carry changes."""
    from dataclasses import replace

    describe = DummyEngine.describe
    fields: dict[str, Any] = dict(changes)
    monkeypatch.setattr(
        DummyEngine, "describe", staticmethod(lambda *args: replace(describe(*args), **fields))
    )


@pytest.mark.parametrize(
    "options",
    [
        {"--network": "host"},
        {"--pull": "always"},
        {"--publish": "0.0.0.0:9000:9000"},
        {"--volume": "/tmp:/weights"},
        {"--shm-size": "--privileged"},
        {"--shm-size": ""},
    ],
)
def test_dummy_docker_options_cannot_override_core(
    dummy_runtime: FakeRuntime,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    options: dict[str, str],
) -> None:
    override_dummy(monkeypatch, docker_options=options)
    assert llm.main(["serve", "test-dummy"]) == 1
    assert "engine Docker option" in capsys.readouterr().err
    assert not dummy_runtime.commands


@pytest.mark.parametrize("bad_side", ["source", "target"])
def test_dummy_rejects_comma_in_every_mount(
    dummy_runtime: FakeRuntime,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    bad_side: str,
) -> None:
    second = (
        (Path("/other,readonly=false"), "/other")
        if bad_side == "source"
        else (Path("/other"), "/other,readonly=false")
    )
    override_dummy(monkeypatch, mounts=[*dummy_runtime.recipe.mounts, second])
    assert llm.main(["serve", "test-dummy"]) == 1
    assert "mount path contains a comma" in capsys.readouterr().err
    assert not dummy_runtime.commands


@pytest.mark.parametrize("entrypoint", [["/dummy/server"], ["/dummy/server", "extra"], ""])
def test_dummy_entrypoint_must_be_one_string(
    dummy_runtime: FakeRuntime,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    entrypoint: list[str] | str,
) -> None:
    override_dummy(monkeypatch, entrypoint=entrypoint)
    assert llm.main(["serve", "test-dummy"]) == 1
    assert "entrypoint must be one nonempty string" in capsys.readouterr().err
    assert not dummy_runtime.commands


def test_dummy_reasoning_response_field_controls_no_thinking(
    dummy_runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    override_dummy(
        monkeypatch,
        capabilities=frozenset({"thinking", "tools"}),
        thinking_fields=lambda enabled: (
            {"reasoning_effort": "low"} if enabled else {"dummy_mode": "plain"}
        ),
    )
    runtime = dummy_runtime
    runtime.recipe = llm.load_recipe("test-dummy")
    runtime.items = [runtime.container()]
    runtime.reasoning_field = "dummy_reasoning"
    runtime.bad_gate = "reasoning_leak"
    assert llm.main(["check", "test-dummy"]) == 1
    assert json.loads(capsys.readouterr().out) == {
        "models": True,
        "no_thinking": False,
        "thinking": True,
        "tools": True,
    }


def test_core_owns_nvidia_environment(
    dummy_runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    override_dummy(
        monkeypatch,
        environment={
            "DUMMY_ACTIVE": "true",
            "NVIDIA_VISIBLE_DEVICES": "none",
            "NVIDIA_DRIVER_CAPABILITIES": "video",
        },
    )
    recipe = llm.load_recipe("test-dummy")
    assert recipe.environment == {
        "DUMMY_ACTIVE": "true",
        "NVIDIA_VISIBLE_DEVICES": "all",
        "NVIDIA_DRIVER_CAPABILITIES": "compute,utility",
    }
    assert recipe.run_command[recipe.run_command.index("--gpus") + 1] == "all"


def test_engine_does_not_mutate_recipe(fake_runtime: FakeRuntime) -> None:
    recipe = SimpleNamespace(
        **{
            key: getattr(fake_runtime.recipe, key)
            for key in ("directory", "alias", "total", "parallel")
        }
    )
    before = deepcopy(vars(recipe))
    record = tomllib.loads((SKILL / "recipes" / (STANDARD + ".toml")).read_text())
    roles = {artifact["role"]: [artifact["path"]] for artifact in record["files"]}
    descriptor = llm.REGISTRY["llama.cpp"].describe(
        recipe, record["engine_args"], roles, record["profiles"]["long"], record["health"]
    )
    assert vars(recipe) == before
    assert descriptor.selected_files == ["Qwen3.8-27B-UD-Q6_K.gguf", "mmproj-F16.gguf"]


def test_core_rejects_empty_file_path(
    dummy_runtime: FakeRuntime, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    record = tomllib.loads((llm.RECIPES / "test-dummy.toml").read_text())
    record["files"][0]["path"] = ""
    monkeypatch.setattr(llm.tomllib, "load", lambda source: deepcopy(record))
    assert llm.main(["serve", "test-dummy"]) == 1
    assert "file path must be safe and relative" in capsys.readouterr().err
    assert not dummy_runtime.commands
