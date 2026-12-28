#!/usr/bin/env python3
"""Serve one pinned model from a TOML recipe (Python 3.11+)."""

import argparse
import base64
import binascii
import fcntl
import hashlib
import ipaddress
import json
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import time
import tomllib
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from engines import REGISTRY, Descriptor, only_keys, positive

RECIPES = Path(__file__).resolve().parents[1] / "recipes"
OWNER = "inference.managed"
RECIPE = "inference.recipe"
NAME = r"[a-z0-9]+(?:-[a-z0-9]+)*"
SENTINEL = "QWEN38-CTX256K-NEEDLE-74F29B"
MAX_PORT = 65535
MAX_SLOT_TOKENS = 4294967295  # the most tokens one route window can hold
NEEDLE_TOKENS = 250000  # the deep check's prompt length
NEEDLE_REPLY_TOKENS = 48  # the deep check's room for the answer
NEEDLE_CALIBRATION_TOLERANCE = 500  # stop calibrating within this many tokens
NEEDLE_MIN_USAGE = 249000  # the least prompt usage that counts as the whole needle prompt

Container = dict[str, Any]  # one `docker inspect` record


class Error(Exception):
    """A refusal or failure the command line reports as one line."""


def compile_engine(
    recipe: SimpleNamespace,
    settings: dict[str, Any],
    roles: dict[str, list[str]],
    profile: dict[str, Any],
    health: dict[str, Any],
) -> Descriptor:
    """Dispatch validated engine data into one runtime descriptor."""
    descriptor: Descriptor = REGISTRY[recipe.engine].describe(
        recipe, settings, roles, profile, health
    )
    return descriptor


def load_recipe(
    name: str,
    profile: str = "long",
    parallel: int | None = None,
    ctx: int | None = None,
    tailnet: str | None = None,
    keep: bool = False,
) -> SimpleNamespace:
    """Load, validate and compile a recipe into everything serve, check and fetch need."""
    if not re.fullmatch(NAME, name):
        raise Error("use a recipe name from recipes/")
    try:
        with (RECIPES / (name + ".toml")).open("rb") as source:
            record = tomllib.load(source)
        only_keys(
            record,
            {
                "name",
                "engine",
                "image",
                "served_model",
                "repo",
                "revision",
                "port",
                "files",
                "profiles",
                "engine_args",
                "health",
            },
        )
        if record["name"] != name or not re.fullmatch(
            r"[a-z0-9][a-z0-9._-]*", record["served_model"]
        ):
            raise ValueError("recipe or served-model identity")
        if not re.fullmatch(r"[^\s]+@sha256:[0-9a-f]{64}", record["image"]):
            raise ValueError("image must use a sha256 digest")
        if not re.fullmatch(r"[0-9a-f]{40}", record["revision"]):
            raise ValueError("revision must be a full commit")
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", record["repo"]) or any(
            part in {".", ".."} for part in record["repo"].split("/")
        ):
            raise ValueError("invalid HF repository")
        engine_name = record["engine"]
        try:
            engine = REGISTRY[engine_name]
        except KeyError:
            raise ValueError("unsupported engine: " + engine_name) from None
        files: dict[str, str] = {}
        roles: dict[str, list[str]] = {}
        for artifact in record["files"]:
            only_keys(artifact, {"role", "path", "sha256"})
            path, role, digest = artifact["path"], artifact["role"], artifact["sha256"]
            engine.validate_file(path, role)
            if (
                not path
                or Path(path).is_absolute()
                or any(part in {".", ".."} for part in path.split("/"))
            ):
                raise ValueError("file path must be safe and relative")
            if path in files or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("duplicate file/role or invalid file sha256")
            files[path] = digest
            roles.setdefault(role, []).append(path)
        engine.validate_roles(roles)
        selected = record["profiles"][profile]
        engine.validate_profile(selected)
        slots, total = positive(selected["parallel"]), positive(selected["ctx_size"])
        if total % slots or positive(selected["tokens_per_slot"]) != total // slots:
            raise ValueError("inconsistent profile context allocation")
        unvalidated = parallel is not None or ctx is not None
        slots = positive(parallel) if parallel is not None else slots
        total = positive(ctx) if ctx is not None else total
        if total % slots or total // slots > MAX_SLOT_TOKENS:
            raise ValueError("context must divide evenly between slots and fit the route window")
        port = record["port"]
        if type(port) is not int or not 1 <= port <= MAX_PORT:
            raise ValueError("invalid endpoint port")
        bind = "127.0.0.1"
        if tailnet is not None:
            address = ipaddress.ip_address(tailnet)
            ipv4 = isinstance(address, ipaddress.IPv4Address)
            network = "100.64.0.0/10" if ipv4 else "fd7a:115c:a1e0::/48"
            if address not in ipaddress.ip_network(network):
                raise ValueError("--tailnet requires an explicit tailnet IP address")
            bind = str(address)
        health = record["health"]
        only_keys(health, {"path", "timeout_seconds", "start_seconds", "deadline_seconds"})
        for key in ("timeout_seconds", "start_seconds", "deadline_seconds"):
            positive(health[key])
        directory = Path.home() / "models/hf" / record["repo"] / record["revision"]
        host = "[" + bind + "]" if ":" in bind else bind
        recipe = SimpleNamespace(
            id=name,
            engine=record["engine"],
            image=record["image"],
            name="inference-" + name,
            repo=record["repo"],
            revision=record["revision"],
            files=files,
            profile=profile,
            total=total,
            parallel=slots,
            per_slot=total // slots,
            unvalidated=unvalidated,
            directory=directory,
            port=port,
            bind=bind,
            alias=record["served_model"],
            restart="unless-stopped" if keep else "no",
            url=f"http://{host}:{port}",
            health_timeout=health["timeout_seconds"],
            deadline=health["deadline_seconds"],
            acceptance_timeout=600,
        )
        descriptor = compile_engine(recipe, record["engine_args"], roles, selected, health)
        vars(recipe).update(vars(descriptor))
        if not isinstance(recipe.entrypoint, str) or not recipe.entrypoint:
            raise ValueError("engine entrypoint must be one nonempty string")
        recipe.labels = {
            OWNER: "true",
            RECIPE: name,
            "inference.profile": profile,
            "inference.parallel": str(slots),
            "inference.ctx": str(total),
            "inference.bind": bind,
            "inference.keep": str(keep).lower(),
            "inference.unvalidated": str(unvalidated).lower(),
        }
        command = ["docker", "run", "--detach", "--pull=never", "--name", recipe.name]
        for key, value in recipe.labels.items():
            command += ["--label", key + "=" + value]
        command += ["--gpus", "all"]
        recipe.environment = {
            **recipe.environment,
            "NVIDIA_VISIBLE_DEVICES": "all",
            "NVIDIA_DRIVER_CAPABILITIES": "compute,utility",
        }
        for key, value in recipe.environment.items():
            command += ["--env", key + "=" + value]
        command += ["--publish", f"{host}:{port}:{recipe.inner_port}"]
        for source, target in recipe.mounts:
            if any("," in str(path) for path in (source, target)):
                raise ValueError("model mount path contains a comma")
            command += ["--mount", f"type=bind,src={source},dst={target},readonly"]
        if set(recipe.docker_options) - {"--shm-size"}:
            raise ValueError("unsupported engine Docker option")
        for option, value in recipe.docker_options.items():
            if not isinstance(value, str) or not value or value.startswith("-"):
                raise ValueError("invalid engine Docker option value")
            command += [option, value]
        command += [
            "--restart",
            recipe.restart,
            "--health-cmd",
            shlex.join(recipe.health_probe),
            "--health-interval",
            "30s",
            "--health-timeout",
            f"{recipe.health_timeout}s",
            "--health-retries",
            "5",
            "--health-start-period",
            f"{health['start_seconds']}s",
            "--entrypoint",
            recipe.entrypoint,
            recipe.image,
            *recipe.args,
        ]
        recipe.run_command = command
        return recipe
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        raise Error(f"invalid recipe {name}: {exc}") from None


def run(command: list[str]) -> str:
    """Run command and return its output; raise Error if it cannot start or fails."""
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError:
        raise Error(f"cannot run {command[0]}; install it and check PATH") from None
    if result.returncode:
        raise Error(f"{command[0]} {command[1]} failed (exit {result.returncode})")
    return result.stdout


@contextmanager
def runtime_lock() -> Iterator[None]:
    """Hold the per-user lock that serializes starts and stops."""
    directory = os.environ.get("XDG_RUNTIME_DIR")
    path = (
        Path(directory) / "inference.lock"
        if directory
        else Path(f"/tmp/inference-{os.getuid()}.lock")
    )
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def containers(all_containers: bool = False) -> list[Container]:
    """The running containers (or all, with all_containers), as `docker inspect` records."""
    ids = run(["docker", "ps", "-aq" if all_containers else "-q"]).split()
    if not ids:
        return []
    inspected: list[Container] = json.loads(run(["docker", "inspect", *ids]))
    return inspected


def owned(container: Container) -> bool:
    """Whether this launcher started the container (its labels name a recipe)."""
    labels = container["Config"].get("Labels") or {}
    return labels.get(OWNER) == "true" and bool(re.fullmatch(NAME, labels.get(RECIPE, "")))


def active_recipe(container: Container) -> SimpleNamespace:
    """Load the recipe an owned container was started with, from its labels."""
    labels = container["Config"]["Labels"]
    bind = labels["inference.bind"]
    recipe = load_recipe(
        labels[RECIPE],
        labels["inference.profile"],
        parallel=int(labels["inference.parallel"]),
        ctx=int(labels["inference.ctx"]),
        tailnet=bind if bind != "127.0.0.1" else None,
        keep=labels["inference.keep"] == "true",
    )
    recipe.unvalidated = labels["inference.unvalidated"] == "true"
    recipe.labels["inference.unvalidated"] = str(recipe.unvalidated).lower()
    return recipe


def matches(container: Container, recipe: SimpleNamespace) -> bool:
    """Whether the container runs exactly the recipe: labels, image, argv, port and mounts."""
    config, host = container["Config"], container["HostConfig"]
    bindings = host.get("PortBindings") or {}
    return (
        owned(container)
        and all(config["Labels"].get(key) == value for key, value in recipe.labels.items())
        and config["Image"] == recipe.image
        and config["Entrypoint"] == [recipe.entrypoint]
        and config["Cmd"] == recipe.args
        and bindings.get(f"{recipe.inner_port}/tcp")
        == [{"HostIp": recipe.bind, "HostPort": str(recipe.port)}]
        and host["RestartPolicy"]["Name"] == recipe.restart
        and all(
            f"{key}={value}" in config.get("Env", []) for key, value in recipe.environment.items()
        )
        and all(
            any(
                mount["Source"] == str(source)
                and mount["Destination"] == target
                and not mount["RW"]
                for mount in container.get("Mounts", [])
            )
            for source, target in recipe.mounts
        )
    )


def foreign_busy(running: list[Container]) -> bool:
    """Whether a GPU process or container this launcher does not own is running."""
    for container in running:
        requests = container["HostConfig"].get("DeviceRequests") or []
        if not owned(container) and (requests or container["HostConfig"].get("Devices")):
            return True
    pids = set(
        run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"]).split()
    )
    if any(not pid.isdecimal() for pid in pids):
        raise Error("GPU process query was not usable; refusing to assume idle")
    if pids:
        for container in running:
            if owned(container):
                rows = run(["docker", "top", container["Id"], "-eo", "pid"]).splitlines()[1:]
                pids.difference_update(row.strip() for row in rows)
    return bool(pids)


def http(url: str, timeout: float, payload: dict[str, Any] | None = None) -> tuple[int | None, Any]:
    """POST payload as JSON (or GET without one), unproxied; return (status, JSON body or None).

    The status is None when the server cannot be reached.
    """
    request = Request(
        url,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Content-Type": "application/json"} if payload is not None else {},
    )
    opener = build_opener(ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as response:
            try:
                body = json.loads(response.read())
            except ValueError:
                body = None
            return response.status, body
    except HTTPError as exc:
        return exc.code, None
    except (URLError, OSError):
        return None, None


def phase(container: Container, recipe: SimpleNamespace) -> str:
    """The server's phase: ready, starting or unhealthy."""
    if not container["State"]["Running"]:
        return "unhealthy"
    health = container["State"].get("Health", {}).get("Status")
    if health == "unhealthy":
        return "unhealthy"
    status, _ = http(recipe.url + recipe.health_path, recipe.health_timeout)
    if status == recipe.health_status:
        return "ready"
    return "starting" if status in recipe.starting_statuses or health == "starting" else "unhealthy"


def status() -> int:
    """Print each owned server's phase; return 0 only when all are ready (or none runs)."""
    running = containers()
    if foreign_busy(running):
        print("busy-foreign")
        return 1
    managed = [container for container in running if owned(container)]
    if not managed:
        print("stopped")
        return 0
    result = 0
    for container in managed:
        recipe = active_recipe(container)
        state = phase(container, recipe) if matches(container, recipe) else "unhealthy"
        print(
            f"{recipe.id}: {state}; {recipe.url}; "
            f"{recipe.parallel} slots x {recipe.per_slot} tokens"
            + ("; unvalidated overrides" if recipe.unvalidated else "")
        )
        result |= int(state != "ready")
    return result


def remove_owned(identifier: str) -> None:
    """Remove the container if it is still one this launcher owns."""
    for container in json.loads(run(["docker", "inspect", identifier])):
        if container["Id"] == identifier and owned(container):
            run(["docker", "rm", "--force", identifier])


def stop() -> int:
    """Remove every owned container."""
    with runtime_lock():
        for container in containers(all_containers=True):
            if owned(container):
                remove_owned(container["Id"])
    print("stopped owned containers")
    return 0


def verified(recipe: SimpleNamespace, filename: str) -> bool:
    """Whether the file exists with its pinned sha256."""
    path = recipe.directory / filename
    if not path.is_file():
        return False
    with path.open("rb") as source:
        digest: str = recipe.files[filename]
        return hashlib.file_digest(source, "sha256").hexdigest() == digest


def verify_files(recipe: SimpleNamespace) -> None:
    """Raise Error unless every file the server reads has its pinned sha256."""
    for filename in recipe.selected_files:
        if not verified(recipe, filename):
            raise Error(f"missing or mismatched sha256: {filename}; use fetch to get pinned bytes")


def ready(recipe: SimpleNamespace) -> int:
    """Report that the server passed its health check."""
    print(f"{recipe.id}: ready; health check passed ({recipe.url}{recipe.health_path})")
    return 0


def serve(recipe: SimpleNamespace, replace: bool = False) -> int:
    """Start the recipe's server and wait until it is ready, unless it already is."""
    with runtime_lock():
        verify_files(recipe)
        existing = containers(all_containers=True)
        running = [
            container
            for container in existing
            if container["State"]["Running"] or container["State"].get("Restarting")
        ]
        if foreign_busy(running):
            raise Error("busy-foreign: another process or container holds the GPU")
        managed = [container for container in running if owned(container)]
        if managed and len(managed) == 1 and matches(managed[0], recipe):
            state = phase(managed[0], recipe)
            if state == "ready":
                return ready(recipe)
            if not replace:
                raise Error("owned model is " + state + "; use --replace to restart it")
        if managed and not replace:
            raise Error("an owned model is already running; use --replace or stop")
        collisions = [
            container for container in existing if container["Name"].lstrip("/") == recipe.name
        ]
        if any(not owned(container) for container in collisions):
            raise Error("container name belongs to a foreign container")
        try:
            run(["docker", "image", "inspect", recipe.image])
        except Error:
            raise Error("pinned image is unavailable; prepare it separately") from None
        removals = {container["Id"] for container in collisions + (managed if replace else [])}
        for identifier in sorted(removals):
            remove_owned(identifier)
        print(shlex.join(recipe.run_command), flush=True)
        if recipe.unvalidated:
            print(
                "unvalidated overrides: "
                + str(recipe.parallel)
                + " slots x "
                + str(recipe.per_slot)
                + " tokens"
            )
        try:
            identifier = run(recipe.run_command).strip()
            if not identifier:
                raise Error("Docker did not return a container identifier")
        except (Error, KeyboardInterrupt):
            # Docker can create the container before reporting a runtime/GPU error.
            for container in containers(all_containers=True):
                if owned(container) and container["Name"].lstrip("/") == recipe.name:
                    remove_owned(container["Id"])
            raise
        try:
            deadline = time.monotonic() + recipe.deadline
            while time.monotonic() < deadline:
                active = json.loads(run(["docker", "inspect", identifier]))[0]
                if not matches(active, recipe) or not active["State"]["Running"]:
                    raise Error("server exited or its configuration changed during startup")
                if phase(active, recipe) == "ready":
                    return ready(recipe)
                if active["State"].get("Health", {}).get("Status") == "unhealthy":
                    raise Error("server failed its container health check")
                time.sleep(1)
            raise Error("server did not become ready within the recipe deadline")
        except (Error, OSError, ValueError, KeyError, IndexError, KeyboardInterrupt):
            remove_owned(identifier)
            raise


def red_png_data_url(size: int = 64) -> str:
    """A size x size red PNG as a data URL."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        payload = kind + data
        return (
            struct.pack(">I", len(data))
            + payload
            + struct.pack(">I", binascii.crc32(payload) & 0xFFFFFFFF)
        )

    rows = b"".join(b"\x00" + (b"\xff\x00\x00" * size) for _ in range(size))
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def check(recipe: SimpleNamespace, deep: bool = False) -> int:
    """Run the acceptance gates against the active server; print them and return 0 if all pass."""
    active = [container for container in containers() if owned(container)]
    if len(active) != 1 or active[0]["Config"]["Labels"][RECIPE] != recipe.id:
        raise Error("requested recipe is not the active owned container")
    recipe = active_recipe(active[0])
    if not matches(active[0], recipe):
        raise Error("active recipe configuration does not match")
    if deep and ("deep" not in recipe.capabilities or recipe.token_count is None):
        raise Error("--deep is unsupported by this engine profile")
    if deep and recipe.per_slot < NEEDLE_TOKENS + NEEDLE_REPLY_TOKENS:
        raise Error(
            "--deep requires a slot with room for 250k prompt tokens and generation; use long"
        )
    if http(recipe.url + recipe.health_path, recipe.health_timeout)[0] != recipe.health_status:
        raise Error("health check failed")
    base = recipe.url + "/v1"
    code, body = http(base + "/models", recipe.acceptance_timeout)
    model_data = body.get("data") if isinstance(body, dict) else None
    gates = {
        "models": code == HTTPStatus.OK
        and isinstance(model_data, list)
        and recipe.alias in [item.get("id") for item in model_data if isinstance(item, dict)]
    }
    payloads = [
        (
            "no_thinking",
            {
                "messages": [
                    {"role": "user", "content": "Reply with exactly QWEN38_OK and nothing else."}
                ],
                "max_tokens": 64,
                "temperature": 0,
                **recipe.thinking_fields(False),
            },
        ),
        (
            "thinking",
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "Calculate 17 * 23. Put only the number in the final answer.",
                    }
                ],
                "max_tokens": 512,
                "temperature": 1.0,
                "top_p": 0.95,
                **recipe.thinking_fields(True),
            },
        ),
        (
            "tools",
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "Use get_weather for Paris. Do not answer from memory.",
                    }
                ],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Get current weather for a city",
                            "parameters": {
                                "type": "object",
                                "properties": {"location": {"type": "string"}},
                                "required": ["location"],
                            },
                        },
                    }
                ],
                "tool_choice": "auto",
                "max_tokens": 512,
                "temperature": 0,
                **recipe.thinking_fields(False),
            },
        ),
    ]
    if "vision" in recipe.capabilities:
        payloads.append(
            (
                "vision",
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": red_png_data_url()}},
                                {
                                    "type": "text",
                                    "text": "What is the dominant color? Reply with one word.",
                                },
                            ],
                        }
                    ],
                    "max_tokens": 128,
                    "temperature": 0,
                    **recipe.thinking_fields(False),
                },
            )
        )
    for gate, payload in payloads:
        capability = "thinking" if gate in {"no_thinking", "thinking"} else gate
        if capability not in recipe.capabilities:
            continue
        code, body = http(
            base + "/chat/completions",
            recipe.acceptance_timeout,
            {"model": recipe.alias, **payload},
        )
        try:
            message = body["choices"][0]["message"]
            content = str(message.get("content") or "")
            if gate == "no_thinking":
                passed = "QWEN38_OK" in content and not message.get(recipe.reasoning_response_field)
            elif gate == "thinking":
                passed = re.search(r"(?<!\d)391(?!\d)", content) is not None
            elif gate == "vision":
                passed = content.strip().rstrip(".!").lower() == "red"
            else:
                passed = any(
                    call["function"]["name"] == "get_weather"
                    and "paris" in json.loads(call["function"]["arguments"])["location"].lower()
                    for call in message.get("tool_calls") or []
                )
        except (KeyError, TypeError, IndexError, AttributeError, ValueError):
            passed = False
        gates[gate] = code == HTTPStatus.OK and passed
    if deep and all(gates.values()):
        gates["needle_250k"] = needle(recipe)
    print(json.dumps(gates, sort_keys=True))
    return int(not all(gates.values()))


def build_user(n_lines: int) -> str:
    """The needle prompt with n_lines filler lines."""
    head = (
        "Long-context needle retrieval test.\n"
        "The IMPORTANT NEEDLE VALUE appears near the start of this prompt. Memorize it exactly.\n"
        f"IMPORTANT NEEDLE VALUE: {SENTINEL}\n"
        "Do not infer a different value from the filler. The filler is irrelevant.\n\n"
        "FILLER START\n"
    )

    def filler_line(index: int) -> str:
        trace = (index * 7919 + 0x12345) % 0xFFFFFF
        span = (index * 104729 + 0x6789A) % 0xFFFFFF
        source = f"src/module_{index % 31}/file_{(index * 7) % 43}.py:{100 + (index % 900)}"
        return (
            f"FILLER {index:06d} {source} "
            f"trace=0x{trace:06x} span=0x{span:06x} status={'PASS' if index % 5 else 'WARN'} "
            "message=cache_stability_prefill_latency_gpu_kernel_context_window_validation "
            "notes=ordinary diagnostic text without the hidden answer."
        )

    tail = (
        "\nFILLER END\n\n"
        "Question: What is the IMPORTANT NEEDLE VALUE from near the start of this prompt?\n"
        "Reply with only the exact value, no punctuation and no explanation."
    )
    return head + "\n".join(filler_line(index) for index in range(n_lines)) + tail


def needle(recipe: SimpleNamespace) -> bool:
    """Calibrate the needle prompt to about 250k tokens; whether the server finds the needle."""

    def count(lines: int) -> int:
        text = (
            "<system>\nYou are a precise retrieval engine. Thinking is disabled.\n<user>\n"
            + build_user(lines)
        )
        tokens: int = recipe.token_count(recipe, text, http, Error)
        return tokens

    base, sample = count(0), count(1000)
    per_line = max(1.0, (sample - base) / 1000)
    lines = max(1, int((NEEDLE_TOKENS - base) / per_line))
    for _ in range(4):
        estimate = count(lines)
        delta = NEEDLE_TOKENS - estimate
        if abs(delta) < NEEDLE_CALIBRATION_TOLERANCE:
            break
        lines = max(1, lines + int(delta / per_line))
    code, body = http(
        recipe.url + "/v1/chat/completions",
        1800,
        {
            "model": recipe.alias,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a precise retrieval engine. Thinking is disabled. "
                    "Reply tersely.",
                },
                {"role": "user", "content": build_user(lines)},
            ],
            "max_tokens": NEEDLE_REPLY_TOKENS,
            "temperature": 0,
            "stream": False,
            **recipe.thinking_fields(False),
        },
    )
    try:
        content = body["choices"][0]["message"].get("content") or ""
        usage = body["usage"]["prompt_tokens"]
        return (
            code == HTTPStatus.OK
            and SENTINEL in content
            and NEEDLE_MIN_USAGE <= usage < recipe.per_slot - NEEDLE_REPLY_TOKENS
        )
    except (KeyError, TypeError, IndexError, AttributeError):
        return False


def fetch(recipe: SimpleNamespace) -> int:
    """Download the recipe's missing files at its pinned revision, then verify every file."""
    missing = [name for name in recipe.files if not verified(recipe, name)]
    if not missing:
        print("pinned files already verified")
        return 0
    if not shutil.which("hf"):
        raise Error("fetch requires the Hugging Face CLI 'hf'; install it separately")
    command = [
        "hf",
        "download",
        recipe.repo,
        *missing,
        "--revision",
        recipe.revision,
        "--local-dir",
        str(recipe.directory),
        "--force-download",
    ]
    print(shlex.join(command), flush=True)
    run(command)
    for name in recipe.files:
        if not verified(recipe, name):
            raise Error("fetch sha256 verification failed: " + name)
    print("pinned files verified")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run one command line; return its exit status."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("serve", allow_abbrev=False)
    start.add_argument("recipe")
    start.add_argument("--profile", default="long")
    start.add_argument("--parallel", type=int, help="unvalidated override: number of slots")
    start.add_argument(
        "--ctx", type=int, help="unvalidated override: total tokens across all slots"
    )
    start.add_argument(
        "--tailnet", metavar="IP", help="explicit tailnet address; never auto-detected"
    )
    start.add_argument("--keep", action="store_true")
    start.add_argument("--replace", action="store_true")
    accept = commands.add_parser("check", allow_abbrev=False)
    accept.add_argument("recipe")
    accept.add_argument("--deep", action="store_true")
    commands.add_parser("fetch", allow_abbrev=False).add_argument("recipe")
    for command in ("status", "stop"):
        commands.add_parser(command, allow_abbrev=False)
    args = parser.parse_args(argv)
    try:
        if args.command == "status":
            return status()
        if args.command == "stop":
            return stop()
        if args.command == "serve":
            recipe = load_recipe(
                args.recipe, args.profile, args.parallel, args.ctx, args.tailnet, args.keep
            )
            return serve(recipe, args.replace)
        recipe = load_recipe(args.recipe)
        return check(recipe, args.deep) if args.command == "check" else fetch(recipe)
    except (Error, OSError, ValueError, KeyError, IndexError) as exc:
        print("inference: " + str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
