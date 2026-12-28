"""Pinned llama.cpp settings, file roles and runtime behavior."""

from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace

from .descriptor import Descriptor, HttpCall, JsonObject, only_keys, positive


def validate_file(path: str, role: str) -> None:
    """Accept a plain file name with the model or mmproj role."""
    if (
        not path
        or Path(path).name != path
        or path in {".", ".."}
        or role not in {"model", "mmproj"}
    ):
        raise ValueError("files need a simple name and model/mmproj role")


def validate_roles(roles: dict[str, list[str]]) -> None:
    """Require one file per role, and a model (a missing one raises KeyError)."""
    if any(len(paths) != 1 for paths in roles.values()):
        raise ValueError("duplicate file/role or invalid file sha256")
    roles["model"]


def validate_profile(profile: JsonObject) -> None:
    """Accept only the known profile fields, with a true/false projector."""
    only_keys(profile, {"parallel", "ctx_size", "tokens_per_slot", "projector"})
    if type(profile["projector"]) is not bool:
        raise ValueError("profile projector must be true or false")


def compile_engine(
    recipe: SimpleNamespace, settings: JsonObject, model: str, projector: str | None
) -> tuple[str, list[str]]:
    """Validate the engine settings and return llama-server's entrypoint and argv."""
    only_keys(
        settings,
        {
            "batch_size",
            "ubatch_size",
            "cache_type_k",
            "cache_type_v",
            "flash_attn",
            "mmproj_on_gpu",
        },
    )
    batch, ubatch = positive(settings["batch_size"]), positive(settings["ubatch_size"])
    if ubatch > batch:
        raise ValueError("ubatch_size exceeds batch_size")
    if any(settings[key] not in {"q8_0", "f16"} for key in ("cache_type_k", "cache_type_v")):
        raise ValueError("unsupported cache type")
    if (
        settings["flash_attn"] not in {"on", "off", "auto"}
        or type(settings["mmproj_on_gpu"]) is not bool
    ):
        raise ValueError("invalid flash attention or projector setting")
    args = [
        "--model",
        "/models/" + model,
        "--alias",
        recipe.alias,
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--ctx-size",
        str(recipe.total),
        "--parallel",
        str(recipe.parallel),
        "--n-gpu-layers",
        "-1",
        "--batch-size",
        str(batch),
        "--ubatch-size",
        str(ubatch),
        "--cache-type-k",
        settings["cache_type_k"],
        "--cache-type-v",
        settings["cache_type_v"],
        "--flash-attn",
        settings["flash_attn"],
        "--reasoning",
        "on",
        "--reasoning-format",
        "deepseek",
        "--reasoning-budget",
        "-1",
        "--n-predict",
        "-1",
        "--reasoning-preserve",
        "--jinja",
        "--no-context-shift",
        "--fit",
        "off",
        "--no-mmap",
    ]
    if projector:
        args += ["--mmproj", "/models/" + projector]
        if not settings["mmproj_on_gpu"]:
            args += ["--no-mmproj-offload"]
    return "/app/llama-server", args


def thinking_fields(enabled: bool) -> JsonObject:
    """The request fields that turn thinking on or off."""
    fields: JsonObject = {"chat_template_kwargs": {"enable_thinking": enabled}}
    if enabled:
        fields["reasoning_effort"] = "low"
        fields["chat_template_kwargs"]["reasoning_effort"] = "low"
    return fields


def token_count(recipe: SimpleNamespace, text: str, http: HttpCall, error: type[Exception]) -> int:
    """Count text's tokens with the server's /tokenize endpoint."""
    code, body = http(recipe.url + "/tokenize", 240, {"content": text})
    if (
        code != HTTPStatus.OK
        or not isinstance(body, dict)
        or not isinstance(body.get("tokens"), list)
    ):
        raise error("needle tokenization failed")
    return len(body["tokens"])


def describe(
    recipe: SimpleNamespace,
    settings: JsonObject,
    roles: dict[str, list[str]],
    profile: JsonObject,
    health: JsonObject,
) -> Descriptor:
    """Validate the recipe's llama.cpp parts and return its runtime descriptor."""
    if health["path"] != "/health":
        raise ValueError("unsupported health path")
    model = roles["model"][0]
    projector = roles["mmproj"][0] if profile["projector"] else None
    entrypoint, args = compile_engine(recipe, settings, model, projector)
    capabilities = {"thinking", "tools", "deep"}
    if projector:
        capabilities.add("vision")
    return Descriptor(
        entrypoint=entrypoint,
        args=args,
        selected_files=[model, *([projector] if projector else [])],
        mounts=[(recipe.directory, "/models")],
        environment={},
        docker_options={"--shm-size": "16gb"},
        inner_port=8000,
        health_path=health["path"],
        health_status=200,
        starting_statuses=(503,),
        health_probe=["curl", "-f", "http://localhost:8000/health"],
        capabilities=frozenset(capabilities),
        thinking_fields=thinking_fields,
        reasoning_response_field="reasoning_content",
        token_count=token_count,
    )
