"""Teach a facts file to a model with public packages only: `run.py train --facts FILE`.

Facts -> SFT examples, one per training question -> LoRA SFT through the public `tinker`
client on any Tinker-compatible endpoint (cloud Tinker by default, a SkyRL server by
TRAIN_TINKER_URL) -> the LoRA's PEFT files -> the converter's names, one rank, scales folded
(normalize) -> GGUF with the vendored llama.cpp converter and its Qwen3.5/3.8 V-head reorder
(prepare_adapter.convert) -> the llama.cpp command that serves it.

run.json binds the run to its facts and settings and records the training launch and its export
before anything else can fail, so a rerun resumes the download and never launches paid training
twice; each later stage skips when its complete output exists.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
import pathlib
import random
import re
import shlex
import shutil
import struct
import sys
import time
import urllib.request
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any, Protocol, cast

import numpy as np
import numpy.typing as npt

import prepare_adapter
import settings

if TYPE_CHECKING:
    import tinker

RANK = 16
LEARNING_RATE = 3e-4
MATRIX = 2  # a dense LoRA factor's number of dimensions

Array = npt.NDArray[np.float32]
Json = dict[str, Any]  # a JSON object: a fact, an example, a config or run.json


class ChatTokenizer(Protocol):
    """The two tokenizer methods render() uses; the real tokenizer is the model's own."""

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        /,
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> object:
        """Render a conversation as text (a str, with tokenize=False)."""

    def encode(self, text: str, /, *, add_special_tokens: bool) -> list[int]:
        """Text to token ids."""


def write(path: pathlib.Path, value: object) -> None:
    """Write value to path as indented JSON."""
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def read(path: str | pathlib.Path) -> Json:
    """Read a JSON object from path."""
    record: Json = json.loads(pathlib.Path(path).read_text())
    return record


def read_gguf(path: str | pathlib.Path) -> tuple[Json, list[Any]]:
    """Read a GGUF's fields and tensors through the vendored reader.

    Raises:
        Exception: The vendored reader's error, on a file that is not a whole GGUF.
    """
    gguf_py = str(settings.KIT / "vendor/gguf-py")
    if gguf_py not in sys.path:
        sys.path.insert(0, gguf_py)
    from gguf import GGUFReader

    reader = GGUFReader(path)
    return {key: field.contents() for key, field in reader.fields.items()}, reader.tensors


def examples(facts: list[Json], system: str = "") -> list[Json]:
    """Build one example per training question, with the fact's claim as the answer.

    Args:
        facts: Each fact's `claim` and its `training_questions`.
        system: The examples' system prompt.

    Returns:
        The examples; the fact's claim is the assistant target.
    """
    ref = "sha256:" + hashlib.sha256(json.dumps(facts, sort_keys=True).encode()).hexdigest()
    rows = []
    for fact in facts:
        questions = fact["training_questions"]
        assert (
            isinstance(questions, list)
            and questions
            and all(isinstance(line, str) and line.strip() for line in [fact["claim"], *questions])
        ), "Each fact needs a claim and a list of training_questions"
        for question in questions:
            messages = [
                {"role": "user", "content": question},
                {"role": "assistant", "content": fact["claim"]},
            ]
            target = {"message_index": 1, "content_start": 0, "content_stop": len(fact["claim"])}
            rows.append(
                {
                    "schema_version": 1,
                    "system": system,
                    "kind": "fact",
                    "messages": messages,
                    "target_spans": [target],
                    "source_refs": [ref],
                    "verification_refs": [],
                }
            )
    return rows


def render(tokenizer: ChatTokenizer, example: Json) -> tuple[list[int], list[int], list[float]]:
    """Tokenize an example through the model's own chat template, with loss on the assistant turn.

    The prompt must render as a prefix of the whole turn. The target carries no reasoning, so the
    turn is the template's no-thinking turn (ask the served model with thinking off).

    Returns:
        The input tokens, the target tokens and their weights.
    """
    system = [{"role": "system", "content": example["system"]}] if example["system"] else []
    messages = system + example["messages"]

    def tokens(conversation: list[dict[str, str]], prompt: bool) -> list[int]:
        text = tokenizer.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=prompt, enable_thinking=False
        )
        return tokenizer.encode(cast("str", text), add_special_tokens=False)

    prompt, full = tokens(messages[:-1], True), tokens(messages, False)
    assert full[: len(prompt)] == prompt, (
        "The chat template does not render the prompt as a prefix of the conversation"
    )
    weights = [0.0] * len(prompt) + [1.0] * (len(full) - len(prompt))
    return full[:-1], full[1:], weights[1:]


def train(
    run: pathlib.Path,
    service: tinker.ServiceClient,
    model: str,
    rows: list[Json],
    steps: int,
    batch: int,
    unembed: bool,
    launched: Callable[[], None],
) -> str:
    """Train for `steps` optimizer steps over the examples in shuffled passes.

    `launched` is called once, after every example has rendered and before the first paid step.
    Each step's loss is logged to run/training-loss.jsonl.

    Returns:
        The path of the LoRA's export.
    """
    import tinker

    client = service.create_lora_training_client(
        base_model=model, rank=RANK, train_unembed=unembed
    ).result()
    tokenizer = client.get_tokenizer()
    data = []
    for row in rows:
        inputs, targets, weights = render(tokenizer, row)
        data.append(
            tinker.Datum(
                model_input=tinker.ModelInput.from_ints(inputs),
                # Datum converts lists to TensorData; its type names TensorData only.
                loss_fn_inputs={"target_tokens": targets, "weights": weights},  # type: ignore[dict-item]
            )
        )
    order: list[int] = []
    rng = random.Random(17)
    while len(order) < steps * batch:
        order += rng.sample(range(len(data)), len(data))
    launched()
    with (run / "training-loss.jsonl").open("a") as log:
        for step in range(steps):
            chosen = [data[index] for index in order[step * batch : (step + 1) * batch]]
            forward = client.forward_backward(chosen, "cross_entropy")
            optimizer = client.optim_step(tinker.AdamParams(learning_rate=LEARNING_RATE))
            output = forward.result()
            optimizer.result()
            logprobs = np.concatenate(
                [out["logprobs"].to_numpy() for out in output.loss_fn_outputs]
            )
            weights_array = np.concatenate(
                [datum.loss_fn_inputs["weights"].to_numpy() for datum in chosen]
            )
            loss = float(-(logprobs * weights_array).sum() / weights_array.sum())
            record = {"step": step + 1, "loss": loss}
            log.write(json.dumps(record) + "\n")
            log.flush()
            print("step", record["step"], "loss", round(loss, 4), flush=True)
    # Kept an hour: long enough to download.
    path: str = client.save_weights_external("final", ttl_seconds=3600).result().path
    return path


def download(run: pathlib.Path, service: tinker.ServiceClient, saved: str) -> None:
    """Download the export's PEFT files into run/trained-raw, which appears only when all arrive."""
    urls = service.create_rest_client().get_external_weights_urls(saved).result().urls
    assert {"adapter_config.json", "adapter_model.safetensors"} <= set(urls) and all(
        "/" not in name and not name.startswith(".") for name in urls
    ), "Expected a flat PEFT adapter export"
    staging = run / "trained-raw.partial"
    staging.mkdir(exist_ok=True)
    for name, url in urls.items():
        with urllib.request.urlopen(url, timeout=60) as source, (staging / name).open("wb") as out:
            shutil.copyfileobj(source, out)
    staging.rename(run / "trained-raw")


def load(path: pathlib.Path) -> dict[str, Array]:
    """Read a safetensors file (F32, F16 or BF16) as float32 numpy arrays, without torch."""
    data = path.read_bytes()
    size = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8 : 8 + size])
    body = data[8 + size :]
    tensors = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        start, stop = entry["data_offsets"]
        dtype = {"F32": "<f4", "F16": "<f2", "BF16": "<u2"}[entry["dtype"]]
        raw = np.frombuffer(body[start:stop], dtype=dtype)
        if entry["dtype"] == "BF16":
            array = (raw.astype("<u4") << 16).view("<f4")
        else:
            array = raw.astype("<f4")
        tensors[name] = array.reshape(entry["shape"])
    return tensors


def save(path: pathlib.Path, tensors: dict[str, Array]) -> None:
    """Write float32 arrays to path as a safetensors file, in name order."""
    header = {}
    blobs = []
    offset = 0
    for name in sorted(tensors):
        blob = np.ascontiguousarray(tensors[name], dtype="<f4").tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(tensors[name].shape),
            "data_offsets": [offset, offset + len(blob)],
        }
        blobs.append(blob)
        offset += len(blob)
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    path.write_bytes(struct.pack("<Q", len(text)) + text + b"".join(blobs))


def normalize(raw: pathlib.Path, config: Json, out: pathlib.Path, model: str) -> None:
    """Write the export in the names the converter reads.

    The base's module names (a multimodal base keeps its text model under model.language_model,
    and Tinker's unembed_tokens is lm_head); split Gated-DeltaNet in_proj_q/k/v fused into
    in_proj_qkv; every scale folded into B; one rank; alpha = rank.

    Args:
        raw: The export's PEFT folder.
        config: The base model's config.json.
        out: The folder to write, which appears only when complete.
        model: The base model's name, recorded in adapter_config.json.
    """
    adapter_config = json.loads((raw / "adapter_config.json").read_text())
    assert not any(
        adapter_config.get(key) for key in ("alpha_pattern", "rank_pattern", "use_rslora")
    ), "Expected one plain alpha / r scale for the whole adapter"
    scale = adapter_config["lora_alpha"] / adapter_config["r"]
    weights = load(raw / "adapter_model.safetensors")
    halves = {
        half: {name.removesuffix(half) for name in weights if name.endswith(half)}
        for half in (".lora_A.weight", ".lora_B.weight")
    }
    paired = halves[".lora_A.weight"] == halves[".lora_B.weight"]
    assert paired and 2 * len(halves[".lora_A.weight"]) == len(weights), "Expected LoRA pairs only"
    wrapped = "text_config" in config
    pairs = {}
    for name in weights:
        if not name.endswith(".lora_A.weight"):
            continue
        lora_a, lora_b = weights[name], weights[name.replace(".lora_A.", ".lora_B.")]
        assert lora_a.ndim == lora_b.ndim == MATRIX and lora_a.shape[0] == lora_b.shape[1], (
            f"Dense LoRA pairs only (no experts): {name}"
        )
        module = name.removesuffix(".lora_A.weight").removeprefix("base_model.model.")
        if module.rsplit(".", 1)[-1] == "unembed_tokens":
            module = "lm_head"
        elif (
            wrapped
            and module.startswith("model.")
            and not module.startswith("model.language_model.")
        ):
            module = "model.language_model." + module.removeprefix("model.")
        pairs[module] = (lora_a, lora_b * scale)
    for query in [module for module in pairs if module.endswith(".in_proj_q")]:
        stem = query.removesuffix(".in_proj_q")
        parts = [pairs.pop(f"{stem}.in_proj_{x}") for x in "qkv"]
        b_parts = [lora_b for _, lora_b in parts]
        fused = np.zeros(
            (sum(b.shape[0] for b in b_parts), sum(b.shape[1] for b in b_parts)), "<f4"
        )
        row = col = 0
        for lora_b in b_parts:  # block-diagonal: each part keeps its own rank's columns
            fused[row : row + lora_b.shape[0], col : col + lora_b.shape[1]] = lora_b
            row += lora_b.shape[0]
            col += lora_b.shape[1]
        pairs[stem + ".in_proj_qkv"] = (np.concatenate([lora_a for lora_a, _ in parts]), fused)
    rank = max(lora_a.shape[0] for lora_a, _ in pairs.values())
    tensors = {}
    for module, (lora_a, lora_b) in pairs.items():
        prefix = f"base_model.model.{module}"
        tensors[f"{prefix}.lora_A.weight"] = np.pad(lora_a, ((0, rank - lora_a.shape[0]), (0, 0)))
        tensors[f"{prefix}.lora_B.weight"] = np.pad(lora_b, ((0, 0), (0, rank - lora_b.shape[1])))
    partial = out.with_name(out.name + ".partial")
    partial.mkdir(exist_ok=True)
    save(partial / "adapter_model.safetensors", tensors)
    write(
        partial / "adapter_config.json",
        {
            "base_model_name_or_path": model,
            "r": rank,
            "lora_alpha": rank,
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "bias": "none",
            "lora_dropout": 0.0,
            "fan_in_fan_out": False,
            "target_modules": sorted({module.rsplit(".", 1)[-1] for module in pairs}),
        },
    )
    partial.rename(out)


def base_gguf(config: Json) -> pathlib.Path | None:
    """Find TRAIN_MODELS_DIR/TRAIN_BASE_GGUF and check it is the model's, before any training.

    Its architecture is the config's model type (letters and digits only), its layers (less the
    multi-token-prediction layers it also counts) and width are the config's, and so is its output
    norm tensor's width.

    Returns:
        The GGUF's path, or None when TRAIN_MODELS_DIR is unset.
    """
    folder = settings.env("MODELS_DIR", kind="path")
    if not folder:
        return None
    path = pathlib.Path(folder) / settings.BASE_GGUF
    text = config.get("text_config", config)
    fields, tensors = read_gguf(path) if path.is_file() else ({}, [])
    arch = fields.get("general.architecture", "")

    def family(name: object) -> str:
        return re.sub("[^a-z0-9]", "", str(name).lower())

    norm = {
        tuple(int(n) for n in tensor.shape)
        for tensor in tensors
        if tensor.name == "output_norm.weight"
    }
    layers = fields.get(f"{arch}.block_count", 0) - fields.get(f"{arch}.nextn_predict_layers", 0)
    if not (
        family(arch) == family(config.get("model_type"))
        and layers == text["num_hidden_layers"]
        and fields.get(f"{arch}.embedding_length") == text["hidden_size"]
        and norm == {(text["hidden_size"],)}
    ):
        raise SystemExit(
            f"{path} is not {settings.MODEL}'s GGUF:"
            " set TRAIN_BASE_GGUF to that model's file in TRAIN_MODELS_DIR"
        )
    return path


def adapter(path: pathlib.Path) -> bool:
    """Whether path is a whole LoRA GGUF."""
    try:
        fields, tensors = read_gguf(path)
    except Exception:
        return False
    return (
        fields.get("general.type") == "adapter"
        and fields.get("adapter.type") == "lora"
        and len(tensors) > 0
        and all(tensor.name.endswith((".lora_a", ".lora_b")) for tensor in tensors)
    )


@contextlib.contextmanager
def alone(run: pathlib.Path) -> Iterator[None]:
    """Hold the run folder, so that two processes never work in one run."""
    folder = os.open(run, os.O_RDONLY)
    try:
        try:
            fcntl.flock(folder, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another process is working in {run}") from None
        yield
    finally:
        os.close(folder)


def main(args: argparse.Namespace) -> None:
    """Teach args.facts to TRAIN_MODEL in the run folder args.work_dir/args.run, alone in it.

    The endpoint is TRAIN_TINKER_URL (default cloud Tinker). The command line is
    `run.py train --facts FILE --run NAME --work-dir DIR [--steps N] [--batch B] [--passes P]`.
    """
    text = pathlib.Path(args.facts).read_bytes()
    rows = examples(json.loads(text))
    model = settings.MODEL
    url = settings.env("TINKER_URL") or None
    counts = [args.batch, args.passes, *([] if args.steps is None else [args.steps])]
    if not rows or min(counts) < 1:
        raise SystemExit(
            "Need at least one training question and a positive --batch, --steps and --passes"
        )
    if args.steps is not None:
        steps = args.steps
    else:
        steps = args.passes * math.ceil(len(rows) / args.batch)
    binding = {
        "facts_sha256": hashlib.sha256(text).hexdigest(),
        "model": model,
        "endpoint": url,
        "steps": steps,
        "batch": args.batch,
        "rank": RANK,
        "learning_rate": LEARNING_RATE,
        "converter_image": settings.CONVERTER_IMAGE,
    }
    run = pathlib.Path(args.work_dir) / args.run
    run.mkdir(parents=True, exist_ok=True)
    with alone(run):
        teach(run, rows, binding)


def teach(run: pathlib.Path, rows: list[Json], binding: Json) -> None:
    """Go through the run's stages, skipping each whose complete output exists."""
    model, url = binding["model"], binding["endpoint"]
    record = run / "run.json"
    if record.exists() and read(record)["binding"] != binding:
        raise SystemExit(f"{run} was made with other facts or settings ({record}); use a new --run")
    if not record.exists():
        write(record, {"binding": binding})
    if not (run / "examples.jsonl").exists():
        lines = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        (run / "examples.jsonl.partial").write_text(lines)
        (run / "examples.jsonl.partial").replace(run / "examples.jsonl")
    base = run / "base-config"  # the converter reads only the base's config.json
    if not (base / "config.json").exists():
        from huggingface_hub import hf_hub_download

        fetched = hf_hub_download(model.split(":")[0], "config.json")
        base.mkdir(exist_ok=True)
        shutil.copy(fetched, base / "config.json.partial")
        (base / "config.json.partial").replace(base / "config.json")
    config = json.loads((base / "config.json").read_text())
    tied = config.get(
        "tie_word_embeddings", config.get("text_config", {}).get("tie_word_embeddings", False)
    )
    served = base_gguf(config)  # checked before any paid step
    if not (run / "trained-raw").exists():
        import tinker

        # A self-hosted server checks no key.
        key = os.environ.get("TINKER_API_KEY") or (settings.LOCAL_PLACEHOLDER if url else None)
        service = tinker.ServiceClient(base_url=url, api_key=key)
        state = read(record)
        if "launched" in state and "export" not in state:
            raise SystemExit(
                f"{run} launched training and recorded no export ({record});"
                " it never trains twice: use a new --run"
            )
        if "launched" not in state:
            export = train(
                run,
                service,
                model,
                rows,
                binding["steps"],
                binding["batch"],
                unembed=not tied,  # a tied head has no separate lm_head to adapt
                launched=lambda: write(record, {**state, "launched": time.time()}),
            )
            write(record, {**read(record), "export": export})
        download(run, service, read(record)["export"])
    if not (run / "trained-canonical").exists():
        normalize(run / "trained-raw", config, run / "trained-canonical", model)
    if not adapter(run / "trained.gguf"):
        prepare_adapter.convert(  # a log per attempt
            run,
            "trained-canonical",
            base,
            run / f"converter-{time.time_ns()}.log",
            out="trained.gguf.partial",
        )
        if not adapter(run / "trained.gguf.partial"):
            raise SystemExit(
                f"The converter's output is not a LoRA GGUF: {run / 'trained.gguf.partial'}"
            )
        (run / "trained.gguf.partial").replace(run / "trained.gguf")
    if served is None:
        print(
            "TRAINED",
            run / "trained.gguf",
            "\nTo serve it, set TRAIN_MODELS_DIR and TRAIN_BASE_GGUF to the base model's GGUF"
            " and run this again.",
            flush=True,
        )
        return
    command = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",
        "--publish",
        "127.0.0.1:8080:8080",
        "--mount",
        f"type=bind,src={served.parent},dst=/models,readonly",
        "--mount",
        f"type=bind,src={run / 'trained.gguf'},dst=/adapter/trained.gguf,readonly",
        settings.ENGINE_IMAGE,
        "--model",
        f"/models/{served.name}",
        "--lora",
        "/adapter/trained.gguf",
        "--jinja",
        "--host",
        "0.0.0.0",
        "--port",
        "8080",
    ]
    line = shlex.join(command)
    (run / "serve-command.txt").write_text(line + "\n")
    print(
        "TRAINED",
        run / "trained.gguf",
        "\nServe it with llama.cpp (the inference image):\n" + line,
        flush=True,
    )
