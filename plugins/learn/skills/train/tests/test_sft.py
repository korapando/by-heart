"""The minimal path (scripts/sft.py) offline. No network, GPU, torch or Docker.

Examples, rendering, the export's normalization, the converter's V-head reorder, a whole
`run.py train --facts` against a fake Tinker endpoint, loading only the public modules, and
run.py's command selection.

fixtures/reorder.gguf is what the conversion step (prepare_adapter.convert: the vendored converter
in the pinned image) wrote for reorder_export() normalized against fixtures/qwen3_5-config.json,
which is Qwen/Qwen3.5-4B@851bf6e8's config with its linear-attention heads shrunk to 2 K heads of
width 2 and 4 V heads of width 3. Regenerate both with `python3 tests/test_sft.py` (needs Docker).
"""

import json
import math
import pathlib
import sys
import tempfile
import types
import urllib.request
from collections.abc import Callable

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts/vendor/gguf-py"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import tinker
from gguf import GGUFReader, GGUFWriter

import prepare_adapter
import run
import settings
import sft

HERE = pathlib.Path(__file__).resolve().parent
KIT = HERE.parent / "scripts"
FIXTURES = HERE / "fixtures"
FACTS = json.loads((FIXTURES / "facts.json").read_text())
STEM = "base_model.model.model.layers."  # an export's module names
PREFIX = "base_model.model.model.language_model.layers."  # the converter's

Convert = Callable[[pathlib.Path, str, pathlib.Path, pathlib.Path, str], object]


class Tokenizer:
    """A ChatML-like template over character codes; the real one is the model's own."""

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool = True,
    ) -> str:
        """Render messages as `<role>content</>`, then `<assistant>` for a prompt."""
        assert not tokenize and not enable_thinking
        turns = "".join(f"<{message['role']}>{message['content']}</>" for message in messages)
        return turns + ("<assistant>" if add_generation_prompt else "")

    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        """One token per character."""
        return [ord(character) for character in text]


def test_examples_have_one_row_per_question() -> None:
    rows = sft.examples(FACTS, "Be brief.")
    assert len(rows) == sum(len(fact["training_questions"]) for fact in FACTS)
    first = rows[0]
    assert set(first) == {
        "schema_version",
        "system",
        "kind",
        "messages",
        "target_spans",
        "source_refs",
        "verification_refs",
    }
    assert first["system"] == "Be brief." and first["kind"] == "fact"
    assert first["messages"] == [
        {"role": "user", "content": FACTS[0]["training_questions"][0]},
        {"role": "assistant", "content": FACTS[0]["claim"]},
    ]
    span = {"message_index": 1, "content_start": 0, "content_stop": len(FACTS[0]["claim"])}
    assert first["target_spans"] == [span] and first["source_refs"][0].startswith("sha256:")


def test_render_trains_the_assistant_turn_only() -> None:
    example = sft.examples(FACTS)[0]
    inputs, targets, weights = sft.render(Tokenizer(), example)
    assert inputs[1:] == targets[:-1] and len(inputs) == len(targets) == len(weights)
    trained = "".join(chr(token) for token, weight in zip(targets, weights, strict=True) if weight)
    assert trained == FACTS[0]["claim"] + "</>"
    prompt = f"<user>{example['messages'][0]['content']}</><assistant>"
    assert not any(weights[: len(prompt) - 1])


def test_render_refuses_a_template_that_rewrites_the_prompt() -> None:
    class Rewriting(Tokenizer):
        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            tokenize: bool,
            add_generation_prompt: bool,
            enable_thinking: bool = True,
        ) -> str:
            text = super().apply_chat_template(messages, tokenize, False, enable_thinking)
            return text + ("<think>" if add_generation_prompt else "")

    with pytest.raises(AssertionError, match="prefix"):
        sft.render(Rewriting(), sft.examples(FACTS)[0])


def values(shape: tuple[int, ...], seed: int) -> sft.Array:
    """Small distinct float32 values of the given shape."""
    count = math.prod(shape)
    return (((np.arange(count) * 7 + seed) % 11 - 5) / 8).astype("<f4").reshape(shape)


def reorder_export(raw: pathlib.Path, rank: int = 2, alpha: int = 32) -> dict[str, sft.Array]:
    """Write Tinker's PEFT export of one Qwen3.5 linear-attention layer.

    Split Q/K/V (2 K heads of width 2, 4 V heads of width 3), Z and the output projection.
    """
    shapes = {
        "in_proj_q": (4, 8),
        "in_proj_k": (4, 8),
        "in_proj_v": (12, 8),
        "in_proj_z": (12, 8),
        "out_proj": (8, 12),
    }
    tensors = {}
    for seed, (name, (rows, cols)) in enumerate(shapes.items()):
        stem = f"{STEM}0.linear_attn.{name}"
        tensors[stem + ".lora_A.weight"] = values((rank, cols), seed)
        tensors[stem + ".lora_B.weight"] = values((rows, rank), seed + 5)
    raw.mkdir(parents=True)
    sft.save(raw / "adapter_model.safetensors", tensors)
    (raw / "adapter_config.json").write_text(json.dumps({"r": rank, "lora_alpha": alpha}))
    return tensors


def delta(tensors: dict[str, sft.Array], stem: str) -> sft.Array:
    """A LoRA pair's weight delta, B @ A."""
    return tensors[stem + ".lora_B.weight"] @ tensors[stem + ".lora_A.weight"]


def test_normalize_names_fuses_and_folds(tmp_path: pathlib.Path) -> None:
    raw = reorder_export(tmp_path / "raw")
    config = json.loads((FIXTURES / "qwen3_5-config.json").read_text())
    extra = {
        f"{STEM}3.self_attn.q_proj.lora_A.weight": values((2, 8), 1),
        f"{STEM}3.self_attn.q_proj.lora_B.weight": values((6, 2), 2),
        "base_model.model.model.unembed_tokens.lora_A.weight": values((2, 8), 3),
        "base_model.model.model.unembed_tokens.lora_B.weight": values((5, 2), 4),
    }
    sft.save(tmp_path / "raw/adapter_model.safetensors", {**raw, **extra})
    sft.normalize(tmp_path / "raw", config, tmp_path / "out", "Qwen/Qwen3.5-4B")
    out = sft.load(tmp_path / "out/adapter_model.safetensors")
    adapter = json.loads((tmp_path / "out/adapter_config.json").read_text())
    assert {name.rsplit(".lora_", 1)[0] for name in out} == {
        PREFIX + "0.linear_attn.in_proj_qkv",
        PREFIX + "0.linear_attn.in_proj_z",
        PREFIX + "0.linear_attn.out_proj",
        PREFIX + "3.self_attn.q_proj",
        "base_model.model.lm_head",
    }
    assert adapter["r"] == adapter["lora_alpha"] == 6
    assert all(
        tensor.shape[0 if name.endswith("A.weight") else 1] == 6 for name, tensor in out.items()
    )
    split = np.concatenate(
        [16 * delta(raw, f"{STEM}0.linear_attn.in_proj_{part}") for part in "qkv"]
    )
    # The fused delta is the three scaled deltas stacked.
    assert np.allclose(delta(out, PREFIX + "0.linear_attn.in_proj_qkv"), split)
    assert np.allclose(
        delta(out, PREFIX + "3.self_attn.q_proj"), 16 * delta(extra, f"{STEM}3.self_attn.q_proj")
    )


def test_bf16_reads_as_float32(tmp_path: pathlib.Path) -> None:
    expected = np.array([[1.5, -2.25]], "<f4")
    header = json.dumps({"x": {"dtype": "BF16", "shape": [1, 2], "data_offsets": [0, 4]}})
    bf16 = (expected.view("<u4") >> 16).astype("<u2").tobytes()
    data = len(header).to_bytes(8, "little") + header.encode() + bf16
    (tmp_path / "a.safetensors").write_bytes(data)
    assert np.array_equal(sft.load(tmp_path / "a.safetensors")["x"], expected)


def test_converter_reorders_v_heads_low_rank(tmp_path: pathlib.Path) -> None:
    """The GGUF keeps Q and K rows and moves V heads from grouped by K head to tiled.

    On B's rows (QKV, Z) and A's columns (output projection).
    """
    reorder_export(tmp_path / "raw")
    config = json.loads((FIXTURES / "qwen3_5-config.json").read_text())
    sft.normalize(tmp_path / "raw", config, tmp_path / "out", "Qwen/Qwen3.5-4B")
    canon = sft.load(tmp_path / "out/adapter_model.safetensors")
    gguf = {
        tensor.name: np.array(tensor.data).reshape([int(n) for n in reversed(tensor.shape)])
        for tensor in GGUFReader(FIXTURES / "reorder.gguf").tensors
    }
    # 2 K heads, 2 V heads per K head, width 3.
    tiled = np.arange(2 * 2 * 3).reshape(2, 2, 3).transpose(1, 0, 2).reshape(-1)
    stem = PREFIX + "0.linear_attn."
    qkv_b = canon[stem + "in_proj_qkv.lora_B.weight"]
    assert np.array_equal(
        gguf["blk.0.attn_qkv.weight.lora_b"], np.concatenate([qkv_b[:8], qkv_b[8:][tiled]])
    )
    assert np.array_equal(
        gguf["blk.0.attn_qkv.weight.lora_a"], canon[stem + "in_proj_qkv.lora_A.weight"]
    )
    assert np.array_equal(
        gguf["blk.0.attn_gate.weight.lora_b"], canon[stem + "in_proj_z.lora_B.weight"][tiled]
    )
    assert np.array_equal(
        gguf["blk.0.ssm_out.weight.lora_a"], canon[stem + "out_proj.lora_A.weight"][:, tiled]
    )
    assert np.array_equal(
        gguf["blk.0.ssm_out.weight.lora_b"], canon[stem + "out_proj.lora_B.weight"]
    )


class Future:
    """A finished future."""

    def __init__(self, value: object) -> None:
        """Hold value."""
        self.value = value

    def result(self) -> object:
        """The value."""
        return self.value


class Endpoint:
    """A Tinker-compatible endpoint that trains nothing.

    Its loss falls each step and its export is reorder_export().
    """

    def __init__(self, export: pathlib.Path) -> None:
        """Serve the export folder's files; record every call."""
        self.export = export
        self.calls: list[tuple[str, object]] = []

    def create_lora_training_client(self, **kwargs: object) -> Future:
        """This endpoint as its own training client."""
        self.calls.append(("create", kwargs))
        return Future(self)

    def get_tokenizer(self) -> Tokenizer:
        """The fake tokenizer."""
        return Tokenizer()

    def forward_backward(self, data: list[tinker.Datum], loss: str) -> Future:
        """Log-probabilities of -1/step for every token."""
        self.calls.append(("forward_backward", len(data)))
        step = sum(call[0] == "forward_backward" for call in self.calls)
        outputs = [
            {
                "logprobs": tinker.TensorData.from_numpy(
                    np.full(len(datum.loss_fn_inputs["weights"].tolist()), -1.0 / step, "<f4")
                )
            }
            for datum in data
        ]
        return Future(types.SimpleNamespace(loss_fn_outputs=outputs))

    def optim_step(self, params: tinker.AdamParams) -> Future:
        """Record the learning rate."""
        self.calls.append(("optim_step", params.learning_rate))
        return Future(None)

    def save_weights_external(self, name: str, ttl_seconds: int) -> Future:
        """The export's path."""
        assert ttl_seconds == 3600
        return Future(types.SimpleNamespace(path="tinker://run/external_weights/" + name))

    def create_rest_client(self) -> "Endpoint":
        """This endpoint as its own REST client."""
        return self

    def get_external_weights_urls(self, path: str) -> Future:
        """A file URL for each file in the export."""
        urls = {file.name: file.as_uri() for file in self.export.iterdir()}
        return Future(types.SimpleNamespace(urls=urls))


def base_gguf(
    path: pathlib.Path, layers: int = 32, width: int = 2560, arch: str = "qwen35", nextn: int = 0
) -> None:
    """Write a tiny stand-in for the base GGUF: the fields and the one tensor the run checks."""
    writer = GGUFWriter(str(path), arch)
    writer.add_block_count(layers + nextn)
    writer.add_embedding_length(width)
    writer.add_tensor("output_norm.weight", np.zeros(width, "<f4"))
    if nextn:  # multi-token-prediction layers, counted in block_count
        writer.add_uint32(f"{arch}.nextn_predict_layers", nextn)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def facts_run(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    steps: int = 3,
    batch: int = 4,
    convert: Convert | None = None,
) -> tuple[Endpoint, pathlib.Path, Callable[[], None]]:
    """Set up `run.py train --facts` against a fake endpoint.

    Returns:
        The endpoint, the run folder and a function that runs it.
    """
    if not (tmp_path / "export").exists():
        reorder_export(tmp_path / "export")
    endpoint = Endpoint(tmp_path / "export")

    def service(base_url: str, api_key: str) -> Endpoint | None:
        local = ("http://127.0.0.1:8065", settings.LOCAL_PLACEHOLDER)
        return endpoint if (base_url, api_key) == local else None

    def written(
        run: pathlib.Path, source: str, base: pathlib.Path, log: pathlib.Path, out: str
    ) -> None:
        (run / out).write_bytes((FIXTURES / "reorder.gguf").read_bytes())

    monkeypatch.setattr(tinker, "ServiceClient", service)
    monkeypatch.setattr(prepare_adapter, "convert", convert or written)
    monkeypatch.setattr(settings, "MODEL", "Qwen/Qwen3.5-4B")
    monkeypatch.setattr(settings, "BASE_GGUF", "base.gguf")
    monkeypatch.setenv("TRAIN_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("TRAIN_TINKER_URL", "http://127.0.0.1:8065")
    monkeypatch.delenv("TINKER_API_KEY", raising=False)
    monkeypatch.delenv("TRAIN_COMMANDS", raising=False)
    (tmp_path / "models").mkdir(exist_ok=True)
    if not (tmp_path / "models/base.gguf").exists():
        base_gguf(tmp_path / "models/base.gguf")
    run_dir = tmp_path / "work/cafe"
    (run_dir / "base-config").mkdir(parents=True, exist_ok=True)
    config = (FIXTURES / "qwen3_5-config.json").read_bytes()
    (run_dir / "base-config/config.json").write_bytes(config)
    flags = ["--steps", str(steps), "--batch", str(batch)]

    def go() -> None:
        facts = str(FIXTURES / "facts.json")
        work = str(tmp_path / "work")
        command = ["run.py", "train", "--facts", facts, "--run", "cafe", "--work-dir", work]
        monkeypatch.setattr(sys, "argv", [*command, *flags])
        run.main()

    return endpoint, run_dir, go


def test_train_facts_end_to_end_offline(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`run.py train --facts` against a fake endpoint, and a rerun that reuses every stage."""
    endpoint, run_dir, go = facts_run(tmp_path, monkeypatch)
    go()
    # The config ties the head.
    create = ("create", {"base_model": "Qwen/Qwen3.5-4B", "rank": 16, "train_unembed": False})
    assert endpoint.calls[0] == create
    steps = [call for call in endpoint.calls if call[0] != "create"]
    assert steps == [("forward_backward", 4), ("optim_step", 3e-4)] * 3
    log = (run_dir / "training-loss.jsonl").read_text().splitlines()
    assert np.allclose([json.loads(line)["loss"] for line in log], [1, 1 / 2, 1 / 3])
    trained_raw = sorted(path.name for path in (run_dir / "trained-raw").iterdir())
    assert trained_raw == ["adapter_config.json", "adapter_model.safetensors"]
    assert sft.read(run_dir / "run.json")["export"] == "tinker://run/external_weights/final"
    assert (run_dir / "trained.gguf").read_bytes() == (FIXTURES / "reorder.gguf").read_bytes()
    serve = (run_dir / "serve-command.txt").read_text()
    assert f"src={tmp_path / 'models'},dst=/models" in serve
    assert "--model /models/base.gguf --lora /adapter/trained.gguf" in serve
    assert len((run_dir / "examples.jsonl").read_text().splitlines()) == 16
    go()
    # A rerun reuses the trained adapter, never trains twice.
    assert sum(call[0] == "create" for call in endpoint.calls) == 1
    loaded = {
        name
        for name, module in sys.modules.items()
        if pathlib.Path(getattr(module, "__file__", None) or "/").parent == KIT
    }
    assert loaded <= {"run", "sft", "settings", "prepare_adapter"}


def test_a_failed_download_resumes_without_training_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    endpoint, run_dir, go = facts_run(tmp_path, monkeypatch)
    real = urllib.request.urlopen

    def timeout(*args: object, **kwargs: object) -> None:
        raise TimeoutError("simulated download timeout")

    monkeypatch.setattr(urllib.request, "urlopen", timeout)
    with pytest.raises(TimeoutError):
        go()
    assert sft.read(run_dir / "run.json")["export"]
    assert not (run_dir / "trained-raw").exists()
    assert sum(call[0] == "optim_step" for call in endpoint.calls) == 3
    monkeypatch.setattr(urllib.request, "urlopen", real)
    go()
    assert sum(call[0] == "create" for call in endpoint.calls) == 1
    assert sum(call[0] == "optim_step" for call in endpoint.calls) == 3
    assert (run_dir / "trained.gguf").exists()


def test_a_launch_without_an_export_is_never_trained_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    endpoint, _, go = facts_run(tmp_path, monkeypatch)

    def lost(*args: object, **kwargs: object) -> None:
        raise TimeoutError("simulated lost connection")

    monkeypatch.setattr(endpoint, "save_weights_external", lost)
    with pytest.raises(TimeoutError):
        go()
    with pytest.raises(SystemExit, match="never trains twice"):
        go()
    assert sum(call[0] == "create" for call in endpoint.calls) == 1


def test_other_facts_or_settings_are_refused_before_anything_is_written(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    endpoint, run_dir, go = facts_run(tmp_path, monkeypatch)
    go()
    before = {path.name: path.read_bytes() for path in run_dir.iterdir() if path.is_file()}
    endpoint, run_dir, go = facts_run(tmp_path, monkeypatch, steps=4)
    with pytest.raises(SystemExit, match="other facts or settings"):
        go()
    after = {path.name: path.read_bytes() for path in run_dir.iterdir() if path.is_file()}
    assert after == before and not endpoint.calls


@pytest.mark.parametrize(("steps", "batch"), [(0, 4), (-1, 4), (3, 0)])
def test_empty_or_nonpositive_counts_are_refused_before_a_client(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, steps: int, batch: int
) -> None:
    endpoint, run_dir, go = facts_run(tmp_path, monkeypatch, steps=steps, batch=batch)
    with pytest.raises(SystemExit, match="positive"):
        go()
    assert not endpoint.calls and not (run_dir / "run.json").exists()


@pytest.mark.parametrize(("layers", "width", "arch"), [(64, 5120, "qwen35"), (32, 2560, "llama")])
def test_a_base_gguf_of_another_model_is_refused_before_training(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, layers: int, width: int, arch: str
) -> None:
    (tmp_path / "models").mkdir()
    base_gguf(tmp_path / "models/base.gguf", layers, width, arch)
    endpoint, _, go = facts_run(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match=r"is not Qwen/Qwen3\.5-4B's GGUF"):
        go()
    assert not endpoint.calls


def test_a_base_gguf_counting_its_prediction_layer_is_the_model_s(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "models").mkdir()
    # block_count 33 for 32 layers, as Qwen3.8-27B's 65 for 64.
    base_gguf(tmp_path / "models/base.gguf", nextn=1)
    _, run_dir, go = facts_run(tmp_path, monkeypatch)
    go()
    assert "--model /models/base.gguf" in (run_dir / "serve-command.txt").read_text()


def test_only_a_whole_converted_gguf_is_published(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def cut(
        run: pathlib.Path, source: str, base: pathlib.Path, log: pathlib.Path, out: str
    ) -> None:
        # A conversion that stopped part way.
        (run / out).write_bytes((FIXTURES / "reorder.gguf").read_bytes()[:900])

    _, run_dir, go = facts_run(tmp_path, monkeypatch, convert=cut)
    with pytest.raises(SystemExit, match="not a LoRA GGUF"):
        go()
    assert not (run_dir / "trained.gguf").exists()
    # An invalid trained.gguf is converted again, not reused.
    (run_dir / "trained.gguf").write_bytes(b"GGUF partial")
    _, run_dir, go = facts_run(tmp_path, monkeypatch)
    go()
    assert (run_dir / "trained.gguf").read_bytes() == (FIXTURES / "reorder.gguf").read_bytes()


def test_commands_come_from_train_commands_only(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without TRAIN_COMMANDS, train --facts is the only command.

    With it, every command line without --facts goes to that module.
    """
    monkeypatch.delenv("TRAIN_COMMANDS", raising=False)
    monkeypatch.setattr(
        sys, "argv", ["run.py", "prepare", "--run", "x", "--work-dir", str(tmp_path)]
    )
    with pytest.raises(SystemExit) as stop:
        run.main()
    assert stop.value.code == 2
    called = []
    more_commands = types.SimpleNamespace(main=lambda: called.append(sys.argv[1]))
    monkeypatch.setitem(sys.modules, "more_commands", more_commands)
    monkeypatch.setenv("TRAIN_COMMANDS", "more_commands")
    run.main()
    assert called == ["prepare"]
    facts = str(FIXTURES / "facts.json")
    monkeypatch.setattr(sft, "main", lambda args: called.append(args.facts))
    command = ["run.py", "train", "--facts", facts, "--run", "x", "--work-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", command)
    run.main()
    assert called == ["prepare", facts]


if __name__ == "__main__":
    # Regenerate fixtures/reorder.gguf with the conversion step itself (Docker and the pinned
    # converter image).
    work = pathlib.Path(tempfile.mkdtemp(prefix="reorder-"))
    reorder_export(work / "raw")
    (work / "base").mkdir()
    (work / "base/config.json").write_bytes((FIXTURES / "qwen3_5-config.json").read_bytes())
    config = json.loads((FIXTURES / "qwen3_5-config.json").read_text())
    sft.normalize(work / "raw", config, work / "trained-canonical", "Qwen/Qwen3.5-4B")
    prepare_adapter.convert(work, "trained-canonical", work / "base", work / "converter.log")
    (FIXTURES / "reorder.gguf").write_bytes((work / "trained.gguf").read_bytes())
    print(FIXTURES / "reorder.gguf")


def test_two_processes_never_work_in_one_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    endpoint, run_dir, go = facts_run(tmp_path, monkeypatch)
    with sft.alone(run_dir), pytest.raises(SystemExit, match="Another process"):
        go()
    assert endpoint.calls == [] and not (run_dir / "run.json").exists()
    go()
    assert (run_dir / "trained.gguf").exists()


def test_a_failed_config_fetch_leaves_a_run_that_works(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    endpoint, run_dir, go = facts_run(tmp_path, monkeypatch)
    config = run_dir / "base-config/config.json"
    saved = config.rename(tmp_path / "config.json")

    def offline(*args: object) -> str:
        raise ConnectionError("simulated")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", offline)
    with pytest.raises(ConnectionError):
        go()
    assert endpoint.calls == []
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda *args: str(saved))
    go()
    assert config.exists() and (run_dir / "trained.gguf").exists()


def test_an_example_that_cannot_render_costs_nothing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    endpoint, run_dir, go = facts_run(tmp_path, monkeypatch)
    real = sft.render

    def broken(*args: object) -> None:
        raise AssertionError("simulated template trouble")

    monkeypatch.setattr(sft, "render", broken)
    with pytest.raises(AssertionError, match="template trouble"):
        go()
    assert "launched" not in sft.read(run_dir / "run.json")
    assert not any(call[0] == "forward_backward" for call in endpoint.calls)
    monkeypatch.setattr(sft, "render", real)
    go()
    assert (run_dir / "trained.gguf").exists()


@pytest.mark.parametrize("questions", ["When?", [], ["When?", " "], [3]])
def test_questions_must_be_a_list_of_text(questions: object) -> None:
    with pytest.raises(AssertionError, match="list of training_questions"):
        sft.examples([{"claim": "It opened in 2019.", "training_questions": questions}])


@pytest.mark.parametrize("key", ["alpha_pattern", "rank_pattern", "use_rslora"])
def test_normalize_refuses_a_second_scale(tmp_path: pathlib.Path, key: str) -> None:
    reorder_export(tmp_path / "raw")
    config = {"r": 2, "lora_alpha": 32, key: {"q_proj": 8}}
    (tmp_path / "raw/adapter_config.json").write_text(json.dumps(config))
    with pytest.raises(AssertionError, match="one plain"):
        sft.normalize(tmp_path / "raw", {}, tmp_path / "out", "m")


def test_normalize_refuses_half_a_pair(tmp_path: pathlib.Path) -> None:
    tensors = reorder_export(tmp_path / "raw")
    tensors["base_model.model.model.layers.0.extra.lora_B.weight"] = values((2, 2), 1)
    sft.save(tmp_path / "raw/adapter_model.safetensors", tensors)
    with pytest.raises(AssertionError, match="LoRA pairs only"):
        sft.normalize(tmp_path / "raw", {}, tmp_path / "out", "m")


def test_a_gguf_without_lora_tensors_is_no_adapter(tmp_path: pathlib.Path) -> None:
    writer = GGUFWriter(str(tmp_path / "x.gguf"), "qwen35")
    writer.add_type("adapter")
    writer.add_tensor("output_norm.weight", np.zeros(4, "<f4"))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    assert not sft.adapter(tmp_path / "x.gguf")
    assert sft.adapter(FIXTURES / "reorder.gguf")


def command_line(monkeypatch: pytest.MonkeyPatch, *words: str) -> None:
    """Set the command line that run.main() reads."""
    monkeypatch.setattr(sys, "argv", ["run.py", *words])


def test_counts_run_names_and_other_commands(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    endpoint, _, _ = facts_run(tmp_path, monkeypatch)
    facts = ["train", "--facts", str(FIXTURES / "facts.json"), "--work-dir", str(tmp_path / "work")]
    command_line(monkeypatch, *facts, "--run", "cafe", "--steps", "1", "--passes", "-7")
    with pytest.raises(SystemExit, match="positive"):
        run.main()
    for name in ("..", "../elsewhere", str(tmp_path / "elsewhere")):
        command_line(monkeypatch, *facts, "--run", name)
        with pytest.raises(SystemExit):
            run.main()
    assert endpoint.calls == [] and not (tmp_path / "elsewhere").exists()
    # Another module's own flags reach it untouched, even where they clash with ours.
    module = types.SimpleNamespace(main=lambda: sys.argv[1:])
    monkeypatch.setitem(sys.modules, "my_commands", module)
    monkeypatch.setattr(settings, "env", lambda name, *_: {"COMMANDS": "my_commands"}.get(name))
    command_line(monkeypatch, "score", "--steps", "many")
    assert run.main() == ["score", "--steps", "many"]
