---
name: train
description: Use when teaching new facts to a model - build SFT examples from a facts file, train a LoRA on Tinker or any Tinker-compatible server, convert it to GGUF with llama.cpp's converter, and serve it with llama.cpp.
---

# learn:train

Teach a facts file to a model with public packages only. `run.py train --facts FILE` builds one SFT example per
training question (the fact's claim is the target), trains a LoRA through the public `tinker` client on any
Tinker-compatible endpoint, downloads the adapter, converts it to GGUF with the vendored llama.cpp converter (with
its low-rank Qwen3.5/3.8 V-head reorder), and prints the llama.cpp command that serves it.
[scripts/README.md](scripts/README.md) maps the modules. Run the commands from this skill directory.

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # tinker and jinja2; no torch
docker pull ghcr.io/ggml-org/llama.cpp@sha256:2eff8fc08da6e3c97e41c9fa599fcf1fc6dec562511ca17a42587082a487ccb5   # the converter image
export TRAIN_MODEL=Qwen/Qwen3.5-4B TRAIN_MODELS_DIR=~/models TRAIN_BASE_GGUF=Qwen3.5-4B-Q4_K_M.gguf   # the base GGUF it is served on
TINKER_API_KEY=... .venv/bin/python scripts/run.py train --facts tests/fixtures/facts.json --run cafe --work-dir ~/train-runs --steps 16
```

- The facts file is a JSON list; each fact has a `claim` and its `training_questions`
  ([tests/fixtures/facts.json](tests/fixtures/facts.json) is an example). `--steps` defaults to `--passes` times the
  batches of `--batch` examples; every count must be positive. LoRA rank 16, learning rate 3e-4.
- The endpoint is cloud Tinker, or a self-hosted Tinker-compatible server (SkyRL on a card) named by
  `TRAIN_TINKER_URL`, which needs no key. It must offer Tinker's external-weights export.
- The run fetches the model's tokenizer and `config.json`; conversion runs the converter image offline on that config.
- The run folder keeps `run.json`, `examples.jsonl`, `training-loss.jsonl`, `trained-raw/` (the export, kept an hour
  on the provider), `trained-canonical/` (the converter's names, one rank, scales folded), `trained.gguf` and
  `serve-command.txt`. `run.json` binds the run to its facts, model, endpoint, training settings and converter image (a
  rerun with others is refused before anything is written). It records the training launch before the first paid step,
  and the export as soon as it exists: a rerun resumes the download, and a launch with no recorded export is never
  trained again. Only one process works in a run at a time. `trained.gguf` appears only once the
  converter has written a whole LoRA GGUF; every other stage is skipped when its complete output exists.
- With `TRAIN_MODELS_DIR` set, `TRAIN_BASE_GGUF` must be `TRAIN_MODEL`'s GGUF: its architecture, layer count (less any
  multi-token-prediction layers) and width are checked against the model's config before any training, and the run prints the command that serves it with the adapter in
  the inference skill's pinned llama.cpp image (`inference:serve` takes no adapter yet). Without it, the run stops
  after `trained.gguf` and says how to get the command. The target has no reasoning, so ask with thinking off
  (`"chat_template_kwargs": {"enable_thinking": false}`).
- Spend is bounded by steps and batch. Four facts, sixteen steps of eight on Qwen3.5-4B trained 5,400 tokens, about
  USD 0.005 (Nov 7). Only the facts file's text goes to the provider.

You can add your own commands: `TRAIN_COMMANDS` names a module whose `main()` then takes every command line
without `--facts`.

## Check offline

```sh
uv run --no-project --with-requirements requirements.txt --with pytest python -m pytest -q -p no:cacheprovider tests
```

No network, GPU, torch or Docker: examples, rendering, the export's normalization, the converter's V-head reorder
(against a GGUF the conversion step wrote), and whole `run.py train --facts` runs against a fake Tinker endpoint: a
rerun that resumes after a failed fetch or download, the refusals (a second launch, a second process, other facts or
settings, nonpositive counts, a base GGUF of another model) and the whole-GGUF publish.

[references/first-check.md](references/first-check.md) has the questions and answers of the two live checks so far.
