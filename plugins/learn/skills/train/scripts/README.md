# Train scripts

Teach a facts file to a model with public packages: examples, LoRA SFT on a Tinker-compatible endpoint, the
adapter's download and normalization, GGUF conversion, the serving command. [SKILL.md](../SKILL.md) owns setup and
commands.

**Approach.** One run folder holds all state. `run.json` binds it to its facts and settings and records the launch
before the first paid step and the export right after, so a rerun resumes and never trains twice; one process at a time
works in it; every other stage writes its output whole,
once, and is skipped when that output exists. The model's own chat template renders the examples, the public
`tinker` client trains, numpy (not torch) maps the adapter, and llama.cpp's converter runs in its pinned image.
Settings are `TRAIN_*` variables read in `settings.py`; no data lives here.

## Modules

| File | Purpose |
|---|---|
| `run.py` | The command line: `train --facts`, or, with `TRAIN_COMMANDS`, your own commands. |
| `sft.py` | The run: `examples` (one per training question, the claim as target), `render` (the chat template, loss on the assistant turn; `ChatTokenizer` names the two tokenizer methods it uses), `train` (the Tinker loop, then the export), `download`, `alone` (one process per run), `load`/`save` (safetensors in numpy), `normalize` (the converter's names, fused Q/K/V, folded scales, one rank), `read_gguf`/`base_gguf`/`adapter` (GGUF checks through the vendored reader), `main`. |
| `prepare_adapter.py` | `convert`: the vendored converter in the pinned image, offline, PEFT to GGUF without merging. |
| `settings.py` | The settings: model, images, base GGUF, the self-hosted placeholder key. |
| `vendor/` | Pinned llama.cpp converter and `gguf-py`; see its README. |

**Reuses** the public `tinker` client, transformers' chat templates, llama.cpp's converter and its images. Serving
lives in the inference plugin (`inference:serve`); the printed command uses its pinned image.
