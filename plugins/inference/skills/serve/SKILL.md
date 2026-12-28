---
name: serve
description: Use when serving, checking, stopping or fetching a pinned Qwen3.8 model locally with llama.cpp, with verified weights and explicit context profiles.
---

# Serve a local model

This skill controls one model on the machine's NVIDIA GPUs. An earlier setup was
measured on one RTX 5090 (32 GB); the recipe here has not been run live yet, see
[Acceptance and evidence](#acceptance-and-evidence). Use Python 3.11 or later. The launcher uses only the standard
library. Docker with the NVIDIA container runtime is needed for serving; the
Hugging Face CLI is optional and needed only for fetching missing or corrupt
files.

From this skill directory:

```sh
python3 scripts/inference.py serve qwen38-27b-ud-q6k
python3 scripts/inference.py serve qwen38-27b-ud-q6k --profile parallel4
python3 scripts/inference.py status
python3 scripts/inference.py stop
python3 scripts/inference.py check qwen38-27b-ud-q6k
python3 scripts/inference.py check qwen38-27b-ud-q6k --deep
python3 scripts/inference.py fetch qwen38-27b-ud-q6k
```

Recipes contain an immutable image digest, HF repository revision and published
SHA256 for every file. The [standard recipe](recipes/qwen38-27b-ud-q6k.toml)
serves UD Q6_K under its own served alias.

The recipe pins Unsloth revision 4ca720788d1e01f1bff70c033e0d0028fd02e502, which
publishes Qwen3.8-27B-UD-Q6_K.gguf; the earlier revision
fe1e2a23d973adb629709749dc4f6756df66ef10 does not. Do not substitute the older
plain Q6_K file or mix files and checksums across revisions.

## Profiles and placement

The default `long` profile is one 262144-token slot. `parallel4` uses the
same total allocation across four 65536-token slots. These budgets include both
prompt and generation. Both profiles select the recipe's F16 projector on CPU
to preserve GPU memory for the language model and Q8 K/V cache.

`--parallel N` and `--ctx N` override the number of slots and total context
respectively. Overrides are marked unvalidated in serve and status output.
Values must be positive integers and total context must divide evenly between
slots; status reports tokens per slot. The launcher generates
canonical server flags; raw argv, unknown recipe fields and constrained flag
aliases are refused. Projector selection belongs to the chosen profile.

Downloaded files live at `~/models/hf/<org>/<repo>/<revision>/<file>`.
Files you made yourself belong under `~/models/local/<name>/`; recipes can't
serve them yet. No weights belong in this repository.

`fetch` skips verified files, downloads missing or mismatched files at the
exact revision with `hf download`, and verifies all checksums before success.
It accepts no token argument, reads no credential file and manages no login.
`serve` hashes every selected file before startup and refuses missing or
mismatched bytes. Hashing full weights can take time. The model directory is
mounted read-only and `--pull=never` requires a separately prepared image.

## Lifecycle and access

Only one model may run at a time. `--replace` may replace an owned model, but
still refuses foreign GPU containers and compute processes. An unavailable or
unusable GPU query refuses startup. An advisory lock covers inspection,
replacement, startup and readiness, and also stop/removal. The lock is at
`$XDG_RUNTIME_DIR/inference.lock`, with a stable per-user fallback under
`/tmp/inference-<uid>.lock`.

Ownership requires both `inference.managed=true` and a valid
`inference.recipe` label. Cleanup rechecks ownership before removing a
container. Failure cleanup removes only the newly created owned container.
`stop` also removes stopped owned containers. Foreign containers are preserved.

The default restart policy is `no`. Select `--keep` for
`unless-stopped` persistence across reboot. Repeating serve for an identical
healthy configuration is idempotent. Changing recipes or options requires
`--replace` or stop first.

The default host bind is loopback. `--tailnet <IP>` explicitly selects an
existing tailnet IPv4 or IPv6 address; supply the address yourself. The launcher
does not discover addresses, change network settings or configure access
controls. A client in another network namespace, such as another container, cannot
reach a loopback endpoint through its own loopback.

`serve` prints the exact shell-quoted Docker command and executes it as argv.
It waits through the recipe's readiness deadline and ends with a health check.
`status` reports stopped, starting, ready, unhealthy or busy-foreign, with the
endpoint and actual slot allocation when owned. Failed checks return nonzero.

## Acceptance and evidence

`check` uses the active owned container's profile, overrides and address. It
checks health, then sends a fixed set of acceptance prompts: model discovery, no-thinking control, low-effort thinking,
the get_weather tool call and a red image when the selected profile has a
projector. It checks behavior, not throughput or concurrent-request performance.

`check --deep` adds a needle prompt of about 250,000 tokens, sized with the server's
own tokenizer.
It requires a slot large enough for the prompt plus generation, so parallel4
is refused. Success requires the sentinel and reported usage near 250k tokens.
Deep checking can take up to 30 minutes for the completion.

[Measured reference](references/qwen38-27b.md) has dated measurements of an earlier
setup and their limits. The launcher is not a benchmark.
Other engines, remote hosts, adapters and hot-swap are not implemented.
[The launcher](scripts/inference.py) owns common recipe validation, file hashing,
Docker ownership and lifecycle, HTTP transport and acceptance prompts. The explicit
[engine registry](scripts/engines/__init__.py) keeps the `llama.cpp` recipe key and
selects [its engine module](scripts/engines/llamacpp.py). Each engine validates its
file roles, profile and settings, then supplies a
[runtime descriptor](scripts/engines/descriptor.py): selected
files, one executable entrypoint, server argv, read-only mounts, allow-listed Docker
options (currently `--shm-size`), port, health probe, check capabilities, thinking
requests and response field and optional token calibration. The core owns
`--gpus` and the NVIDIA environment values. Engines return descriptors without
writing onto the recipe passed to them.
Acceptance gates follow those capabilities. The test suite defines a dummy engine
with its own roles and probe; llama.cpp is the only real engine implemented.

Offline tests use tiny disposable files and fake Docker, GPU queries, HTTP and
hf. They need only Python 3.11 or later and pytest. From the repository root:

```sh
uv run --no-project --python 3.13 --with pytest python -m pytest plugins/inference/skills/serve/tests
```

Goldens in the tests pin the exact Docker command for the recipe's two profiles,
`long` and `parallel4`.

**Not tested live:** the tests never start a real server. The recipe in its present
form has not been run on a GPU yet, so run `check`, and `check --deep` once, before
you rely on it.
