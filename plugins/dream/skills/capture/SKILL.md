---
name: capture
description: Use when turning what a person captured during a day (audio or video recordings, iPhone HEIC photos, photos of notes or slides, plain notes in a folder of day captures) into plain JSONL text records, transcribing and reading them locally.
---

# Day captures as text records

A day leaves a folder of captures: recordings, photos of notes and slides, and
plain notes. This skill reads each one to text on this machine and writes one
JSON line per capture, ready for whatever learns from the day.

Run the commands from this skill directory with Python 3.11 or later; each
prints JSON. [The script](scripts/capture.py) uses the standard library and
`httpx` for the vision request.

## Nothing leaves the machine by default

- Without `--transcribe` no recording is read, and without `--vision` no photo is.
  Nothing runs and nothing is sent.
- `--vision` accepts only `127.0.0.1` or `localhost`, and never follows a
  redirect or a proxy setting.
- `--transcribe` runs the command you name, as arguments without a shell. Name a
  program that works offline; the skill cannot check what a command does.
- Captures and transcript sidecars must be regular files with one link inside
  the capture tree. The reader walks directory descriptors without following
  links and checks the opened file's type and link count before wrapping it.
  Symlinks (including linked parents/root) and hard links are refused as `unsafe`;
  the text step counts them and records reports text-free drops. Directory links
  within the tree are not traversed. Copy a file into its folder instead of
  linking it.
  Enabled media streams from that descriptor into the existing temporary copy
  in 1 MiB chunks; record listing and skipped readings read no media bytes.
  Replacing an original pathname cannot substitute different content. Notes and
  transcript sidecars over 8 MiB are reported as text-free `too_large` drops.
- The script itself prints no capture text. When your transcriber fails, its own
  error output is passed on, so know what yours prints there. Readings and records stay in the folders
  you name, and `records.jsonl` holds every capture's full text: keep it as
  private as the captures.
- An agent that opens a capture's text sends it to the model the agent runs on.
  If that model is not on this machine, open texts only with the person's
  agreement, and otherwise leave reading and correcting them to the person.

## Install

In a virtual environment inside this skill directory:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

[requirements.txt](requirements.txt) pins `httpx`, a public package.
Installing is a separate setup step; ask before you do it. Then use
`.venv/bin/python` wherever these steps say `python3`.

The tested conversion setup is **ffmpeg 8.0.1**, Ubuntu 26.04 package
`7:8.0.1-3ubuntu2`, with HEIC decoding. Install that exact package on Ubuntu 26.04
and check the installed version; an unversioned package may install different
decoders. If this package is unavailable, stop rather than substitute an
untested build.

```sh
sudo apt-get install 'ffmpeg=7:8.0.1-3ubuntu2'
ffmpeg -version | head -n 1
test "$(dpkg-query -W -f='${Version}' ffmpeg)" = '7:8.0.1-3ubuntu2'
```

The version line must start `ffmpeg version 8.0.1-3ubuntu2`. One ffmpeg path
handles every conversion without another Python dependency.

The default local transcription recipe is **Whisper large-v3-turbo on
[whisper.cpp](https://github.com/ggml-org/whisper.cpp)**: an open multilingual
model with a maintained offline CLI for CPU and NVIDIA RTX (CUDA). A bounded
November 6, 2026 check of [Parakeet v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)
and [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) found no clear drop-in
improvement for this workflow; this is a setup choice, not a benchmark result.
Prepare the tested **v1.9.5** commit once from this skill directory (network
needed only for setup). Run the entire block so a failed download or checksum
stops setup. The model URL and SHA-256 match the publisher's pinned
[LFS pointer](https://huggingface.co/ggerganov/whisper.cpp/raw/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-large-v3-turbo.bin):

```sh
set -e
git clone --branch v1.9.5 --single-branch https://github.com/ggml-org/whisper.cpp.git
git -C whisper.cpp checkout --detach d1be6fde11ac6e0407606b4e42fe72d34add8037
cmake -S whisper.cpp -B whisper.cpp/build
CMAKE_BUILD_PARALLEL_LEVEL=2 cmake --build whisper.cpp/build --config Release
curl --fail --location --output whisper.cpp/models/ggml-large-v3-turbo.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-large-v3-turbo.bin
printf '%s  %s\n' \
  1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69 \
  whisper.cpp/models/ggml-large-v3-turbo.bin | sha256sum --check --strict
```

For NVIDIA RTX, add `-DGGML_CUDA=1` to the CMake configure command, with the
CUDA toolkit installed, then build as above.
The model download is explicit; capture never fetches a model or starts a service.

## The capture folder

```text
CAPTURES/
  2026-11-04/
    0830 idea.md            a note: .md or .txt
    0912 standup.wav        a recording: .wav .m4a .mp3 .ogg .opus .flac .webm
    0912 standup.wav.txt    its text, written by step 1 or by hand
    0920 demo.mov           video audio: .mov .mp4 .m4v (no frames read)
    slides/
      0930 keynote.heic     a photo: .jpg .jpeg .png .webp .heic .heif
```

Day folders are named `YYYY-MM-DD`. A name that starts with `HHMM` or `HHMMSS`
followed by a space, `_` or the extension takes that time, so `2026 goals.md`
reads as 20:26; captures without one follow midnight in name order. Days and
times are read as UTC. Subfolders of a day are read too, and their path stays in
the record's `source`. Hidden names are skipped, and so are files outside a day
folder. Other files are reported as unsupported.

## 1. Read recordings and photos

```sh
python3 scripts/capture.py text CAPTURES --transcribe 'whisper.cpp/build/bin/whisper-cli -m whisper.cpp/models/ggml-large-v3-turbo.bin -l auto -nt -np -f {path}'
python3 scripts/capture.py text CAPTURES --vision http://127.0.0.1:8003/v1 --model MODEL
```

The two options can be given together. The command above is the default
`--transcribe` recipe; the flag is still required. `{path}` becomes a WAV, and
the command's standard output is its text. Every non-WAV recording, including
a video's first audio track, goes through ffmpeg to 16 kHz mono 16-bit PCM WAV.
HEIC/HEIF photos go through the same converter to JPEG before vision. Converted
files are temporary; sidecars retain the original name (`demo.mov.txt`). Videos
never go to vision, and no video frames are extracted.

The vision route is an OpenAI-compatible chat endpoint that takes images,
such as a model with a projector served by
[`inference:serve`](../../../inference/skills/serve/SKILL.md).

Each reading is written beside its capture as `NAME.txt`. A capture that already
has one is skipped, so a corrected text stays. The output counts `transcribed`,
`read`, `has_text`, `not_configured` and `failed`, and the exit status is 1 when
any capture failed. A failed or blank reading is not written, so the capture stays
unread and is tried again next time. An empty or unreadable `NAME.txt` that is
already there is left alone, and step 2 reports it as dropped.
Missing ffmpeg is reported on stderr and counts the capture as
`failed`; a conversion failure also stays unread. Transcription failures print
the command's stderr, including a missing-model error. Neither stops the other
captures.

To correct a reading, edit its `.txt` file. Move a capture together with its
`.txt` file; a `.txt` left behind without its capture is read as a note there.

## 2. Write the records

```sh
python3 scripts/capture.py records CAPTURES --out OUT
```

This writes `OUT/records.jsonl` afresh, creating `OUT` if needed, with one JSON
object per line for each capture that has text:

```json
{"text": "Standup: we moved the demo to next week.\n", "source": "2026-11-04/0912 standup.wav", "at": "2026-11-04T09:12:00+00:00", "kind": "recording"}
```

| Field | Value |
|---|---|
| `text` | The note, or the reading beside a recording or photo, as UTF-8. |
| `source` | The capture's path under `CAPTURES`, with `/` separators. |
| `at` | The capture's time, ISO 8601 in UTC. |
| `kind` | `note`, `recording` or `photo`. |

Records follow path order. The command prints the count and each capture left
out with its rule, never its text:

```json
{"dropped": {"2026-11-04/0920 demo.mov": "unread"}, "records": 3}
```

The rules are `unread` (no text yet), `unsupported`,
`empty`, `malformed` (not UTF-8), `too_large` and `unsafe`. Nothing runs and
nothing is sent; run it again after step 1 or after correcting a reading.

## Tests

`tests/` uses fixture captures, a fake ffmpeg on PATH, a WAV-validating fake
transcriber and a fake vision transport, and opens no socket. From the
repository root:

```sh
uv run --no-project --python 3.13 --with pytest --with-requirements plugins/dream/skills/capture/requirements.txt python -m pytest plugins/dream/skills/capture/tests
```
