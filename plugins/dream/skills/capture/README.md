# Capture architecture

This skill turns a folder of day captures into plain JSONL text records.
[SKILL.md](SKILL.md) owns setup, usage and the record schema. Keep one
conversion path and one reader, and remove what a change replaces.

`scripts/capture.py` exposes `text`, `records` and `write`. `text` uses ffmpeg
for HEIC → JPEG and non-WAV audio/video → 16 kHz mono PCM WAV, then feeds the
local transcribe command or the loopback vision request. Only the relevant flag
enables conversion; safe existing sidecar text always wins. Verified media
streams into a temporary directory before conversion, and temporary conversions
never change the original capture. SKILL.md pins the tested ffmpeg package,
whisper.cpp commit and model revision with a failing checksum check. Failed
transcribers expose stderr and write no sidecar, so the capture stays retryable.

`records` yields one dict per capture: `{"text", "source", "at", "kind"}` when it
has text, otherwise `{"source", "rule"}`. `write` puts the records in
`OUT/records.jsonl`, replaced atomically, and returns the count and drops. The
script owns its small helpers: a sorted `os.walk` that never enters linked
directories, an atomic file write and a loopback check that pins the vision host
to 127.0.0.1. `httpx` is its only package, imported only for `--vision`.

The shared `_open` opens every directory component with `O_NOFOLLOW`, then checks
the opened file with `fstat`: regular, exactly one link. The raw descriptor is
always closed, even if stream wrapping fails. Writing records never reads media
bytes; existing or unconfigured media is also skipped without reading bytes.
Enabled media streams into the temporary copy in 1 MiB chunks. Notes and
transcript text are capped at 8 MiB; larger texts yield `too_large` drops, while
unsafe files yield `unsafe` drops and counts. No checked capture pathname is
reopened, and no whole recording is buffered in memory.

The sibling `inference:serve` skill supplies the vision endpoint. Offline tests
use a fake ffmpeg, a WAV-validating transcriber and a fake HTTP transport, and
one test runs both commands with site-packages disabled, so only the standard
library is importable.
