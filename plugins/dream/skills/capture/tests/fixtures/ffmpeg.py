"""Offline ffmpeg stand-in: validate conversion arguments and write JPEG or WAV."""

import json
import os
import sys
import wave
from pathlib import Path

args = sys.argv[1:]
assert args[:5] == ["-nostdin", "-hide_banner", "-loglevel", "error", "-i"]
source, target = Path(args[5]), Path(args[-1])
with open(os.environ["CAPTURE_FFMPEG_LOG"], "a") as log:
    log.write(json.dumps(args) + "\n")
if source.read_bytes() == b"no audio":
    raise SystemExit(1)
if source.suffix.lower() in {".heic", ".heif"}:
    assert args[6:-1] == ["-frames:v", "1"]
    assert target.suffix == ".jpg"
    target.write_bytes(b"\xff\xd8fixture JPEG")
else:
    assert args[6:-1] == ["-map", "0:a:0", "-vn", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le"]
    assert target.suffix == ".wav"
    with wave.open(str(target), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\0\0" * 16)
