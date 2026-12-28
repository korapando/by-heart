"""A stand-in local transcriber: prints a fixed transcript naming its recording."""

import sys
import wave
from pathlib import Path

path = Path(sys.argv[1])
assert path.suffix.lower() == ".wav"
with wave.open(str(path)) as audio:
    assert (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) == (16000, 1, 2)
print(f"Standup from {path.name}: we moved the demo to next week.")
