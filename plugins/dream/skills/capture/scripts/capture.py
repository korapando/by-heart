#!/usr/bin/env python3
"""A folder of day captures as plain JSONL records.

`text` reads each recording with a local command and each photo with a loopback
vision route, writing the reading beside its capture. `records` reads notes and
those texts, running nothing, and writes one JSON line per capture to
OUT/records.jsonl: {"text", "source", "at", "kind"}.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
from collections import Counter
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import TYPE_CHECKING, BinaryIO
from urllib.parse import urlsplit

if TYPE_CHECKING:
    import httpx

AUDIO = {".m4a", ".mp3", ".wav", ".ogg", ".opus", ".flac", ".webm", ".mov", ".mp4", ".m4v"}
PHOTOS = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".heic": "image/heic",
    ".heif": "image/heif",
}
NOTES = {".md", ".txt"}
KINDS = {
    **dict.fromkeys(NOTES, "note"),
    **dict.fromkeys(AUDIO, "recording"),
    **dict.fromkeys(PHOTOS, "photo"),
}
PROMPT = (
    "Transcribe all the text in this photo of notes or slides, in reading "
    "order. Reply with that text only."
)
DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
TIME = re.compile(r"([01]\d|2[0-3])([0-5]\d)([0-5]\d)?(?=[ _.])")
MAX_TEXT_BYTES = 8 * 1024 * 1024
COPY_CHUNK_BYTES = 1024 * 1024
DAY_AND_NAME = 2  # the fewest path parts of a capture: its day folder, then its name


def _beside(path: Path) -> Path:
    """Where a recording's or photo's text lives."""
    return path.with_name(path.name + ".txt")


def _write(path: Path, data: bytes) -> None:
    """Replace a file atomically, so a reader never sees half of it."""
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as output:
        output.write(data)
    os.replace(output.name, path)


def _folder(root: Path) -> None:
    """Refuse a capture folder that isn't there, before anything is written."""
    if not root.is_dir():
        raise ValueError("the capture folder does not exist")


def _files(root: Path) -> list[Path]:
    """Every file under root in path order, without entering linked directories."""
    return sorted(Path(folder, name) for folder, _, names in os.walk(root) for name in names)


@contextmanager
def _open(root: Path, path: Path) -> Iterator[BinaryIO | None]:
    """Own one verified rooted stream; None means the final file is absent."""
    relative = path.relative_to(root)
    parts = (*root.absolute().parts[1:], *relative.parts)
    if not relative.parts or ".." in parts:
        raise PermissionError("capture path leaves its root")
    directories = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    directory = os.open(root.absolute().anchor, directories)
    try:
        for part in parts[:-1]:
            child = os.open(part, directories, dir_fd=directory)
            os.close(directory)
            directory = child
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        try:
            descriptor = os.open(parts[-1], flags, dir_fd=directory)
        except FileNotFoundError:
            yield None
            return
        try:
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise PermissionError("capture must be a regular file with one link")
            with os.fdopen(descriptor, "rb", closefd=False) as handle:
                yield handle
        finally:
            os.close(descriptor)
    finally:
        os.close(directory)


def _captures(root: Path) -> Iterator[tuple[Path, Path, datetime]]:
    """Each capture in a day folder, with its relative path and time.

    Hidden names and the texts beside recordings and photos are not captures. A
    leading HHMM or HHMMSS followed by a space, `_` or the extension is the time;
    otherwise a capture is placed seconds after midnight in name order.
    """
    order: Counter[str] = Counter()
    for path in _files(root):
        relative = path.relative_to(root)
        if len(relative.parts) < DAY_AND_NAME or any(p.startswith(".") for p in relative.parts):
            continue
        if not DAY.fullmatch(name := relative.parts[0]):
            continue
        try:
            day = datetime.strptime(name, "%Y-%m-%d").replace(tzinfo=UTC)
        except ValueError:
            continue
        original = path.with_suffix("")
        if (
            path.suffix == ".txt"
            and original.suffix.lower() in AUDIO | PHOTOS.keys()
            and original.is_file()
        ):
            continue
        if time := TIME.match(path.name):
            at = day + timedelta(
                hours=int(time[1]), minutes=int(time[2]), seconds=int(time[3] or 0)
            )
        else:
            at = day + timedelta(seconds=order[name])
        order[name] += 1
        yield path, relative, at


def records(root: Path) -> Iterator[dict[str, str]]:
    """Each capture's record, or a text-free drop naming why it has none.

    A record is {"text", "source", "at", "kind"}: the capture's text, its path
    under root, its UTC time and `note`, `recording` or `photo`. A drop is
    {"source", "rule"}.
    """
    for path, relative, at in _captures(root):
        suffix = path.suffix.lower()
        rule: str | None
        try:
            with ExitStack() as opened:
                original = opened.enter_context(_open(root, path))
                if original is None:
                    rule = "unread"
                elif suffix not in KINDS:
                    rule = "unsupported"
                else:
                    reading = (
                        original
                        if suffix in NOTES
                        else opened.enter_context(_open(root, _beside(path)))
                    )
                    if reading is None:
                        rule = "unread"
                    elif len(payload := reading.read(MAX_TEXT_BYTES + 1)) > MAX_TEXT_BYTES:
                        rule = "too_large"
                    else:
                        content = payload.decode("utf-8")
                        rule = None if content.strip() else "empty"
        except OSError:
            rule = "unsafe"
        except UnicodeDecodeError:
            rule = "malformed"
        if rule is None:
            yield {
                "text": content,
                "source": relative.as_posix(),
                "at": at.isoformat(),
                "kind": KINDS[suffix],
            }
        else:
            yield {"source": relative.as_posix(), "rule": rule}


def write(root: Path, out: Path) -> dict[str, int | dict[str, str]]:
    """Write OUT/records.jsonl afresh and return its count and the drops."""
    _folder(root)
    out.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    drops: dict[str, str] = {}
    for row in records(root):
        if "rule" in row:
            drops[row["source"]] = row["rule"]
        else:
            lines.append(json.dumps(row, ensure_ascii=False) + "\n")
    _write(out / "records.jsonl", "".join(lines).encode("utf-8"))
    return {"records": len(lines), "dropped": drops}


def _loopback(url: str) -> str:
    """The base URL with its host pinned to 127.0.0.1, or a refusal."""
    parts = urlsplit(url)
    if (
        parts.scheme != "http"
        or parts.hostname not in {"127.0.0.1", "localhost"}
        or parts.username
        or parts.password
        or parts.query
        or parts.fragment
    ):
        raise ValueError("--vision must be an http URL on 127.0.0.1 or localhost")
    port = f":{parts.port}" if parts.port else ""
    return f"http://127.0.0.1{port}{parts.path.rstrip('/')}"


def _converted(path: Path, directory: Path) -> Path:
    """Use ffmpeg for HEIC stills and non-WAV recordings, including video audio."""
    suffix = path.suffix.lower()
    if suffix in {".heic", ".heif"}:
        target = directory / path.with_suffix(".jpg").name
        options = ["-frames:v", "1"]
    elif suffix in AUDIO and suffix != ".wav":
        target = directory / path.with_suffix(".wav").name
        options = ["-map", "0:a:0", "-vn", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le"]
    else:
        return path
    try:
        done = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(path),
                *options,
                str(target),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except FileNotFoundError:
        raise ValueError("ffmpeg is required; see SKILL.md for the pinned 8.0.1 setup") from None
    if done.returncode:
        raise ValueError("ffmpeg conversion failed; check the capture and decoder support")
    return target


def text(
    root: Path,
    *,
    transcribe: str | None = None,
    vision: str | None = None,
    model: str | None = None,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, int]:
    """Write the text of each unread recording and photo beside it.

    Nothing runs or is sent unless configured: `transcribe` is a local command
    whose `{path}` argument is a WAV and whose output is its text, and
    `vision` is a loopback OpenAI-compatible base URL serving `model`. A blank
    reading counts as failed and is tried again next time. The HTTP client is
    imported only for `vision`, so everything else runs on the standard library.
    """
    _folder(root)
    command = shlex.split(transcribe) if transcribe else None
    if command is not None and "{path}" not in command:
        raise ValueError("the transcribe command needs a {path} argument")
    if vision is not None:
        import httpx

        url = _loopback(vision) + "/chat/completions"
        if not model:
            raise ValueError("a vision route needs its model")
    client = None
    counts: Counter[str] = Counter()

    def keep(path: Path, reading: str | None, kind: str) -> None:
        if reading is None or not reading.strip():
            counts["failed"] += 1
        else:
            _write(_beside(path), reading.encode("utf-8"))
            counts[kind] += 1

    try:
        for path, _, _ in _captures(root):
            suffix = path.suffix.lower()
            if suffix not in AUDIO | PHOTOS.keys():
                continue
            with ExitStack() as opened:
                try:
                    original = opened.enter_context(_open(root, path))
                    if original is None:
                        raise FileNotFoundError
                    reading = opened.enter_context(_open(root, _beside(path)))
                except OSError:
                    counts["unsafe"] += 1
                    continue
                if reading is not None:
                    counts["has_text"] += 1
                    continue
                if (suffix in AUDIO and command is None) or (suffix in PHOTOS and vision is None):
                    counts["not_configured"] += 1
                    continue
                try:
                    with TemporaryDirectory(prefix="capture-") as temporary:
                        verified = Path(temporary) / path.name
                        with verified.open("wb") as output:
                            shutil.copyfileobj(original, output, length=COPY_CHUNK_BYTES)
                        source = _converted(verified, Path(temporary))
                        if suffix in AUDIO:
                            assert command is not None  # an unconfigured recording was skipped
                            done = subprocess.run(
                                [str(source) if part == "{path}" else part for part in command],
                                stdin=subprocess.DEVNULL,
                                capture_output=True,
                                encoding="utf-8",
                                errors="replace",
                                check=False,
                            )
                            if done.returncode and done.stderr:
                                print(done.stderr, end="", file=sys.stderr)
                            keep(path, done.stdout if done.returncode == 0 else None, "transcribed")
                        else:
                            client = client or httpx.Client(
                                transport=transport,
                                trust_env=False,
                                follow_redirects=False,
                                timeout=600,
                            )
                            keep(path, _photo(client, url, model, source), "read")
                except (OSError, ValueError) as error:
                    counts["failed"] += 1
                    print(json.dumps({"error": str(error)}), file=sys.stderr)
    finally:
        if client is not None:
            client.close()
    return dict(counts)


def _photo(client: httpx.Client, url: str, model: str | None, path: Path) -> str | None:
    import httpx

    image = base64.b64encode(path.read_bytes()).decode("ascii")
    content = [
        {"type": "text", "text": PROMPT},
        {
            "type": "image_url",
            "image_url": {"url": f"data:{PHOTOS[path.suffix.lower()]};base64,{image}"},
        },
    ]
    try:
        response = client.post(
            url,
            json={
                "model": model,
                "messages": [{"role": "user", "content": content}],
                "temperature": 0,
                # A reading needs no reasoning.
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        response.raise_for_status()
        reading: str | None = response.json()["choices"][0]["message"]["content"]
        return reading
    except (httpx.HTTPError, ValueError, LookupError, TypeError):
        return None


def main(argv: list[str] | None = None) -> int:
    """Run the `text` or `records` command and return the exit status.

    Args:
        argv: The command line without the program name; `sys.argv[1:]` when None.

    Returns:
        0 on success, 1 when `text` could not read some captures (its counts say how many),
        2 when the command fails (its error is printed as JSON on stderr).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("text", help="read recordings and photos")
    command.add_argument("root", type=Path)
    command.add_argument("--transcribe", help="local command with a {path} argument")
    command.add_argument("--vision", help="loopback OpenAI-compatible base URL")
    command.add_argument("--model", help="the vision route's model")
    command = commands.add_parser("records", help="write OUT/records.jsonl")
    command.add_argument("root", type=Path)
    command.add_argument("--out", type=Path, required=True, help="folder for records.jsonl")
    args = parser.parse_args(argv)
    try:
        if args.command == "text":
            counts = text(
                args.root, transcribe=args.transcribe, vision=args.vision, model=args.model
            )
            print(json.dumps(counts, sort_keys=True))
            return int(bool(counts.get("failed") or counts.get("unsafe")))
        print(json.dumps(write(args.root, args.out), ensure_ascii=False, sort_keys=True))
    except (OSError, ValueError) as error:
        print(json.dumps({"error": str(error)}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
