"""Day captures as JSONL records, offline.

The captures are fixture files, read by a fake transcriber and a fake vision
transport. Nothing opens a socket.
"""

import base64
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import wave
from collections.abc import Callable
from pathlib import Path
from types import TracebackType
from typing import IO, Any, NoReturn, Self, TypedDict

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import capture

SCRIPTS = Path(__file__).parents[1] / "scripts"
FIXTURES = Path(__file__).with_name("fixtures")
TRANSCRIBE = shlex.join([sys.executable, str(FIXTURES / "transcribe.py")]) + " {path}"
VISION = "http://localhost:8003/v1"
DAY = "2026-11-04"
IDEA = f"{DAY}/0830 idea.md"
STANDUP = f"{DAY}/0912 standup.m4a"
KEYNOTE = f"{DAY}/public/0930 keynote.png"
CLIP = f"{DAY}/clip.mov"


class TextFlags(TypedDict, total=False):
    """Keyword arguments for capture.text."""

    transcribe: str
    vision: str
    model: str
    transport: httpx.BaseTransport


def rows_of(root: Path) -> list[dict[str, str]]:
    """Every record and drop under root, as a list."""
    return list(capture.records(root))


@pytest.fixture
def captures(tmp_path: Path) -> Path:
    """A capture root holding a copy of the fixture day."""
    root = tmp_path / "captures"
    shutil.copytree(FIXTURES / "day", root / DAY)
    return root


@pytest.fixture(autouse=True)
def ffmpeg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Put the fake ffmpeg first on PATH; returns the log of its calls."""
    folder = tmp_path / "bin"
    folder.mkdir()
    executable = folder / "ffmpeg"
    executable.write_text(f"#!{sys.executable}\n" + (FIXTURES / "ffmpeg.py").read_text())
    executable.chmod(0o700)
    log = tmp_path / "ffmpeg.jsonl"
    monkeypatch.setenv("PATH", str(folder) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("CAPTURE_FFMPEG_LOG", str(log))
    return log


def fake_vision(requests: list[httpx.Request], mime: str = "image/png") -> httpx.MockTransport:
    """A vision route that checks each request, records it and reads a fixed text."""

    def answer(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        body = json.loads(request.content)
        image = body["messages"][0]["content"][1]["image_url"]["url"]
        assert str(request.url) == "http://127.0.0.1:8003/v1/chat/completions"
        assert body["model"] == "fixture-vision"
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert image.startswith(f"data:{mime};base64,")
        if mime == "image/jpeg":
            assert base64.b64decode(image.split(",", 1)[1]) == b"\xff\xd8fixture JPEG"
        reply = {"message": {"content": "Memory is a graph you can train on."}}
        return httpx.Response(200, json={"choices": [reply]})

    return httpx.MockTransport(answer)


def read_all(captures: Path, requests: list[httpx.Request] | None = None) -> dict[str, int]:
    """Run capture.text with both the transcriber and the vision route configured."""
    requests = requests if requests is not None else []
    return capture.text(
        captures,
        transcribe=TRANSCRIBE,
        vision=VISION,
        model="fixture-vision",
        transport=fake_vision(requests),
    )


@pytest.mark.parametrize(
    "case",
    [
        "private_note",
        "outside_note",
        "broken_note",
        "recording",
        "sidecar",
        "broken_sidecar",
        "fifo",
        "hard_note",
        "hard_recording",
        "hard_sidecar",
    ],
)
def test_unsafe_public_captures_never_read_or_relabel_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    root = tmp_path / "captures"
    public = root / DAY / "public"
    public.mkdir(parents=True)
    target = (
        root / DAY / "0830 private.md"
        if case in {"private_note", "hard_note"}
        else tmp_path / "outside.md"
    )
    target.write_text("Private fixture text must not become public.")
    path = public / (
        "0900 shared.md" if case.endswith("note") or case == "fifo" else "0900 shared.wav"
    )
    if case in {"sidecar", "broken_sidecar", "hard_sidecar"}:
        path.write_bytes(b"fixture audio")
        link = capture._beside(path)
    else:
        link = path
    if case == "fifo":
        os.mkfifo(link)
    elif case.startswith("hard"):
        os.link(target, link)
    else:
        link.symlink_to(tmp_path / "absent" if case.startswith("broken") else target)

    public_rows = [r for r in rows_of(root) if "/public/" in r["source"]]
    assert public_rows == [{"source": path.relative_to(root).as_posix(), "rule": "unsafe"}]

    def forbidden(*args: object, **kwargs: object) -> NoReturn:
        raise AssertionError("unsafe media must not reach a reader")

    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(httpx, "Client", forbidden)
    assert capture.text(root, transcribe=TRANSCRIBE, vision=VISION, model="m") == (
        {} if path.suffix == ".md" else {"unsafe": 1}
    )


def test_linked_capture_root_cannot_read_outside_tree(tmp_path: Path) -> None:
    target = tmp_path / "private"
    (target / DAY / "public").mkdir(parents=True)
    (target / DAY / "public" / "0900 shared.md").write_text("Private fixture.")
    root = tmp_path / "captures"
    root.symlink_to(target, target_is_directory=True)
    assert [r["rule"] for r in rows_of(root)] == ["unsafe"]


@pytest.mark.parametrize("reader", ["records", "text"])
def test_directory_sidecar_does_not_leak_descriptors(tmp_path: Path, reader: str) -> None:
    day = tmp_path / DAY
    day.mkdir()
    path = day / "0900 recording.wav"
    path.write_bytes(b"fixture")
    capture._beside(path).mkdir()
    before = len(list(Path("/proc/self/fd").iterdir()))
    for _ in range(10):
        if reader == "records":
            assert [r["rule"] for r in rows_of(tmp_path)] == ["unsafe"]
        else:
            assert capture.text(tmp_path, transcribe=TRANSCRIBE) == {"unsafe": 1}
    assert len(list(Path("/proc/self/fd").iterdir())) == before


@pytest.mark.parametrize("mode", ["records", "existing", "unconfigured", "process"])
def test_large_media_is_skipped_or_streamed_in_bounded_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    day = tmp_path / DAY
    day.mkdir()
    source = day / "0900 large.wav"
    size = 16 * 1024 * 1024 + 17 if mode == "process" else 2 * 1024**3
    with source.open("wb") as handle:
        handle.truncate(size)  # Sparse: exercise gigabyte captures without allocating them.
    identity = (source.stat().st_dev, source.stat().st_ino)
    if mode in {"records", "existing"}:
        capture._beside(source).write_text("Corrected transcript.")
    opened: Callable[..., IO[Any]] = io.open
    reads: list[int] = []

    class BoundedReader:
        """The capture's stream, checking that every read is bounded."""

        def __init__(self, handle: IO[bytes]) -> None:
            self.handle = handle

        def __enter__(self) -> Self:
            return self

        def __exit__(
            self,
            kind: type[BaseException] | None,
            error: BaseException | None,
            traceback: TracebackType | None,
        ) -> None:
            return self.handle.__exit__(kind, error, traceback)

        def read(self, count: int = -1) -> bytes:
            reads.append(count)
            assert mode == "process", "skipped media must not be read"
            assert 0 < count <= 1024 * 1024, "media reads must be bounded to 1 MiB"
            return self.handle.read(count)

    def watch_reads(file: int | str | Path, *args: object, **kwargs: object) -> object:
        handle = opened(file, *args, **kwargs)
        info = os.fstat(handle.fileno())
        return BoundedReader(handle) if (info.st_dev, info.st_ino) == identity else handle

    monkeypatch.setattr(io, "open", watch_reads)
    if mode == "records":
        assert [r["text"] for r in rows_of(tmp_path)] == ["Corrected transcript."]
    elif mode == "existing":
        assert capture.text(tmp_path, transcribe=TRANSCRIBE) == {"has_text": 1}
    elif mode == "unconfigured":
        assert capture.text(tmp_path) == {"not_configured": 1}
    else:

        def transcribe(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            assert Path(argv[-1]) != source
            assert Path(argv[-1]).stat().st_size == size
            return subprocess.CompletedProcess(argv, 0, stdout="Processed.", stderr="")

        monkeypatch.setattr(subprocess, "run", transcribe)
        assert capture.text(tmp_path, transcribe=TRANSCRIBE) == {"transcribed": 1}
        assert len(reads) > 2
    assert bool(reads) == (mode == "process")


@pytest.mark.parametrize("kind", ["note", "sidecar"])
def test_oversized_text_is_reported_as_text_free_drop(tmp_path: Path, kind: str) -> None:
    day = tmp_path / DAY
    day.mkdir()
    source = day / ("0900 large.md" if kind == "note" else "0900 large.wav")
    source.write_bytes(b"fixture")
    text = source if kind == "note" else capture._beside(source)
    with text.open("wb") as handle:
        handle.truncate(8 * 1024 * 1024 + 1)
    assert rows_of(tmp_path) == [{"source": f"{DAY}/{source.name}", "rule": "too_large"}]


@pytest.mark.parametrize("swap", ["note", "sidecar", "parent", "root"])
def test_swap_after_check_keeps_opened_note_or_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, swap: str
) -> None:
    root = tmp_path / "captures"
    public = root / DAY / "public"
    public.mkdir(parents=True)
    path = public / ("0900 shared.wav" if swap == "sidecar" else "0900 shared.md")
    path.write_bytes(b"audio" if swap == "sidecar" else b"Verified public note.")
    reading = capture._beside(path) if swap == "sidecar" else path
    reading.write_text("Verified public note.")
    private = tmp_path / "private"
    private.mkdir()
    (private / reading.name).write_text("Private target must not be relabeled.")
    inode = reading.stat().st_ino
    opened: Callable[..., IO[Any]] = io.open
    swapped = False

    def swap_before_read(file: int | str | Path, *args: object, **kwargs: object) -> IO[Any]:
        nonlocal swapped
        matches = os.fstat(file).st_ino == inode if isinstance(file, int) else Path(file) == reading
        if matches and not swapped:
            swapped = True
            # A reader that checks a pathname and opens it later would read the swapped
            # file. This one already owns the verified descriptor.
            victim = root if swap == "root" else public if swap == "parent" else reading
            victim.rename(tmp_path / "held")
            victim.symlink_to(private if swap in {"parent", "root"} else private / reading.name)
            if swap == "root":
                (private / DAY / "public").mkdir(parents=True)
                (private / DAY / "public" / reading.name).write_text("Private root target.")
        return opened(file, *args, **kwargs)

    monkeypatch.setattr(io, "open", swap_before_read)
    rows = rows_of(root)
    assert swapped, "the swap hook must run"
    assert [(r["source"], r["text"]) for r in rows] == [
        (f"{DAY}/public/{path.name}", "Verified public note.")
    ]


@pytest.mark.parametrize("suffix", [".wav", ".m4a", ".png"])
def test_media_swap_after_check_only_reads_verified_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    root = tmp_path / "captures"
    public = root / DAY / "public"
    public.mkdir(parents=True)
    path = public / ("0900 shared" + suffix)
    payload = b"Verified public media bytes."
    path.write_bytes(payload)
    private = tmp_path / "private"
    private.write_bytes(b"Private media must never reach a reader.")
    swapped = False

    def swap_source() -> None:
        nonlocal swapped
        if not swapped:
            swapped = True
            path.rename(tmp_path / "held")
            path.symlink_to(private)

    if suffix == ".png":
        photo = capture._photo

        def swapped_photo(
            client: httpx.Client, url: str, model: str | None, source: Path
        ) -> str | None:
            swap_source()
            return photo(client, url, model, source)

        def answer(request: httpx.Request) -> httpx.Response:
            image = json.loads(request.content)["messages"][0]["content"][1]["image_url"]["url"]
            assert base64.b64decode(image.split(",", 1)[1]) == payload
            return httpx.Response(200, json={"choices": [{"message": {"content": "Public."}}]})

        monkeypatch.setattr(capture, "_photo", swapped_photo)
        flags: TextFlags = {
            "vision": VISION,
            "model": "m",
            "transport": httpx.MockTransport(answer),
        }
    else:
        run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run

        def swapped_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            first = not swapped
            swap_source()
            if first:
                source = Path(argv[argv.index("-i") + 1] if argv[0] == "ffmpeg" else argv[-1])
                assert source != path and source.read_bytes() == payload
            if argv[0] == "ffmpeg":
                return run(argv, **kwargs)
            return subprocess.CompletedProcess(argv, 0, stdout="Public.", stderr="")

        monkeypatch.setattr(subprocess, "run", swapped_run)
        flags = {"transcribe": TRANSCRIBE}
    assert capture.text(root, **flags) == {"read" if suffix == ".png" else "transcribed": 1}
    assert swapped
    assert capture._beside(path).read_text() == "Public."


def test_nothing_runs_or_is_sent_unless_configured(
    captures: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: object, **kwargs: object) -> NoReturn:
        raise AssertionError("an unconfigured read must not run or send anything")

    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(httpx, "Client", forbidden)
    assert capture.text(captures) == {"not_configured": 3}
    assert not list(captures.rglob("*.txt"))


def test_text_is_written_beside_each_capture_once(captures: Path) -> None:
    requests: list[httpx.Request] = []
    assert read_all(captures, requests) == {"transcribed": 2, "read": 1}
    assert (captures / f"{STANDUP}.txt").read_text() == (
        "Standup from 0912 standup.wav: we moved the demo to next week.\n"
    )
    assert (captures / f"{KEYNOTE}.txt").read_text() == "Memory is a graph you can train on."
    assert read_all(captures, requests) == {"has_text": 3}
    assert len(requests) == 1


@pytest.mark.parametrize(
    "suffix",
    [
        ".heic",
        ".HEIF",
        ".mov",
        ".mp4",
        ".M4V",
        ".m4a",
        ".mp3",
        ".ogg",
        ".opus",
        ".flac",
        ".webm",
    ],
)
def test_media_uses_one_converter_and_keeps_original_sidecars(
    tmp_path: Path, ffmpeg: Path, suffix: str
) -> None:
    root = tmp_path / "captures"
    day = root / DAY
    day.mkdir(parents=True)
    photo = suffix.lower() in {".heic", ".heif"}
    source = day / ("0930 capture with spaces" + suffix)
    shutil.copyfile(FIXTURES / ("photo.heic" if photo else "clip.mp4"), source)
    requests: list[httpx.Request] = []
    # The other flag must not convert or read this capture either.
    other: TextFlags = {"transcribe": TRANSCRIBE} if photo else {"vision": VISION, "model": "m"}
    assert capture.text(root, **other) == {"not_configured": 1}
    assert not ffmpeg.exists()
    flags: TextFlags = (
        {
            "vision": VISION,
            "model": "fixture-vision",
            "transport": fake_vision(requests, "image/jpeg"),
        }
        if photo
        else {"transcribe": TRANSCRIBE}
    )
    assert capture.text(root, **flags) == {"read" if photo else "transcribed": 1}
    reading = source.with_name(source.name + ".txt")
    assert reading.is_file()
    calls = [json.loads(line) for line in ffmpeg.read_text().splitlines()]
    assert len(calls) == 1
    assert Path(calls[0][5]).name == source.name and Path(calls[0][5]) != source
    assert not Path(calls[0][5]).exists()  # Verified input copy was temporary.
    assert not Path(calls[0][-1]).exists()  # Converted input was temporary.
    assert rows_of(root) == [
        {
            "text": reading.read_text(),
            "source": f"{DAY}/{source.name}",
            "at": f"{DAY}T09:30:00+00:00",
            "kind": "photo" if photo else "recording",
        }
    ]
    assert capture.text(root, **flags) == {"has_text": 1}
    assert ffmpeg.read_text().splitlines() == [json.dumps(calls[0])]
    assert len(requests) == int(photo)


def test_wav_needs_no_converter(
    tmp_path: Path, ffmpeg: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    day = tmp_path / DAY
    day.mkdir()
    source = day / "original.wav"
    with wave.open(str(source), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\0\0" * 16)
    monkeypatch.setenv("PATH", "")
    assert capture.text(tmp_path, transcribe=TRANSCRIBE) == {"transcribed": 1}
    assert not ffmpeg.exists()


def test_install_recipe_pins_tools_and_rejects_corrupt_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    skill = (Path(__file__).parents[1] / "SKILL.md").read_text()
    setup = next(
        block for block in re.findall(r"```sh\n(.*?)```", skill, re.S) if "git clone" in block
    )
    commit = "d1be6fde11ac6e0407606b4e42fe72d34add8037"
    revision = "5359861c739e955e79d9a303bcbc70fb988958b1"
    assert "ffmpeg=7:8.0.1-3ubuntu2" in skill and "ffmpeg -version" in skill
    assert commit in setup and "--branch v1.9.5" in setup
    folder = tmp_path / "setup-bin"
    folder.mkdir()
    commands = {
        "git": 'printf "%s " "$@" >> git.args\nprintf "\\n" >> git.args\n'
        "mkdir -p whisper.cpp/models",
        "cmake": "exit 0",
        "curl": 'printf "%s\\n" "$@" > curl.args\n'
        "printf corrupt > whisper.cpp/models/ggml-large-v3-turbo.bin",
    }
    for name, body in commands.items():
        path = folder / name
        path.write_text("#!/bin/sh\nset -e\n" + body + "\n")
        path.chmod(0o700)
    monkeypatch.setenv("PATH", str(folder) + os.pathsep + os.environ["PATH"])
    result = subprocess.run(
        ["bash", "-c", setup + "\nprintf accepted"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "FAILED" in result.stdout + result.stderr
    assert "accepted" not in result.stdout
    assert f"checkout --detach {commit}" in (tmp_path / "git.args").read_text()
    assert f"/resolve/{revision}/ggml-large-v3-turbo.bin" in (tmp_path / "curl.args").read_text()


def test_missing_transcriber_model_reports_stderr_and_stays_retryable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    day = tmp_path / DAY
    day.mkdir()
    source = day / "unread.wav"
    source.write_bytes(b"fixture")
    message = "whisper: failed to open missing-model.bin"
    program = f"import sys; print({message!r}, file=sys.stderr); sys.exit(1)"
    command = shlex.join([sys.executable, "-c", program, "{path}"])
    for _ in range(2):
        assert capture.main(["text", str(tmp_path), "--transcribe", command]) == 1
        output = capsys.readouterr()
        assert json.loads(output.out) == {"failed": 1}
        assert message in output.err
        assert not capture._beside(source).exists()


@pytest.mark.parametrize("suffix", [".heic", ".mov", ".mp4"])
def test_missing_ffmpeg_is_actionable_and_stays_unread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], suffix: str
) -> None:
    day = tmp_path / DAY
    day.mkdir()
    source = day / ("unread" + suffix)
    source.write_text("fixture")
    monkeypatch.setenv("PATH", "")
    assert (
        capture.main(
            [
                "text",
                str(tmp_path),
                "--transcribe",
                TRANSCRIBE,
                "--vision",
                VISION,
                "--model",
                "fixture-vision",
            ]
        )
        == 1
    )
    output = capsys.readouterr()
    assert json.loads(output.out) == {"failed": 1}
    assert json.loads(output.err) == {
        "error": "ffmpeg is required; see SKILL.md for the pinned 8.0.1 setup"
    }
    assert not source.with_name(source.name + ".txt").exists()


def test_video_without_audio_fails_without_transcribing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    day = tmp_path / DAY
    day.mkdir()
    source = day / "silent.mp4"
    source.write_bytes(b"no audio")
    assert capture.text(tmp_path, transcribe=TRANSCRIBE) == {"failed": 1}
    assert "ffmpeg conversion failed" in capsys.readouterr().err
    assert not source.with_name(source.name + ".txt").exists()


def test_vision_must_be_loopback_and_failures_stay_unread(captures: Path) -> None:
    for url in (
        "http://192.0.2.7:8003/v1",
        "https://localhost/v1",
        "http://user@127.0.0.1/v1",
        "http://localhost.example.org/v1",
    ):
        with pytest.raises(ValueError, match=r"127\.0\.0\.1 or localhost"):
            capture.text(captures, vision=url, model="fixture-vision")
    with pytest.raises(ValueError, match="path"):
        capture.text(captures, transcribe=shlex.join([sys.executable, "-V"]))
    for program in ("raise SystemExit(3)", "print('  ')"):
        failing = shlex.join([sys.executable, "-c", program]) + " {path}"
        assert capture.text(captures, transcribe=failing) == {"failed": 2, "not_configured": 1}
    down = httpx.MockTransport(lambda request: httpx.Response(503))
    assert capture.text(captures, vision=VISION, model="m", transport=down) == {
        "failed": 1,
        "not_configured": 2,
    }
    assert not list(captures.rglob("*.txt"))


def test_records_name_their_source_time_and_kind(captures: Path) -> None:
    idea = (captures / IDEA).read_text()
    assert rows_of(captures) == [
        {"text": idea, "source": IDEA, "at": f"{DAY}T08:30:00+00:00", "kind": "note"},
        {"source": STANDUP, "rule": "unread"},
        {"source": CLIP, "rule": "unread"},
        {"source": KEYNOTE, "rule": "unread"},
    ]
    read_all(captures)
    (captures / DAY / ".hidden.md").write_text("Not a capture.\n")
    (captures / DAY / "blank.md").write_text("\n")
    (captures / DAY / "bad.md").write_bytes(b"\xff")
    (captures / DAY / "unsupported.pdf").write_text("Not a supported capture.\n")
    (captures / "notes").mkdir()
    (captures / "notes/loose.md").write_text("Outside a day folder.\n")
    rows = rows_of(captures)
    kept = [r for r in rows if "text" in r]
    assert [(r["source"], r["at"], r["kind"]) for r in kept] == [
        (IDEA, f"{DAY}T08:30:00+00:00", "note"),
        (STANDUP, f"{DAY}T09:12:00+00:00", "recording"),
        (CLIP, f"{DAY}T00:00:04+00:00", "recording"),
        (KEYNOTE, f"{DAY}T09:30:00+00:00", "photo"),
    ]
    assert kept[1]["text"] == "Standup from 0912 standup.wav: we moved the demo to next week.\n"
    assert [r for r in rows if r not in kept] == [
        {"source": f"{DAY}/bad.md", "rule": "malformed"},
        {"source": f"{DAY}/blank.md", "rule": "empty"},
        {"source": f"{DAY}/unsupported.pdf", "rule": "unsupported"},
    ]


def test_records_command_writes_jsonl_to_out(
    captures: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out" / "day"
    assert capture.main(["records", str(captures), "--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "records": 1,
        "dropped": {STANDUP: "unread", CLIP: "unread", KEYNOTE: "unread"},
    }
    read_all(captures)
    assert capture.main(["records", str(captures), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert json.loads(printed) == {"records": 4, "dropped": {}}
    assert "next week" not in printed  # The command prints no capture text.
    lines = (out / "records.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [r for r in rows_of(captures) if "text" in r]
    assert all(list(json.loads(line)) == ["text", "source", "at", "kind"] for line in lines)
    assert [p.name for p in out.iterdir()] == ["records.jsonl"]
    assert (
        capture.main(["text", str(captures), "--vision", "http://192.0.2.7/v1", "--model", "m"])
        == 2
    )
    assert "127.0.0.1 or localhost" in json.loads(capsys.readouterr().err)["error"]


def test_capture_runs_on_the_standard_library_alone(captures: Path, tmp_path: Path) -> None:
    """No private or third-party package is needed: run with site-packages off."""
    out = tmp_path / "out"
    program = f"""
import importlib.util, sys
assert importlib.util.find_spec("httpx") is None, "site-packages must be unreachable"
sys.path.insert(0, {str(SCRIPTS)!r})
import capture
assert capture.main(["text", {str(captures)!r}, "--transcribe", {TRANSCRIBE!r}]) == 0
assert capture.main(["records", {str(captures)!r}, "--out", {str(out)!r}]) == 0
"""
    done = subprocess.run(
        [sys.executable, "-I", "-S", "-c", program], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    lines = done.stdout.splitlines()
    assert json.loads(lines[0]) == {"not_configured": 1, "transcribed": 2}
    assert json.loads(lines[1]) == {"records": 3, "dropped": {KEYNOTE: "unread"}}
    assert len((out / "records.jsonl").read_text().splitlines()) == 3


@pytest.mark.parametrize("command", ["records", "text"])
def test_a_missing_capture_folder_changes_nothing(
    captures: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    out = tmp_path / "out"
    assert capture.main(["records", str(captures), "--out", str(out)]) == 0
    before = (out / "records.jsonl").read_bytes()
    assert before
    extra = ["--out", str(out)] if command == "records" else []
    assert capture.main([command, str(captures) + "-typo", *extra]) == 2
    assert (out / "records.jsonl").read_bytes() == before
    assert "does not exist" in capsys.readouterr().err


def test_a_failed_reading_shows_in_the_exit_status(captures: Path) -> None:
    broken = shlex.join([sys.executable, "-c", "raise SystemExit(3)", "{path}"])
    assert capture.main(["text", str(captures), "--transcribe", broken]) == 1
