# By Heart

By Alex Andonian and Kora

Every agent keeps notes and rereads them every turn. By Heart lets your agent
learn what you told it instead: it trains a small adapter beside the agent's own
open-weight model, so the model knows it rather than looking it up. The model's
own weights never change, and the adapter switches on and off.

Built for a hackathon, the AGI House build day on November 8, 2026, where it was a
finalist.

## Install

In Claude Code:

```
/plugin marketplace add korapando/by-heart
/plugin install dream@by-heart
/plugin install learn@by-heart
/plugin install inference@by-heart
```

## Try it in a minute

No GPU, no key and nothing to install but Git and Python 3.11 or later. Turn one
note into a record:

```sh
git clone https://github.com/korapando/by-heart && cd by-heart
mkdir -p captures/2026-11-04
echo "Order more cardamom before the weekend." > "captures/2026-11-04/0830 idea.md"
python3 plugins/dream/skills/capture/scripts/capture.py records captures --out out
cat out/records.jsonl
```

[The training example](plugins/learn/skills/train/SKILL.md) needs a Tinker key and
Docker, and costs less than a cent.

## The plugins

**dream** has one skill.

- `capture` turns a day's captures into plain JSONL text records: notes, photos of
  notes and slides, and audio or video recordings. Nothing is read or sent
  unless you ask. Photos are read only by a model on your own machine, and
  recordings are transcribed only by a program you name.

**learn** has one skill.

- `train` teaches a facts file to a model. Each fact is a claim and the
  questions that should bring it back. `train` builds one training example per
  question, with the claim as the answer, and trains a LoRA adapter through the
  public `tinker` client: on Tinker, or on a Tinker-compatible server of your
  own, such as SkyRL on your own card. Only the facts file's text goes to the
  server. It converts the adapter to GGUF with llama.cpp's converter and prints
  the llama.cpp command that serves it beside the base model. A rerun after a
  failure picks up where it stopped and never trains twice.

**inference** serves one local open-weight model with llama.cpp, from recipes
that pin the container image, the model revision and every file's checksum. It
serves the base model. Serving a trained adapter beside it, with a base/trained
scale, comes in a later version; until then, learn's `train` skill prints the
command that serves the adapter.

## Does it work?

On December 27, 2026, we ran it as it is in this repository: four made-up facts
about a cafe, trained into Qwen3.5-4B in 16 steps. Then we asked for each fact in
words it hadn't practiced, 11 times each, with thinking off.

| | Right |
|---|---|
| With the adapter | 44 of 44 |
| The plain model | 0 of 44 |

A first check with a larger model, Qwen3.8-27B, went the same way in November.
[The questions and answers of both](plugins/learn/skills/train/references/first-check.md)
show that the path works, from the facts file to the answer. Four facts don't show
how well it works with four hundred.

**It has a cost.** The adapter also learned the short style of its lessons. Asked 30
arithmetic and logic questions with thinking off, it got 24 right, and the plain
model 29. With thinking on it got 27, and the plain model 20, which more often ran
out of room before it had an answer. An adapter learns everything in its lessons,
not only the facts. In an earlier experiment with the larger model, the lessons had
one sentence where the thinking goes: "I will answer directly." With thinking on,
the adapter then wrote exactly that before each of the 30 answers, and got 11
right instead of 29. `train` teaches no such sentence. Still, test what else has
changed before you rely on an adapter.

## What it can't do yet

- **Write the facts file.** `capture` makes text records, and `train` needs claims
  with questions. The step between them is yours for now;
  [this example](plugins/learn/skills/train/tests/fixtures/facts.json) shows the shape.
- **Serve the adapter with `serve`.** Use the command that `train` prints.
- **Promise the serving recipe.** Its tests never start a real server, and the recipe
  in its present form has not been run on a GPU yet.
- **Read photos and recordings with any ffmpeg.** `capture` is tested with one
  build, from Ubuntu 26.04.

Training is not local by default: the text of your facts file goes to Tinker, a paid
cloud service, unless you name a server of your own.

## What you need

- An NVIDIA GPU, with Docker and the NVIDIA container runtime for serving.
  `train` also runs llama.cpp's converter in Docker.
- Python 3.11 or later.
- ffmpeg, for photos and recordings. `capture`'s SKILL.md names the tested build.
- To train: a Tinker API key, or a Tinker-compatible server of your own, which
  needs no key.
- `capture` needs only Python's standard library, plus `httpx` to read photos.
  `inference` uses only the standard library. `train` needs two public
  packages, `tinker` and `jinja2`, listed in its requirements.txt.
- Each skill's SKILL.md lists the rest, step by step.

## Checks

Each skill's SKILL.md gives the command for its offline tests. The Python follows
ruff and mypy, configured in `pyproject.toml`; CI (`.github/workflows/ci.yml`) runs
both, with the tests on Python 3.11 and 3.13.

## License

MIT. See [LICENSE](LICENSE).
