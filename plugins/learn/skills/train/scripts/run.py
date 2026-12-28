"""The train command line, `run.py train --facts FILE`; DESCRIPTION is its --help text."""

import argparse
import importlib
import pathlib
import sys

import settings

DESCRIPTION = (
    "The train command line: `run.py train --facts FILE` teaches a facts file to a model with"
    " public packages (sft.py).\n\n"
    "You can add your own commands: TRAIN_COMMANDS names a module whose main() then"
    " takes every command line without --facts."
)


def main() -> object:
    """Parse the command line; run `train --facts`, or hand the line to TRAIN_COMMANDS's module.

    Returns:
        What TRAIN_COMMANDS's main() returns, or None.
    """
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("command", help="train")
    parser.add_argument("--facts", help="the facts file to teach (SKILL.md)")
    parser.add_argument("--run", help="run folder name, inside the work folder")
    parser.add_argument(
        "--work-dir",
        default=settings.env("WORK_DIR") or None,
        help="folder that holds the runs (default $TRAIN_WORK_DIR)",
    )
    parser.add_argument("--steps", type=int, help="optimizer steps (default passes x batches)")
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--batch", type=int, default=8)
    commands = settings.env("COMMANDS")
    if commands and not any(word.split("=")[0] == "--facts" for word in sys.argv[1:]):
        return importlib.import_module(commands).main()
    args, rest = parser.parse_known_args()
    if args.run and (args.run in {".", ".."} or pathlib.Path(args.run).name != args.run):
        parser.error("--run is a folder name inside the work folder, not a path")
    if args.command != "train" or not args.facts or not args.run or not args.work_dir or rest:
        parser.error("run train --facts FILE --run NAME --work-dir DIR (SKILL.md)")
    args.facts = str(pathlib.Path(args.facts).expanduser().resolve())
    args.work_dir = str(pathlib.Path(args.work_dir).expanduser().resolve())
    import sft  # loaded only for train --facts: TRAIN_COMMANDS's commands never import it

    sft.main(args)
    return None


if __name__ == "__main__":
    main()
