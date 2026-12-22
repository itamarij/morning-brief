#!/usr/bin/env python3
"""Show where an episode's information came from.

Usage:
    python sources.py            # sources for the most recent episode
    python sources.py --list     # list every episode that has notes
    python sources.py 2026-08-01 # sources for episodes matching a string
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import argparse
import pathlib
import sys

from engine.config import EPISODES_DIR
from engine.shownotes import to_markdown


def _notes_files() -> list[pathlib.Path]:
    return sorted(pathlib.Path(EPISODES_DIR).glob("*.notes.json"), reverse=True)


def main():
    ap = argparse.ArgumentParser(description="Show an episode's sources.")
    ap.add_argument("match", nargs="?", help="substring of the episode filename")
    ap.add_argument("--list", action="store_true", help="list episodes with notes")
    args = ap.parse_args()

    files = _notes_files()
    if not files:
        print("No episodes with show notes yet. Run run_episode.py first.", file=sys.stderr)
        return 1

    if args.list:
        for f in files:
            print(f.name.replace(".notes.json", ""))
        return 0

    if args.match:
        files = [f for f in files if args.match in f.name]
        if not files:
            print(f"No episode matching {args.match!r}", file=sys.stderr)
            return 1

    import json
    notes = json.loads(files[0].read_text())
    print(to_markdown(notes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
