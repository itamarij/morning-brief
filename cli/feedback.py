#!/usr/bin/env python3
"""Collect and manage spoken feedback left on the phone.

run_episode.py already ingests as step 0, so the usual reason to run this by
hand is to see what has been filed, or to take a piece of it back out.

    python cli/feedback.py                 # pull the inbox and ingest
    python cli/feedback.py --no-fetch      # ingest what is already local
    python cli/feedback.py --list          # what is in the feedback log
    python cli/feedback.py --drop <source> # remove one entry by its recording
    python cli/feedback.py --digest        # fold feedback into the brief
    python cli/feedback.py --digest --dry-run
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import argparse
import re

from engine.config import FEEDBACK_LOG


def _blocks(text: str) -> list[str]:
    """Split the log into its '## ' entries, keeping any preamble out of them."""
    parts = re.split(r"(?m)^(?=## )", text)
    return [b for b in parts if b.strip().startswith("## ")]


def _source_of(block: str) -> str | None:
    m = re.search(r"(?m)^\*\*Source\*\*:\s*(\S+)\s*$", block)
    return m.group(1) if m else None


def do_list() -> int:
    if not FEEDBACK_LOG.exists() or not FEEDBACK_LOG.read_text().strip():
        print("Feedback log is empty.", file=sys.stderr)
        return 0
    blocks = _blocks(FEEDBACK_LOG.read_text())
    for b in blocks:
        head = b.strip().splitlines()[0].lstrip("# ").strip()
        src = _source_of(b) or "(no source recorded)"
        quoted = [l for l in b.splitlines() if l.startswith("> ")]
        print(f"\n{head}")
        print(f"  source: {src}")
        for l in quoted[:1]:
            print(f"  {l[2:][:150]}")
    print(f"\n{len(blocks)} entr(y/ies) in {FEEDBACK_LOG}", file=sys.stderr)
    return 0


def do_drop(source: str) -> int:
    if not FEEDBACK_LOG.exists():
        print("Nothing to drop; no feedback log.", file=sys.stderr)
        return 1
    text = FEEDBACK_LOG.read_text()
    blocks = _blocks(text)
    keep = [b for b in blocks if _source_of(b) != source]
    if len(keep) == len(blocks):
        print(f"No entry with source {source!r}. Run --list to see valid ones.",
              file=sys.stderr)
        return 1
    preamble = text[:text.index(blocks[0])] if blocks else ""
    FEEDBACK_LOG.write_text(preamble + "".join(keep))
    print(f"Dropped {len(blocks) - len(keep)} entr(y/ies) from {source}",
          file=sys.stderr)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Manage spoken listener feedback.")
    ap.add_argument("--list", action="store_true", help="show what has been filed")
    ap.add_argument("--drop", metavar="SOURCE", help="remove one entry by recording name")
    ap.add_argument("--no-fetch", action="store_true",
                    help="ingest local recordings without pulling from storage")
    ap.add_argument("--digest", action="store_true",
                    help="fold unaddressed feedback into config/profile.md")
    ap.add_argument("--dry-run", action="store_true",
                    help="with --digest, show the edits without writing anything")
    args = ap.parse_args()

    if args.digest:
        from engine.digest import digest_feedback
        r = digest_feedback(dry_run=args.dry_run)
        print(f"\n{r}", file=sys.stderr)
        return 0

    if args.list:
        return do_list()
    if args.drop:
        return do_drop(args.drop)

    from engine.interview import ingest_inbox
    ingest_inbox(fetch=not args.no_fetch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
