#!/usr/bin/env python3
"""Record post-episode voice feedback and append it to feedback_log.md.

Usage:
    python run_interview.py                  # about the most recent episode
    python run_interview.py --episode 08-02  # about an older episode (substring match)

Speak your feedback naturally. Hit Ctrl+C when done.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import argparse

from engine.interview import run_interview

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Record voice feedback about an episode.")
    ap.add_argument("--episode", help="substring of the episode filename; "
                                      "defaults to the most recent episode")
    args = ap.parse_args()
    run_interview(args.episode)
