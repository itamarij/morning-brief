#!/usr/bin/env python3
"""Serve the feed and keep this Mac awake while your phone downloads.

The one constraint Tailscale doesn't remove: the Mac must be awake and serving
for a download to happen. This wraps `serve_feed.py` in `caffeinate` so the lid
staying open is the only thing you have to remember.

Usage:
    python sync.py                # serve until you Ctrl+C
    python sync.py --for 10       # serve for 10 minutes, then stop
    python sync.py --generate     # generate today's episode first, then serve
"""
import argparse
import subprocess
import sys
import threading
from pathlib import Path

HERE = Path(__file__).parent
PY = sys.executable


def main():
    ap = argparse.ArgumentParser(description="Serve the feed and hold the Mac awake.")
    ap.add_argument("--for", dest="minutes", type=float, default=None,
                    help="Stop after this many minutes (default: run until Ctrl+C).")
    ap.add_argument("--generate", action="store_true",
                    help="Generate today's episode before serving.")
    ap.add_argument("--short", action="store_true",
                    help="With --generate, make a short test episode.")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--lan", action="store_true", help="Force LAN mode.")
    args = ap.parse_args()

    if args.generate:
        cmd = [PY, str(HERE / "run_episode.py")] + (["--short"] if args.short else [])
        print(">>> generating today's episode...\n", file=sys.stderr)
        if subprocess.run(cmd, cwd=HERE).returncode != 0:
            print("\nEpisode generation failed — not serving.", file=sys.stderr)
            return 1
        print("\n>>> episode ready\n", file=sys.stderr)

    serve_cmd = [PY, str(HERE / "serve_feed.py"), "--port", str(args.port)]
    if args.lan:
        serve_cmd.append("--lan")

    # caffeinate -i prevents idle sleep; it exits when the wrapped process does.
    full = ["caffeinate", "-i"] + serve_cmd

    proc = subprocess.Popen(full, cwd=HERE)

    stop_timer = None
    if args.minutes:
        def _stop():
            print(f"\n>>> {args.minutes} minutes elapsed, shutting down.\n", file=sys.stderr)
            proc.terminate()
        stop_timer = threading.Timer(args.minutes * 60, _stop)
        stop_timer.daemon = True
        stop_timer.start()
        print(f">>> will serve for {args.minutes} minute(s); Mac held awake\n", file=sys.stderr)

    try:
        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    finally:
        if stop_timer:
            stop_timer.cancel()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
