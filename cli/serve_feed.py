#!/usr/bin/env python3
"""Serve the podcast feed so your phone can subscribe and download.

Prefers Tailscale (stable HTTPS hostname, works from any network, fully private)
and falls back to plain LAN HTTP when Tailscale isn't available.

Usage:
    python serve_feed.py                  # auto: Tailscale if ready, else LAN
    python serve_feed.py --lan            # force LAN even if Tailscale is up
    python serve_feed.py --port 8080
    FEED_HOST=https://host python serve_feed.py    # explicit override

Leave running while your phone downloads. Episodes play offline afterwards, so
you only need this up at download time.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import argparse
import atexit
import os
import sys

from engine.net import best_feed_host, tailscale_ready, tailnet_hostname, serve_over_tailscale, stop_tailscale_serve

BAR = "=" * 66


def main():
    ap = argparse.ArgumentParser(description="Serve the morning-show podcast feed.")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--lan", action="store_true", help="Force plain LAN HTTP.")
    ap.add_argument("--allow-localhost", action="store_true",
                    help="Serve even though the feed will only work on this Mac.")
    args = ap.parse_args()

    explicit = os.environ.get("FEED_HOST")
    kind = "explicit"

    if explicit:
        host = explicit.rstrip("/")
    else:
        host, kind = best_feed_host(args.port, prefer_tailscale=not args.lan)

    # HTTPS mode needs Tailscale's TLS proxy pointed at the Flask port.
    if kind == "tailscale-https":
        ok, msg = serve_over_tailscale(args.port)
        if ok:
            atexit.register(stop_tailscale_serve)
        else:
            print(f"NOTE: falling back from HTTPS — {msg}\n", file=sys.stderr)
            th = tailnet_hostname()
            host, kind = (f"http://{th}:{args.port}", "tailscale-http") if th else (host, kind)

    if "localhost" in host or "127.0.0.1" in host:
        print("ERROR: no reachable address for this Mac.", file=sys.stderr)
        print("       A localhost feed resolves to the phone itself, so every", file=sys.stderr)
        print("       episode and the cover art will 404 there.", file=sys.stderr)
        print("       Connect to WiFi, or set FEED_HOST explicitly.", file=sys.stderr)
        if not args.allow_localhost:
            return 1
        print("       (--allow-localhost given; continuing anyway)\n", file=sys.stderr)

    # config.py reads FEED_HOST at import time, so set it before importing feed.
    os.environ["FEED_HOST"] = host
    from engine.feed import make_app

    print(BAR, file=sys.stderr)
    print("  Subscribe URL — paste into Apple Podcasts:", file=sys.stderr)
    print(f"      {host}/feed.xml", file=sys.stderr)
    print(BAR, file=sys.stderr)

    if kind == "tailscale-https":
        print("  Mode: Tailscale + HTTPS (private, works on any network)", file=sys.stderr)
        print("  On your phone: connect Tailscale, then open Podcasts and", file=sys.stderr)
        print("  pull down to refresh.", file=sys.stderr)
    elif kind == "tailscale-http":
        print("  Mode: Tailscale, plain HTTP (private, works on any network)", file=sys.stderr)
        print("  On your phone: connect Tailscale, then refresh Podcasts.", file=sys.stderr)
        print("", file=sys.stderr)
        print("  For HTTPS (nicer, and avoids any iOS HTTP restrictions):", file=sys.stderr)
        print("    1. Open https://login.tailscale.com/admin/dns", file=sys.stderr)
        print("    2. Under 'HTTPS Certificates', click Enable", file=sys.stderr)
        print("    3. Restart this script — it will switch automatically", file=sys.stderr)
    elif kind == "lan":
        ready, why = tailscale_ready()
        print("  Mode: LAN (plain HTTP, same-WiFi only)", file=sys.stderr)
        if not ready:
            print(f"  Tailscale unavailable: {why}", file=sys.stderr)
    else:
        print(f"  Mode: {kind}", file=sys.stderr)

    print("", file=sys.stderr)
    print("  This Mac must stay awake while downloading. Once an episode has", file=sys.stderr)
    print("  downloaded it plays offline — no laptop, no network needed.", file=sys.stderr)
    print("  Tip: `python sync.py` runs this and holds the Mac awake for you.", file=sys.stderr)
    print("  Ctrl+C to stop.\n", file=sys.stderr)

    # HTTPS mode proxies via localhost; every other mode needs the port exposed.
    bind = "127.0.0.1" if kind == "tailscale-https" else "0.0.0.0"
    make_app().run(host=bind, port=args.port, debug=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
