#!/usr/bin/env python3
"""Validate the podcast feed the way a podcast client would.

Run this BEFORE trying to subscribe on your phone. Apple Podcasts reports almost
every problem as a generic "unable to load", so checking here saves a lot of guessing.

Usage:
    python validate_feed.py                       # start a temp server, check it
    python validate_feed.py --url http://ip:8000  # check an already-running server
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import argparse
import io
import sys
import threading
import time
from xml.etree import ElementTree

import requests

from engine.net import lan_ip

ITUNES = "http://www.itunes.com/dtds/podcast-1.0.dtd"
NS = {"itunes": ITUNES}

PASS, FAIL, WARN = "PASS", "FAIL", "WARN"
results: list[tuple[str, str, str]] = []


def check(status: str, name: str, detail: str = ""):
    results.append((status, name, detail))
    icon = {"PASS": "  ok  ", "FAIL": " FAIL ", "WARN": " warn "}[status]
    print(f"[{icon}] {name}" + (f"  — {detail}" if detail else ""))


def validate(base: str) -> bool:
    base = base.rstrip("/")

    # ---- feed reachable & parses -------------------------------------
    try:
        r = requests.get(f"{base}/feed.xml", timeout=15)
        r.raise_for_status()
    except Exception as e:
        check(FAIL, "feed reachable", f"{type(e).__name__}: {e}")
        return False
    check(PASS, "feed reachable", f"{len(r.content)} bytes")

    ctype = r.headers.get("Content-Type", "")
    check(PASS if "xml" in ctype else WARN, "feed Content-Type", ctype or "(none)")

    try:
        root = ElementTree.fromstring(r.content)
    except ElementTree.ParseError as e:
        check(FAIL, "feed parses as XML", str(e))
        return False
    check(PASS, "feed parses as XML")

    channel = root.find("channel")
    if channel is None:
        check(FAIL, "has <channel>")
        return False

    # ---- channel-level requirements ----------------------------------
    for tag, required in [("title", True), ("description", True), ("link", True), ("language", False)]:
        el = channel.find(tag)
        ok = el is not None and (el.text or "").strip()
        check(PASS if ok else (FAIL if required else WARN), f"channel <{tag}>",
              (el.text or "")[:60] if el is not None else "missing")

    img = channel.find("itunes:image", NS)
    img_url = img.get("href") if img is not None else None
    if not img_url:
        check(FAIL, "channel <itunes:image>", "missing — Apple will not display the show")
    else:
        check(PASS, "channel <itunes:image>", img_url)
        try:
            ir = requests.get(img_url, timeout=15)
            ir.raise_for_status()
            from PIL import Image
            im = Image.open(io.BytesIO(ir.content))
            w, h = im.size
            if w != h:
                check(FAIL, "cover art square", f"{w}x{h}")
            elif w < 1400:
                check(FAIL, "cover art >=1400px", f"{w}x{h}")
            elif w > 3000:
                check(WARN, "cover art <=3000px", f"{w}x{h}")
            else:
                check(PASS, "cover art dimensions", f"{w}x{h} {im.mode}")
            check(PASS if im.mode == "RGB" else WARN, "cover art RGB", im.mode)
        except Exception as e:
            check(FAIL, "cover art fetchable", f"{type(e).__name__}: {e}")

    for tag in ("itunes:category", "itunes:explicit", "itunes:author"):
        el = channel.find(tag, NS)
        check(PASS if el is not None else WARN, f"channel <{tag}>")

    # ---- episodes -----------------------------------------------------
    items = channel.findall("item")
    if not items:
        check(FAIL, "has episodes", "no <item> elements — generate an episode first")
        return False
    check(PASS, "has episodes", f"{len(items)} found")

    for i, item in enumerate(items, 1):
        title = (item.findtext("title") or f"item {i}")[:44]

        enc = item.find("enclosure")
        if enc is None:
            check(FAIL, f"[{title}] <enclosure>", "missing — nothing to play")
            continue

        url = enc.get("url", "")
        declared = enc.get("length")
        etype = enc.get("type", "")

        if "localhost" in url or "127.0.0.1" in url:
            check(FAIL, f"[{title}] audio URL routable",
                  "points at localhost — your phone cannot reach this")
            continue

        try:
            hr = requests.head(url, timeout=20, allow_redirects=True)
            if hr.status_code >= 400:
                hr = requests.get(url, timeout=20, stream=True)
            hr.raise_for_status()
        except Exception as e:
            check(FAIL, f"[{title}] audio fetchable", f"{type(e).__name__}: {e}")
            continue

        actual = hr.headers.get("Content-Length")
        size_ok = actual and declared and int(actual) == int(declared)
        check(PASS if size_ok else WARN, f"[{title}] enclosure length",
              f"declared {declared}, actual {actual}")
        check(PASS if etype in ("audio/mpeg", "audio/wav", "audio/x-wav") else WARN,
              f"[{title}] enclosure type", etype)

        if item.find("pubDate") is None:
            check(WARN, f"[{title}] <pubDate>", "missing")

    print()
    fails = sum(1 for s, _, _ in results if s == FAIL)
    warns = sum(1 for s, _, _ in results if s == WARN)
    if fails:
        print(f"{fails} FAILURE(S), {warns} warning(s) — fix failures before subscribing.")
    else:
        print(f"All checks passed ({warns} warning(s)). Safe to subscribe:")
        print(f"    {base}/feed.xml")
    return fails == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", help="base URL of a running server; otherwise a temp one is started")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    if args.url:
        return 0 if validate(args.url) else 1

    ip = lan_ip()
    if not ip:
        print("Could not detect a LAN IP — are you on WiFi?", file=sys.stderr)
        return 1
    base = f"http://{ip}:{args.port}"

    import os
    os.environ["FEED_HOST"] = base
    from engine.feed import make_app

    app = make_app()
    t = threading.Thread(
        target=lambda: app.run(host="0.0.0.0", port=args.port, debug=False, use_reloader=False),
        daemon=True,
    )
    t.start()
    time.sleep(1.5)
    print(f"(temporary server on {base})\n")
    return 0 if validate(base) else 1


if __name__ == "__main__":
    raise SystemExit(main())
