#!/usr/bin/env python3
"""Push finished episodes and the feed to object storage.

Run after generation. Uploads any episode that isn't in the store yet, refreshes
feed.xml, and collects feedback recordings left by the phone.

    python cli/publish.py              # publish, then collect feedback
    python cli/publish.py --dry-run    # show what would happen
    python cli/publish.py --url        # just print the subscribe URL
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import argparse
import re

from engine.config import EPISODES_DIR, COVER_ART
from engine.feed import build_feed_xml, feed_base
from engine.config import KEEP_EPISODES, MAX_PUBLISHED_GB
from engine.publish import (
    get_backend, publish_episode, publish_feed, fetch_inbox, publish_index,
    publish_app, episode_key, feed_prefix, check_cap, prune_remote,
    published_bytes, StorageCapExceeded, public_base,
)
from engine.shownotes import load_notes


def _feed_entries_missing_from_store(xml: str, backend) -> list[str]:
    """Enclosure filenames the feed points at that the store does not hold."""
    names = [u.rsplit("/", 1)[-1]
             for u in re.findall(r'<enclosure url="([^"]+)"', xml)]
    have = {k.rsplit("/", 1)[-1]
            for k in backend.list(f"{feed_prefix()}/episodes")}
    return [n for n in names if n not in have]


def main():
    ap = argparse.ArgumentParser(description="Publish episodes to object storage.")
    ap.add_argument("--dry-run", action="store_true", help="show what would be uploaded")
    ap.add_argument("--url", action="store_true", help="print the subscribe URL and exit")
    ap.add_argument("--no-inbox", action="store_true", help="skip collecting feedback")
    ap.add_argument("--no-app", action="store_true", help="skip uploading the web app")
    args = ap.parse_args()

    subscribe = f"{feed_base()}/feed.xml"
    if args.url:
        print(subscribe)
        return 0

    backend = get_backend()
    print(f"[publish] target: {backend.describe}", file=sys.stderr)

    existing = set(backend.list(f"{feed_prefix()}/episodes"))

    # Only episodes with source notes are publishable — an episode without them
    # either predates fact-checking or failed partway, so its claims have no
    # traceable sources and it must not reach the phone.
    to_upload = []
    for audio in sorted(EPISODES_DIR.glob("*.mp3")):
        if load_notes(audio) is None:
            print(f"[publish] skipping {audio.name} — no source notes", file=sys.stderr)
            continue
        if episode_key(audio.name) in existing:
            continue
        to_upload.append(audio)

    incoming = sum(a.stat().st_size for a in to_upload)
    stored = published_bytes(backend)
    print(f"[publish] stored {stored/1e9:.2f} GB of {MAX_PUBLISHED_GB} GB cap; "
          f"keeping newest {KEEP_EPISODES} episodes", file=sys.stderr)

    if args.dry_run:
        print(f"[publish] would upload {len(to_upload)} episode(s):", file=sys.stderr)
        for a in to_upload:
            print(f"           {a.name}  ({a.stat().st_size/1e6:.1f} MB)", file=sys.stderr)
        print("[publish] would refresh feed.xml and cover.png", file=sys.stderr)
        print(f"[publish] subscribe URL: {subscribe}", file=sys.stderr)
        return 0

    # Guard before anything leaves the machine.
    try:
        check_cap(incoming, backend=backend)
    except StorageCapExceeded as e:
        print(f"[publish] REFUSED: {e}", file=sys.stderr)
        return 1

    for audio in to_upload:
        sidecars = [audio.with_suffix(".md"), audio.with_suffix(".notes.json")]
        publish_episode(audio, sidecars, backend=backend)
        print(f"[publish] uploaded {audio.name}", file=sys.stderr)

    if COVER_ART.exists():
        backend.put(f"{feed_prefix()}/cover.png", COVER_ART)

    # Prune before building the feed, so the feed and the store agree.
    prune_remote(KEEP_EPISODES, backend=backend)
    xml = build_feed_xml(limit=KEEP_EPISODES)
    publish_feed(xml, backend=backend)
    publish_index(KEEP_EPISODES, backend=backend)
    print("[publish] feed and index refreshed", file=sys.stderr)

    # The feed is built from data/episodes/ while only .mp3 files are uploaded,
    # so the two can disagree — an ffmpeg failure leaves a wav-only episode that
    # the feed advertises and the store does not have. Apple Podcasts reports
    # that as a generic download failure, which is unguessable from the phone.
    # Check the invariant here rather than discovering it on the couch.
    missing = _feed_entries_missing_from_store(xml, backend)
    if missing:
        print("\n" + "!" * 68, file=sys.stderr)
        print(f"[publish] WARNING: the feed advertises {len(missing)} episode(s) "
              f"that are NOT in the store:", file=sys.stderr)
        for name in missing:
            print(f"[publish]   {name}", file=sys.stderr)
        print("[publish] Subscribers will see a failed download for these. A "
              "wav-only", file=sys.stderr)
        print("[publish] episode means the mp3 encode failed — check ffmpeg.",
              file=sys.stderr)
        print("!" * 68 + "\n", file=sys.stderr)

    web = pathlib.Path(__file__).resolve().parent.parent / "web"
    if not args.no_app:
        publish_app(web, backend=backend)

    if not args.no_inbox:
        fetch_inbox(backend=backend)

    print(f"\n  Subscribe URL:\n      {subscribe}", file=sys.stderr)
    print(f"  Web app:\n      {public_base()}/app/index.html\n", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
