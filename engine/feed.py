"""Podcast RSS feed generator + Flask server for Apple Podcasts subscription."""
import pathlib
import sys
from datetime import datetime, timezone

from feedgen.feed import FeedGenerator
from flask import Flask, send_from_directory, Response

from .config import (
    EPISODES_DIR, SHOW_TITLE, SHOW_AUTHOR, SHOW_DESC, FEED_HOST, COVER_ART, ART_DIR,
)
from .publish import public_base
from .shownotes import load_notes, to_html


def feed_base() -> str:
    """Where episodes are actually served from.

    Prefers the object store, since that is reachable whether or not this Mac is
    awake. Falls back to FEED_HOST only for local serving during development.
    """
    base = public_base()
    return FEED_HOST if base.startswith("file://") else base


def build_feed_xml(limit: int | None = None) -> str:
    """Scan episodes/ and build an RSS podcast feed.

    `limit` keeps the feed in step with remote retention: an episode pruned from
    the store must not still be advertised, or subscribers get a dead enclosure.
    """
    fg = FeedGenerator()
    fg.load_extension("podcast")

    fg.title(SHOW_TITLE)
    fg.author({"name": SHOW_AUTHOR})
    fg.link(href=feed_base(), rel="alternate")
    fg.link(href=f"{feed_base()}/feed.xml", rel="self")
    fg.language("en")
    fg.description(SHOW_DESC)
    fg.podcast.itunes_category("Technology")
    fg.podcast.itunes_author(SHOW_AUTHOR)
    fg.podcast.itunes_summary(SHOW_DESC)
    fg.podcast.itunes_explicit("no")
    fg.podcast.itunes_owner(name=SHOW_AUTHOR, email="local@localhost")
    fg.podcast.itunes_type("episodic")

    # Cover art. Apple will not display a show without <itunes:image>.
    cover_url = f"{feed_base()}/cover.png"
    fg.podcast.itunes_image(cover_url)
    fg.image(url=cover_url, title=SHOW_TITLE, link=feed_base())

    # Prefer the mp3 for each episode; only fall back to wav when no mp3 exists.
    by_stem: dict[str, pathlib.Path] = {}
    for ep in pathlib.Path(EPISODES_DIR).glob("*.wav"):
        by_stem[ep.stem] = ep
    for ep in pathlib.Path(EPISODES_DIR).glob("*.mp3"):
        by_stem[ep.stem] = ep  # mp3 overwrites wav for the same stem

    # Newest first by actual render time. Sorting by stem put same-day episodes
    # in title order, which is not chronological once there's more than one a day.
    ordered = sorted(by_stem, key=lambda s: by_stem[s].stat().st_mtime, reverse=True)
    if limit is not None:
        ordered = ordered[:limit]
    for stem in ordered:
        ep_path = by_stem[stem]

        # Only publish episodes with a source sidecar. No notes means the episode
        # predates fact-checking or the pipeline failed partway — either way its
        # claims have no traceable sources, so it doesn't go to the phone.
        notes = load_notes(ep_path)
        if notes is None:
            print(f"[feed] skipping {ep_path.name} — no verified source notes", file=sys.stderr)
            continue

        # Publish time = when the file was actually rendered. Deriving it from the
        # filename's date gave every episode 00:00 UTC, which in Pacific time is
        # 5pm the *previous* day — so a brief generated at 10am showed up in Apple
        # Podcasts as "17 hours ago". mtime is timezone-correct and is the real
        # moment the episode came into existence.
        dt = datetime.fromtimestamp(ep_path.stat().st_mtime, tz=timezone.utc)

        # Notes are guaranteed present here, so show notes (with clickable
        # sources) always become the episode description.
        desc = to_html(notes)
        title = notes.get("title") or (
            "_".join(stem.split("_")[1:]) or stem
        ).replace("-", " ").replace("_", " ").title()
        title = title[:120]

        # feedgen prepends by default, which would reverse our newest-first loop
        # and emit the feed oldest-first.
        fe = fg.add_entry(order="append")
        fe.id(f"{feed_base()}/episodes/{ep_path.name}")
        fe.title(title)
        fe.description(desc)
        fe.content(desc, type="CDATA")  # content:encoded — richer notes in most apps
        fe.enclosure(
            url=f"{feed_base()}/episodes/{ep_path.name}",
            length=str(ep_path.stat().st_size),
            type="audio/mpeg" if ep_path.suffix == ".mp3" else "audio/wav",
        )
        fe.published(dt)

    return fg.rss_str(pretty=True).decode("utf-8")


def make_app() -> Flask:
    """Build a Flask app that serves the RSS feed and audio episodes."""
    app = Flask(__name__)

    @app.route("/feed.xml")
    def feed():
        return Response(build_feed_xml(), mimetype="application/rss+xml")

    @app.route("/episodes/<path:filename>")
    def episode(filename):
        return send_from_directory(EPISODES_DIR, filename)

    @app.route("/cover.png")
    def cover():
        return send_from_directory(ART_DIR, COVER_ART.name, mimetype="image/png")

    @app.route("/")
    def index():
        return (
            '<div style="font-family:-apple-system,sans-serif;max-width:640px;'
            'margin:3rem auto;padding:0 1rem;line-height:1.5">'
            '<img src="/cover.png" width="180" style="border-radius:12px">'
            f"<h1>{SHOW_TITLE}</h1>"
            f"<p>{SHOW_DESC}</p>"
            "<p><strong>Subscribe in Apple Podcasts with this URL:</strong></p>"
            f'<p><code style="background:#eee;padding:.5rem;display:inline-block">'
            f"{FEED_HOST}/feed.xml</code></p>"
            '<p><a href="/feed.xml">View raw feed</a></p></div>'
        )

    return app
