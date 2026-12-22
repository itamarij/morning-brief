"""Publish episodes to object storage, and collect feedback left there.

The Mac only ever makes *outbound* connections: it pushes finished episodes up
and pulls pending feedback down. Nothing needs to reach the laptop, which is why
this replaces the Tailscale/LAN server entirely — no stable address, no VPN, no
port, no holding the machine awake while a phone downloads.

Two backends behind one interface. With no bucket configured everything writes
to data/published/, so the whole path is testable before any cloud account
exists; setting PUBLISH_BUCKET switches to real storage and nothing else changes.
"""
import json
import mimetypes
import pathlib
import shutil
import sys
from abc import ABC, abstractmethod

from .config import (
    PUBLISH_BUCKET, PUBLISH_ENDPOINT, PUBLISH_PUBLIC_URL, PUBLISH_REGION,
    LOCAL_PUBLISH_DIR,
    ensure_feed_id, INBOX_DIR,
)


def _content_type(path: pathlib.Path) -> str:
    guess, _ = mimetypes.guess_type(path.name)
    if path.suffix == ".m4a":
        return "audio/mp4"
    return guess or "application/octet-stream"


class Backend(ABC):
    @abstractmethod
    def put(self, key: str, path: pathlib.Path) -> None: ...
    @abstractmethod
    def put_bytes(self, key: str, data: bytes, content_type: str) -> None: ...
    @abstractmethod
    def list(self, prefix: str) -> list[str]: ...
    @abstractmethod
    def get(self, key: str, dest: pathlib.Path) -> None: ...
    @abstractmethod
    def delete(self, key: str) -> None: ...
    @abstractmethod
    def sizes(self, prefix: str) -> dict[str, int]: ...
    @property
    @abstractmethod
    def describe(self) -> str: ...


class LocalBackend(Backend):
    """Mirrors the object store on disk. Same keys, same layout, no account."""

    def __init__(self, root: pathlib.Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def _p(self, key: str) -> pathlib.Path:
        p = self.root / key
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def put(self, key, path):        shutil.copy2(path, self._p(key))
    def put_bytes(self, key, data, content_type):  self._p(key).write_bytes(data)
    def get(self, key, dest):        shutil.copy2(self.root / key, dest)
    def delete(self, key):           (self.root / key).unlink(missing_ok=True)

    def list(self, prefix):
        base = self.root / prefix
        if not base.exists():
            return []
        return sorted(str(p.relative_to(self.root)) for p in base.rglob("*") if p.is_file())

    def sizes(self, prefix):
        base = self.root / prefix
        if not base.exists():
            return {}
        return {str(p.relative_to(self.root)): p.stat().st_size
                for p in base.rglob("*") if p.is_file()}

    @property
    def describe(self):
        return f"local directory {self.root}"


class S3Backend(Backend):
    """Any S3-compatible store: Cloudflare R2, Backblaze B2, AWS S3."""

    def __init__(self, bucket: str, endpoint: str | None, region: str = "auto"):
        import boto3
        self.bucket = bucket
        # R2 has no real regions but the S3 protocol requires one; "auto" is what
        # Cloudflare expects. Backblaze and AWS pass their own via PUBLISH_REGION.
        self.client = boto3.client("s3", endpoint_url=endpoint or None,
                                   region_name=region)

    def put(self, key, path):
        self.client.upload_file(str(path), self.bucket, key,
                                ExtraArgs={"ContentType": _content_type(path)})

    def put_bytes(self, key, data, content_type):
        self.client.put_object(Bucket=self.bucket, Key=key, Body=data,
                               ContentType=content_type)

    def get(self, key, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        self.client.download_file(self.bucket, key, str(dest))

    def delete(self, key):
        self.client.delete_object(Bucket=self.bucket, Key=key)

    def list(self, prefix):
        return sorted(self.sizes(prefix))

    def sizes(self, prefix):
        out, token = {}, None
        while True:
            kw = {"Bucket": self.bucket, "Prefix": prefix}
            if token:
                kw["ContinuationToken"] = token
            resp = self.client.list_objects_v2(**kw)
            for o in resp.get("Contents", []):
                out[o["Key"]] = o["Size"]
            if not resp.get("IsTruncated"):
                return out
            token = resp.get("NextContinuationToken")

    @property
    def describe(self):
        return f"bucket {self.bucket}"


def get_backend() -> Backend:
    if PUBLISH_BUCKET:
        return S3Backend(PUBLISH_BUCKET, PUBLISH_ENDPOINT, PUBLISH_REGION)
    return LocalBackend(LOCAL_PUBLISH_DIR)


# --- key layout -----------------------------------------------------------
# Every key sits under the installation's own feed id, so two people running
# this from the same repo never collide and never see each other's shows.

def feed_prefix() -> str:
    return f"f/{ensure_feed_id()}"


def feed_key() -> str:
    return f"{feed_prefix()}/feed.xml"


def episode_key(name: str) -> str:
    return f"{feed_prefix()}/episodes/{name}"


def inbox_prefix() -> str:
    return f"{feed_prefix()}/inbox"


def public_base() -> str:
    """The URL episodes are served from. Local backend has no public URL."""
    if PUBLISH_PUBLIC_URL:
        return f"{PUBLISH_PUBLIC_URL}/{feed_prefix()}"
    return f"file://{LOCAL_PUBLISH_DIR}/{feed_prefix()}"


# --- operations -----------------------------------------------------------

def publish_episode(audio: pathlib.Path, extras: list[pathlib.Path] | None = None,
                    backend: Backend | None = None) -> str:
    """Upload one episode's audio plus any sidecars. Returns its public URL."""
    b = backend or get_backend()
    b.put(episode_key(audio.name), audio)
    for extra in extras or []:
        if extra and extra.exists():
            b.put(episode_key(extra.name), extra)
    return f"{public_base()}/episodes/{audio.name}"


def publish_feed(xml: str, backend: Backend | None = None) -> str:
    b = backend or get_backend()
    b.put_bytes(feed_key(), xml.encode("utf-8"), "application/rss+xml")
    return f"{public_base()}/feed.xml"


def build_index(limit: int) -> dict:
    """A small manifest the web app reads: newest episodes with their notes.

    Published alongside the audio so the app is a static site — it works with
    this Mac asleep, on cellular, anywhere. Nothing queries a server.
    """
    from .config import EPISODES_DIR, SHOW_TITLE, FEEDBACK_ENDPOINT
    from .shownotes import load_notes

    eps = []
    for audio in sorted(EPISODES_DIR.glob("*.mp3"),
                        key=lambda p: p.stat().st_mtime, reverse=True)[:limit]:
        notes = load_notes(audio)
        if notes is None:
            continue
        eps.append({
            "audio": audio.name,
            "title": notes.get("title", audio.stem),
            "date": notes.get("date", ""),
            "rationale": notes.get("rationale", ""),
            "bytes": audio.stat().st_size,
            "sections": notes.get("sections", []),
        })
    upload = (f"{FEEDBACK_ENDPOINT}/feedback/{ensure_feed_id()}"
              if FEEDBACK_ENDPOINT else "")
    return {"show": SHOW_TITLE, "upload_url": upload, "episodes": eps}


def publish_index(limit: int, backend: Backend | None = None) -> str:
    b = backend or get_backend()
    data = json.dumps(build_index(limit), indent=1).encode("utf-8")
    b.put_bytes(f"{feed_prefix()}/index.json", data, "application/json")
    return f"{public_base()}/index.json"


def publish_app(web_dir: pathlib.Path, backend: Backend | None = None) -> str:
    """Upload the web app to the same private path as the episodes."""
    b = backend or get_backend()
    if not web_dir.exists():
        return ""
    n = 0
    for f in sorted(web_dir.rglob("*")):
        if f.is_file() and not f.name.startswith("."):
            rel = f.relative_to(web_dir).as_posix()
            b.put(f"{feed_prefix()}/app/{rel}", f)
            n += 1
    print(f"[publish] uploaded web app ({n} files)", file=sys.stderr)
    return f"{public_base()}/app/index.html"


def fetch_inbox(backend: Backend | None = None) -> list[pathlib.Path]:
    """Download pending feedback recordings and remove them from the store.

    Deleted only after a successful local write, so a crash mid-sync leaves the
    recording in the bucket to be collected next time rather than losing it.
    """
    b = backend or get_backend()
    got = []
    for key in b.list(inbox_prefix()):
        dest = INBOX_DIR / pathlib.Path(key).name
        try:
            b.get(key, dest)
        except Exception as e:
            print(f"[publish] could not fetch {key}: {e}", file=sys.stderr)
            continue
        b.delete(key)
        got.append(dest)
    if got:
        print(f"[publish] collected {len(got)} feedback recording(s)", file=sys.stderr)
    return got


# --- safety limits -------------------------------------------------------

class StorageCapExceeded(RuntimeError):
    """Refused to upload because the store is already at its configured cap."""


def published_bytes(backend: Backend | None = None) -> int:
    b = backend or get_backend()
    return sum(b.sizes(feed_prefix()).values())


def check_cap(incoming: int = 0, backend: Backend | None = None) -> None:
    """Refuse to upload if this would push the store past its cap.

    Checked immediately before upload rather than trusting the pipeline not to
    misbehave. A runaway loop stops itself here instead of accumulating cost.
    """
    from .config import MAX_PUBLISHED_BYTES, MAX_PUBLISHED_GB
    b = backend or get_backend()
    current = published_bytes(b)
    if current + incoming > MAX_PUBLISHED_BYTES:
        raise StorageCapExceeded(
            f"stored {current/1e9:.2f} GB + {incoming/1e9:.2f} GB incoming would "
            f"exceed the {MAX_PUBLISHED_GB} GB cap. Nothing uploaded. Raise "
            f"MAX_PUBLISHED_GB in .env, or lower KEEP_EPISODES to prune more."
        )


def _episode_sort_key(name: str) -> str:
    """Episodes are named YYYY-MM-DD_slug, so the name sorts chronologically."""
    return name


def prune_remote(keep: int, backend: Backend | None = None) -> list[str]:
    """Delete all but the newest `keep` episodes from the store.

    Bounds storage by construction rather than by hoping nothing loops. Only the
    remote copy goes — data/episodes/ keeps everything, and anything already
    downloaded to a phone is unaffected.
    """
    b = backend or get_backend()
    prefix = f"{feed_prefix()}/episodes/"
    keys = b.list(prefix)

    # group every sidecar with the episode it belongs to
    stems = {}
    for k in keys:
        name = k[len(prefix):]
        stem = name.split(".")[0]
        stems.setdefault(stem, []).append(k)

    doomed = sorted(stems, key=_episode_sort_key)[:-keep] if len(stems) > keep else []
    removed = []
    for stem in doomed:
        for k in stems[stem]:
            b.delete(k)
            removed.append(k)
    if doomed:
        print(f"[publish] pruned {len(doomed)} old episode(s) beyond the "
              f"{keep} most recent", file=sys.stderr)
    return removed
