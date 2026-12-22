"""Central config: paths, model IDs, voice refs."""
import os
import pathlib
from datetime import date, datetime, timedelta

from dotenv import load_dotenv

PROJECT_ROOT = pathlib.Path(__file__).parent.parent.resolve()

# Load .env from project root
load_dotenv(PROJECT_ROOT / ".env")

# --- Paths ---
# Two trees, deliberately separated. config/ is what makes the show *yours* and
# is kept out of git; data/ is everything the pipeline generates and is also kept
# out of git. Everything else in the repo is publishable as-is.
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"

PROFILE_PATH = CONFIG_DIR / "profile.md"
VOICES_DIR = CONFIG_DIR / "voices"
MUSIC_DIR = CONFIG_DIR / "music"
ART_DIR = CONFIG_DIR / "art"
COVER_ART = ART_DIR / "cover.png"   # Apple requires square art, >=1400px

COVERAGE_LOG = DATA_DIR / "coverage_log.md"
FEEDBACK_LOG = DATA_DIR / "feedback_log.md"
EPISODES_DIR = DATA_DIR / "episodes"
LOGS_DIR = DATA_DIR / "logs"
INBOX_DIR = DATA_DIR / "inbox"      # feedback recordings awaiting transcription

for _d in (EPISODES_DIR, LOGS_DIR, INBOX_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# --- Episode dating ---
# Episodes are generated the evening before they are heard, so anything that
# *names* an episode must use the date the listener will wake up to, not the
# date the machine happens to be on. Without this the hosts announce Monday's
# date in an episode you play on Tuesday morning.
#
# The noon cutoff also keeps a catch-up run correct: if the Mac was shut at
# 21:00 and launchd runs the job at 07:00 the next morning instead, that run
# should still produce *that* morning's episode, not the following day's.
#
# Anything measuring real elapsed time — feed freshness, the repeat-suppression
# window, feedback timestamps — must keep using date.today() instead.
EPISODE_DATE_CUTOFF_HOUR = 12


def episode_date(now: datetime | None = None) -> date:
    """The date the episode is *for*, which is not always today."""
    now = now or datetime.now()
    if now.hour >= EPISODE_DATE_CUTOFF_HOUR:
        return now.date() + timedelta(days=1)
    return now.date()

# --- Music ---
INTRO_MUSIC = MUSIC_DIR / "intro.wav"   # plays after the cold open
MUSIC_GAP_BEFORE_MS = 250               # beat between cold open and music
MUSIC_GAP_AFTER_MS = 400                # beat between music and first segment

# --- Episode length profiles ---
# "short" is for fast iteration while testing: fewer items = less research
# time, less TTS time, shorter listen.
# Fewer items, treated properly, beats more items skimmed. Three news items in
# 2000 words left ~400 words each — enough to report something, not enough to
# explain it, which made episodes feel like a list of headlines.
# The listener asked for "2-3 headlines, then 1-2 worth looking into, then one
# interesting thing". Three headlines plus the two other slots is five items.
# At five items the per-item budget falls to about 600 words, which is thinner
# than the 670-1000 that produced the episodes they liked, so the target rises
# to keep each item explained rather than announced. 3200 words is roughly 21
# minutes, about 14 at the 1.5x they listen at.
#
# The pipeline carries exactly one "worth looking into" item; supporting two
# means changing the basket shape in selector, run_episode, scriptwriter and
# shownotes, which is a bigger job than this.
EPISODE_PROFILES = {
    "short": {"n_news": 1, "target_words": 1100, "include_try": True,
              "include_interesting": False, "min_items": 2},
    "full":  {"n_news": 3, "target_words": 3200, "include_try": True,
              "include_interesting": True,  "min_items": 3},
}
DEFAULT_PROFILE = "full"

# Regenerate if the script comes back badly under target — the writer routinely
# under-delivers and a 700-word "full" episode is not what was asked for.
MIN_WORD_RATIO = 0.75

# Hard ceiling on one item's airtime, whatever the arithmetic says.
# The per-item budget used to be (target - overhead) / surviving_items, so losing
# items in verification made the remaining ones *longer*: a 2-item episode asked
# for 1340 words (~9 minutes) per item from a ~900-word research brief. There is
# no way to produce more words than the research supports without restating, so
# the writer circled the same point for eight minutes. Past roughly 7 minutes an
# item has said what its sources actually contain; more length is repetition, not
# depth. When items are lost the episode should get shorter, not more padded —
# the fix for a thin episode is more topics, not longer ones.
MAX_WORDS_PER_ITEM = 1000   # ~6.7 min at ~150 words/min

# Ground truth about the listener's machine. The writer was inventing specs
# ("your 64 GB of RAM") when reaching for concrete examples, which is both wrong
# and undermines trust in everything else it says.
LISTENER_FACTS = """NEVER discuss the listener's hardware. Not the machine, not the
chip, not the amount of memory, not the operating system. They asked for this
explicitly and it is not negotiable.

An earlier version supplied their real specs here so the writer would stop
inventing wrong ones. That backfired twice over: the numbers were in the prompt,
so the writer reached for them, and even a rule phrased as "never say X" puts X
in front of the model. There are no numbers here now, so there are none to leak.

If a hardware constraint is genuinely load-bearing, describe the constraint and
not the machine: "this needs more memory than a laptop has", "this wants a
dedicated GPU". Never attribute a spec to the listener."""

# --- Domains, used for coverage rotation so episodes don't rut in one area ---
DOMAINS = [
    "systems-infra",
    "theory-algorithms",
    "industry-career",
    "local-ai",
    "ml-research",
    "dev-tools",
]

# --- Hosts ---
# Exactly two, loaded from config/hosts.json so the show can be re-voiced without
# touching code. The engine refers to hosts only through HOST_IDS and the derived
# maps below; no module hardcodes a name.
HOSTS_FILE = CONFIG_DIR / "hosts.json"
N_HOSTS = 2


def load_hosts() -> list[dict]:
    """Read config/hosts.json. Raises with a usable message if it is wrong."""
    import json
    if not HOSTS_FILE.exists():
        raise FileNotFoundError(
            f"No {HOSTS_FILE.name} in config/. Copy hosts.example.json to "
            f"hosts.json and edit it, or run: python cli/setup_hosts.py"
        )
    data = json.loads(HOSTS_FILE.read_text())
    hosts = data.get("hosts", [])
    if len(hosts) != N_HOSTS:
        raise ValueError(
            f"{HOSTS_FILE.name} defines {len(hosts)} host(s); this show needs "
            f"exactly {N_HOSTS}. The script format is built around a two-way "
            f"conversation and will not work with any other number."
        )
    for h in hosts:
        for field in ("id", "voice", "persona"):
            if not str(h.get(field, "")).strip():
                raise ValueError(f"{HOSTS_FILE.name}: a host is missing '{field}'")
        ref = VOICES_DIR / h["voice"]
        if not ref.exists():
            raise FileNotFoundError(
                f"{HOSTS_FILE.name} points at config/voices/{h['voice']}, "
                f"which does not exist."
            )
    ids = [h["id"].strip().upper() for h in hosts]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{HOSTS_FILE.name}: both hosts have the same id")
    return [{**h, "id": h["id"].strip().upper()} for h in hosts]


try:
    HOSTS = load_hosts()
except Exception as _e:                      # keep import working for tooling
    HOSTS = []
    _HOSTS_ERROR = _e

HOST_IDS = tuple(h["id"] for h in HOSTS)
VOICE_REFS = {h["id"]: str(VOICES_DIR / h["voice"]) for h in HOSTS}
VOICE_PERSONAS = {h["id"]: h["persona"] for h in HOSTS}

# --- Models ---
LLM_MODEL     = "mlx-community/Qwen3.5-9B-4bit"
TTS_MODEL     = "mlx-community/Chatterbox-Turbo-TTS-4bit"
STT_MODEL     = "mlx-community/parakeet-tdt-0.6b-v3"

# --- API keys ---
BRAVE_API_KEY = os.environ.get("BRAVE_API_KEY")

# --- Feed identity ---
# The feed is unlisted, not authenticated: anyone with the URL can fetch it, and
# nobody can find it without one. That means the URL itself is the secret, so it
# must be unguessable and must never be committed.
#
# It is generated per-installation on first use, not shipped in the repo. Someone
# who clones this gets their own id and their own private feed; they can never
# accidentally publish over, or subscribe to, somebody else's.
def ensure_feed_id() -> str:
    """Return this installation's feed id, creating and persisting one if needed."""
    existing = os.environ.get("FEED_ID", "").strip()
    if existing:
        return existing

    import secrets
    new_id = secrets.token_urlsafe(18)      # ~144 bits; not enumerable
    env_path = PROJECT_ROOT / ".env"
    prior = env_path.read_text() if env_path.exists() else ""
    if prior and not prior.endswith("\n"):
        prior += "\n"
    env_path.write_text(prior + f"FEED_ID={new_id}\n")
    os.environ["FEED_ID"] = new_id
    print("[config] generated a new private feed id and saved it to .env", file=__import__("sys").stderr)
    return new_id


FEED_ID = os.environ.get("FEED_ID", "").strip()

# --- Publishing ---
# S3-compatible object storage. Left blank, everything falls back to a local
# directory with the identical interface, so the pipeline is fully testable
# before any account exists and switching over is one variable.
PUBLISH_BUCKET   = os.environ.get("PUBLISH_BUCKET", "").strip()
PUBLISH_ENDPOINT = os.environ.get("PUBLISH_ENDPOINT", "").strip()
PUBLISH_PUBLIC_URL = os.environ.get("PUBLISH_PUBLIC_URL", "").strip().rstrip("/")
PUBLISH_REGION   = os.environ.get("PUBLISH_REGION", "auto").strip()
LOCAL_PUBLISH_DIR = DATA_DIR / "published"

# Where the phone posts voice feedback. Published into index.json rather than
# compiled into the app, so the app has no configuration of its own.
FEEDBACK_ENDPOINT = os.environ.get("FEEDBACK_ENDPOINT", "").strip().rstrip("/")

# --- Publishing safety limits ---
# Two bounds so a misbehaving pipeline cannot quietly accumulate storage cost.
# Neither trusts the rest of the code to behave: they are checked at the last
# step before anything leaves this machine.
#
# KEEP_EPISODES also governs the feed, so the feed never advertises an episode
# that has been pruned. Your phone keeps what it has already downloaded, and
# local copies in data/episodes/ are never deleted — only the remote copy is.
MAX_PUBLISHED_GB = float(os.environ.get("MAX_PUBLISHED_GB", "5"))
MAX_PUBLISHED_BYTES = int(MAX_PUBLISHED_GB * 1_000_000_000)
KEEP_EPISODES = int(os.environ.get("KEEP_EPISODES", "30"))

# --- Podcast feed metadata ---
SHOW_TITLE    = "Morning Brief"
SHOW_AUTHOR   = "Local AI"
SHOW_DESC     = "A daily personalized audio brief. AI picks what would be most valuable to learn today, then two hosts explain it."
FEED_HOST     = os.environ.get("FEED_HOST", "http://localhost:8000")
