"""Post-episode interview: record voice feedback → STT → LLM parse → append to feedback_log."""
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
from datetime import datetime
from functools import lru_cache

from mlx_audio.stt import load

from .config import STT_MODEL, FEEDBACK_LOG, LOGS_DIR, EPISODES_DIR, INBOX_DIR
from .llm import llm_json


INTERVIEW_SYSTEM = """You are parsing spoken listener feedback about a podcast episode they just heard.
The listener is speaking casually. Extract structured signal.

Categories to look for:
- what_resonated: parts that landed / they found valuable
- boring_or_skipped: parts that dragged or they zoned out on
- depth_mismatch: "too basic" or "too deep"
- interest_expansion: new things they want to hear about next
- corrections: things they already know / disagree with
- delivery: pacing, tone, hosts working or not

Not every category will apply. Leave empty ones as null."""


def latest_episode(match: str | None = None) -> dict | None:
    """The episode this feedback is about: newest by default, or newest matching `match`.

    Feedback that isn't tied to an episode is nearly useless once there's more
    than one entry — "the middle segment dragged" means nothing without knowing
    which show that was. Sorted by mtime rather than filename because two
    episodes on the same date share a date prefix and would sort by title.
    """
    files = sorted(EPISODES_DIR.glob("*.notes.json"),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    if match:
        files = [f for f in files if match in f.name]
    if not files:
        return None
    try:
        notes = json.loads(files[0].read_text())
    except (OSError, json.JSONDecodeError):
        notes = {}
    slug = files[0].name.replace(".notes.json", "")
    return {"slug": slug, "title": notes.get("title") or slug, "date": notes.get("date", "")}


@lru_cache(maxsize=1)
def _get_stt():
    print(f"[interview] loading {STT_MODEL}...", file=sys.stderr)
    m = load(STT_MODEL)
    print("[interview] loaded.", file=sys.stderr)
    return m


def record_and_transcribe() -> str:
    """Record from mic via sox, transcribe with Parakeet. Returns transcript string."""
    # data/logs, not PROJECT_ROOT/logs: the restructure moved this and the old
    # path no longer exists, so sox failed to open its output file.
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    tmp_wav = LOGS_DIR / f"interview_{datetime.now().strftime('%Y-%m-%d_%H%M%S')}.wav"
    print("\n[interview] Recording. Ctrl+C to stop when done talking.\n", file=sys.stderr)
    try:
        subprocess.run(
            ["sox", "-d", "-r", "16000", "-c", "1", str(tmp_wav)],
            check=False,
        )
    except KeyboardInterrupt:
        pass
    print("\n[interview] Recording saved. Transcribing...", file=sys.stderr)

    stt = _get_stt()
    result = stt.generate(str(tmp_wav))
    transcript = result.text.strip()
    print(f"[interview] transcript: {transcript}", file=sys.stderr)
    return transcript


def parse_feedback(transcript: str) -> dict:
    """LLM parses raw transcript into structured feedback."""
    user = f"""LISTENER'S SPOKEN FEEDBACK (transcribed):
"{transcript}"

Extract structured feedback. Use nulls for categories that don't apply.

Output JSON:
{{
  "what_resonated": "...",
  "boring_or_skipped": "...",
  "depth_mismatch": "...",
  "interest_expansion": "...",
  "corrections": "...",
  "delivery": "...",
  "overall_rating": 1-5,
  "raw_transcript": "(echo of the transcript)"
}}"""
    result = llm_json(INTERVIEW_SYSTEM, user, max_tokens=1024, temperature=0.3)
    return result


def append_feedback(parsed: dict, episode: dict | None = None,
                    source: str | None = None):
    """Append parsed feedback as a markdown block to feedback_log.md.

    The heading carries the episode title (the selector reads this log as prose,
    so it needs to be readable); the Episode line carries the slug for anything
    that needs to join feedback back to an episode programmatically; the Source
    line names the recording it came from, so one specific piece of feedback can
    be removed later by name rather than by hand-editing prose.
    """
    ts = datetime.now().isoformat(timespec="seconds")
    if episode:
        block = [f"\n## {ts} — feedback on \"{episode['title']}\"",
                 f"**Episode**: {episode['slug']}"]
    else:
        block = [f"\n## {ts} — feedback (episode unknown)"]
    if source:
        block.append(f"**Source**: {source}")
    if parsed.get("overall_rating"):
        block.append(f"**Rating**: {parsed['overall_rating']}/5")
    for key in ["what_resonated", "boring_or_skipped", "depth_mismatch", "interest_expansion", "corrections", "delivery"]:
        val = parsed.get(key)
        if val and val not in (None, "", "null"):
            block.append(f"- **{key}**: {val}")
    if parsed.get("raw_transcript"):
        block.append(f"\n> {parsed['raw_transcript']}")
    block.append("")

    with open(FEEDBACK_LOG, "a") as f:
        f.write("\n".join(block))

    print(f"[interview] appended feedback to {FEEDBACK_LOG}", file=sys.stderr)


def run_interview(episode_match: str | None = None):
    """End-to-end: record → transcribe → parse → append."""
    episode = latest_episode(episode_match)
    if episode_match and not episode:
        # Better to stop now than after they've talked for two minutes into a
        # recording that would be filed against the wrong episode.
        print(f"[interview] no episode notes matching {episode_match!r} — "
              f"run `python sources.py --list` to see valid names", file=sys.stderr)
        return None
    if episode:
        print(f"[interview] feedback will be logged against:\n"
              f"           \"{episode['title'][:70]}\" ({episode['date']})", file=sys.stderr)
    else:
        print("[interview] WARNING: no episode notes found — this feedback will "
              "not be linked to an episode", file=sys.stderr)

    transcript = record_and_transcribe()
    if not transcript:
        print("[interview] empty transcript, nothing to log", file=sys.stderr)
        return
    parsed = parse_feedback(transcript)
    append_feedback(parsed, episode)
    return parsed


# --------------------------------------------------------------------------
# File-based ingestion: the phone's half of the loop
# --------------------------------------------------------------------------
# run_interview() above records at the mic. Feedback left on the phone arrives
# instead as files in data/inbox/, pulled down from object storage. Everything
# after transcription is shared.

AUDIO_EXTS = {".m4a", ".mp3", ".wav", ".webm", ".ogg", ".mp4"}
ARCHIVE_DIR = INBOX_DIR / "archive"

# Below this a "recording" is a mis-tap, not feedback. Guarding on the
# transcript rather than on duration keeps genuinely short notes ("too long
# today") while dropping the half-second taps that transcribe to nothing.
MIN_TRANSCRIPT_WORDS = 3


def _worker_slug(text: str) -> str:
    """Mirror of slugFor() in deploy/worker.js, so filenames compare equal."""
    s = re.sub(r"[^a-z0-9]+", "-", (text or "").lower())
    return re.sub(r"-+$", "", s.strip("-")[:60])


def episode_for_recording(path: pathlib.Path) -> dict | None:
    """Which episode this recording is about.

    The app puts the episode title in the upload URL and the Worker bakes it
    into the filename, so feedback left on an older episode is attributed
    correctly instead of landing on whatever aired most recently. A Shortcut
    cannot supply it, so fall back to the newest episode.
    """
    m = re.match(r"^feedback-\d{8}T\d{6}--(.+?)\.[a-z0-9]+$", path.name, re.I)
    if not m:
        return latest_episode()
    want = m.group(1)

    best, best_len = None, 0
    for f in EPISODES_DIR.glob("*.notes.json"):
        try:
            notes = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        got = _worker_slug(notes.get("title", ""))
        if not got:
            continue
        # Both sides are truncated at 60 chars, and the two slugifiers differ
        # slightly on underscores, so compare by shared prefix rather than
        # demanding equality.
        n = len(os.path.commonprefix([got, want]))
        if n > best_len and n >= 12:
            best, best_len = f, n
    if best is None:
        return latest_episode()
    try:
        notes = json.loads(best.read_text())
    except (OSError, json.JSONDecodeError):
        notes = {}
    slug = best.name.replace(".notes.json", "")
    return {"slug": slug, "title": notes.get("title") or slug,
            "date": notes.get("date", "")}


def transcribe_file(path: pathlib.Path) -> str:
    """Transcribe one recording. mlx_audio decodes m4a/webm/ogg via ffmpeg."""
    stt = _get_stt()
    result = stt.generate(str(path))
    return (result.text or "").strip()


def ingest_inbox(fetch: bool = True) -> int:
    """Transcribe, parse and file every pending feedback recording.

    Returns how many were added to the feedback log. Never raises for one bad
    recording: a corrupt file must not take down the episode that runs after it.
    """
    if fetch:
        try:
            from .publish import fetch_inbox
            fetch_inbox()
        except Exception as e:
            print(f"[feedback] could not pull the inbox ({type(e).__name__}: {e}); "
                  f"working with what is already local", file=sys.stderr)

    pending = sorted(p for p in INBOX_DIR.iterdir()
                     if p.is_file() and p.suffix.lower() in AUDIO_EXTS)
    if not pending:
        print("[feedback] no recordings waiting", file=sys.stderr)
        return 0

    print(f"[feedback] {len(pending)} recording(s) to process", file=sys.stderr)
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    added = 0

    for path in pending:
        print(f"\n[feedback] --- {path.name}", file=sys.stderr)
        try:
            transcript = transcribe_file(path)
        except Exception as e:
            print(f"[feedback] could not transcribe ({type(e).__name__}: {e}); "
                  f"leaving it in the inbox to retry", file=sys.stderr)
            continue

        words = len(transcript.split())
        if words < MIN_TRANSCRIPT_WORDS:
            print(f"[feedback] only {words} word(s) — treating as a mis-tap, "
                  f"archiving without logging", file=sys.stderr)
            shutil.move(str(path), str(ARCHIVE_DIR / path.name))
            continue

        episode = episode_for_recording(path)
        print(f"[feedback] about: {episode['title'][:70] if episode else '(unknown)'}",
              file=sys.stderr)
        print(f"[feedback] transcript ({words} words):", file=sys.stderr)
        print(f"           {transcript}", file=sys.stderr)

        try:
            parsed = parse_feedback(transcript)
        except Exception as e:
            print(f"[feedback] parse failed ({type(e).__name__}: {e}); "
                  f"logging the raw transcript instead", file=sys.stderr)
            parsed = {"raw_transcript": transcript}
        parsed.setdefault("raw_transcript", transcript)

        append_feedback(parsed, episode, source=path.name)
        shutil.move(str(path), str(ARCHIVE_DIR / path.name))
        added += 1

    print(f"\n[feedback] {added} entr(y/ies) added to {FEEDBACK_LOG.name}",
          file=sys.stderr)
    return added
