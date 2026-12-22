"""Fold listener feedback into the profile, then stop carrying it around.

Before this existed, feedback went exactly one place: the raw text was pasted
into the selector and writer prompts and left there. Three things were wrong
with that.

The profile was never corrected, so a complaint competed with the very line that
caused it. "Stop naming my hardware" sat in the same context window as a profile
that said "MacBook Pro M3 Pro, 18 GB unified memory", and the profile won.

Nothing was ever marked as handled, so an addressed complaint kept being
re-injected on every run until it aged out.

And it aged out by line count, mid-entry, with no warning.

So the digest edits the source of truth instead. It rewrites lines of the
profile, marks the feedback that drove each edit as folded in, and that feedback
stops reaching any prompt. The log keeps it as history.

Not everything fits. "The archive piece was from 2025 and I want what's new" is
a number in feeds.py, not a sentence in the profile. Those are written to
data/open_requests.md rather than quietly folded into prose where they would do
nothing, which is what used to happen.

Drift is bounded by construction rather than by asking the owner to review every
edit. The profile has a length ceiling, so folding feedback in means rewriting
sentences that are already there; it cannot accumulate rules until the brief is
sediment. Every prior version is kept. An edit that removes a whole section is
rejected and the run continues on the version before it.
"""
import pathlib
import re
import shutil
import sys
from datetime import datetime

from .config import PROFILE_PATH, FEEDBACK_LOG, DATA_DIR
from .llm import llm_json

PROFILE_HISTORY = DATA_DIR / "profile_history"
OPEN_REQUESTS = DATA_DIR / "open_requests.md"

# The brief is allowed to change, not to grow. Measured at 10,584 chars when
# this was written; the headroom lets a rewrite breathe while making "append
# another rule" impossible as a long-term strategy.
MAX_PROFILE_CHARS = 13000

# And it may not creep there either. The first real digest appended to five of
# six lines instead of rewriting them, for +502 characters, with the instruction
# "EDIT, DO NOT APPEND" sitting in the prompt. Prose asking for restraint does
# not produce restraint; a number does. Folding feedback in should mostly be a
# wash, so a digest that inflates the brief is rejected whole and the feedback
# stays pending rather than half-applied.
MAX_GROWTH_PER_DIGEST = 300

# How much unfolded feedback reaches a prompt. Entry-aware, unlike the line
# slicing this replaces, so a block is never cut in half.
PROMPT_MAX_ENTRIES = 6
PROMPT_MAX_CHARS = 6000


# --------------------------------------------------------------------------
# The feedback log's format lives here
# --------------------------------------------------------------------------

def parse_entries(text: str | None = None) -> list[dict]:
    """Split the feedback log into entries, newest last."""
    if text is None:
        text = FEEDBACK_LOG.read_text() if FEEDBACK_LOG.exists() else ""
    blocks = [b for b in re.split(r"(?m)^(?=## )", text) if b.strip().startswith("## ")]
    out = []
    for b in blocks:
        src = re.search(r"(?m)^\*\*Source\*\*:\s*(\S+)\s*$", b)
        ep = re.search(r"(?m)^\*\*Episode\*\*:\s*(\S+)\s*$", b)
        out.append({
            "block": b,
            "source": src.group(1) if src else None,
            "episode": ep.group(1) if ep else None,
            "folded": "**Folded in**:" in b,
        })
    return out


def unconsumed_entries() -> list[dict]:
    return [e for e in parse_entries() if not e["folded"]]


def recent_feedback_text(max_entries: int = PROMPT_MAX_ENTRIES,
                         max_chars: int = PROMPT_MAX_CHARS) -> str:
    """The feedback a prompt should still see: whole entries, none folded in.

    Anything already folded into the profile is excluded — the profile now says
    it, and repeating it in the prompt is what let a stale complaint argue with
    the document that was supposed to have absorbed it.
    """
    pending = unconsumed_entries()
    if not pending:
        return "(no unaddressed feedback)"
    chosen, size = [], 0
    for e in reversed(pending[-max_entries:]):
        if size + len(e["block"]) > max_chars and chosen:
            break
        chosen.append(e["block"])
        size += len(e["block"])
    return "\n".join(reversed(chosen)).strip()


def mark_consumed(sources: list[str]) -> int:
    """Stamp entries as folded into the profile. They stay as history."""
    if not sources or not FEEDBACK_LOG.exists():
        return 0
    ts = datetime.now().isoformat(timespec="seconds")
    text = FEEDBACK_LOG.read_text()
    out, n = [], 0
    for e in parse_entries(text):
        b = e["block"]
        if e["source"] in sources and not e["folded"]:
            # after the Source line, so the marker travels with the entry
            b = re.sub(r"(?m)^(\*\*Source\*\*:.*)$",
                       rf"\1\n**Folded in**: {ts}", b, count=1)
            n += 1
        out.append(b)
    preamble = text[:text.index(out[0])] if out else text
    FEEDBACK_LOG.write_text(preamble + "".join(out))
    return n


# --------------------------------------------------------------------------
# The digest
# --------------------------------------------------------------------------

DIGEST_SYSTEM = """You maintain the editorial brief for one listener's personal podcast.

The brief (profile.md) is the source of truth for what the show is and how it is
written. Everything downstream reads it. The listener leaves spoken feedback after
episodes. Your job is to fold that feedback INTO the brief so the show changes, and
so the complaint never has to be made again.

EDIT, DO NOT APPEND. The brief has a hard size limit and it is close to it. When
feedback contradicts a line, rewrite THAT LINE. Do not add a new rule underneath
saying the opposite; that leaves the brief arguing with itself, which is exactly the
failure this exists to fix. A brief that grows every time the listener speaks becomes
a pile of caveats nobody can follow.

MAKE THE SMALLEST EDIT THAT FULLY SETTLES IT. If the listener says "stop mentioning
my hardware", find every place the brief supplies or invites hardware detail and
remove it. Half-fixing means they have to say it again.

MATCH `find` EXACTLY. It must be a verbatim substring of the current brief,
copied character for character, long enough to be unique. An edit whose `find`
text is not present is discarded and the feedback goes unaddressed.

ACCOUNT FOR EVERY POINT THE LISTENER MADE. Break their feedback into individual
points and give each one a kind. Do not skip a point because it is awkward; a point
you leave out is a point that silently goes nowhere.

  "edit"        — a durable preference about what the show covers or how it is
                  written, and the brief is the right place for it.
  "unresolved"  — they want something the brief cannot control. See the list of
                  program settings below. Writing these into the brief does nothing.
  "already_done"— the brief already says this. Change nothing.
  "one_off"     — a reaction to a single episode that says nothing about future
                  ones. "I didn't like the first segment." No action.

For "edit", give the LINE NUMBER to replace and the full replacement text for that
line. Line numbers are shown in the brief below. Replace the whole line. To delete a
line, set replace to an empty string.

EDIT, DO NOT APPEND. Rewrite the line so it says the new thing. Do not copy the old
line and add a sentence to the end of it — that is how a brief turns into a pile of
caveats, and a digest that inflates the brief is rejected outright.

Be conservative. An edit you are unsure about costs the listener their brief; a
request you route to "unresolved" costs them nothing but a line in a file."""


def _not_in_the_brief() -> str:
    """What the program controls, read from the program itself.

    The abstract instruction "anything about the machinery" was not enough: the
    first real digest wrote "News for me (3-4 items)" into the brief, where it
    does nothing at all, because the count lives in EPISODE_PROFILES. Naming the
    settings and their current values makes that mistake impossible to repeat,
    and reading them from the code means this cannot go stale.
    """
    from .config import EPISODE_PROFILES, DEFAULT_PROFILE, MAX_WORDS_PER_ITEM
    from .selector import COVERAGE_COOLDOWN_DAYS
    import inspect
    from .feeds import fetch_hn_archive, ARXIV_CATEGORIES
    sig = inspect.signature(fetch_hn_archive)
    lo = sig.parameters["min_days"].default
    hi = sig.parameters["max_days"].default
    prof = EPISODE_PROFILES[DEFAULT_PROFILE]
    return f"""These are set in code, NOT in the brief. Editing the brief to ask for a
different value changes nothing at all — the program will not read it. If the listener
asks for one of these, it is "unresolved".

  - news items per episode: {prof['n_news']}          (engine/config.py, EPISODE_PROFILES)
  - episode length target: {prof['target_words']} words   (engine/config.py, EPISODE_PROFILES)
  - most words one item may get: {MAX_WORDS_PER_ITEM}  (engine/config.py)
  - how old the 'interesting' pick may be: {lo} to {hi} days
      (engine/feeds.py, fetch_hn_archive — asking the brief for "recent" here does nothing)
  - days before a topic may repeat: {COVERAGE_COOLDOWN_DAYS}   (engine/selector.py)
  - which sources are fetched at all: Hacker News, arXiv ({", ".join(ARXIV_CATEGORIES)}),
      GitHub, Brave news   (engine/feeds.py)

Also not the brief: audio, voices, the phone app, and anything about how the program
runs rather than what the show should contain."""


def _profile_sections(text: str) -> set[str]:
    return set(re.findall(r"(?m)^#\s+(.+)$", text))


def _numbered(profile: str) -> str:
    """The brief with line numbers, for unambiguous addressing."""
    return "\n".join(f"{i:3d}| {ln}" for i, ln in enumerate(profile.splitlines(), 1))


def _apply_edits(profile: str, points: list[dict]) -> tuple[str, list[dict], list[dict]]:
    """Apply line-addressed edits. Returns (new_profile, applied, rejected).

    Addressed by line number rather than by quoting the text to replace. The
    quoting contract failed on three of four edits in testing: the model dropped
    markdown emphasis when copying, so the anchor matched nothing and the edit
    was silently dropped. A line number cannot be paraphrased.
    """
    lines = profile.splitlines()
    applied, rejected = [], []
    edits = []
    for pt in points:
        if not isinstance(pt, dict) or pt.get("kind") != "edit":
            continue
        try:
            n = int(pt.get("line", 0))
        except (TypeError, ValueError):
            rejected.append({**pt, "why_rejected": "line is not a number"})
            continue
        if not (1 <= n <= len(lines)):
            rejected.append({**pt, "why_rejected": f"line {n} is outside the brief"})
            continue
        if not lines[n - 1].strip():
            rejected.append({**pt, "why_rejected": f"line {n} is blank"})
            continue
        edits.append((n, pt))

    seen = set()
    for n, pt in sorted(edits, key=lambda x: -x[0]):
        if n in seen:
            rejected.append({**pt, "why_rejected": f"line {n} already edited"})
            continue
        seen.add(n)
        repl = str(pt.get("replace", ""))
        was = lines[n - 1]
        if repl.strip() == was.strip():
            continue

        # A bolded span in this brief is a directive, not decoration. An edit
        # that drops one is deleting a rule. Testing produced exactly that: an
        # edit meant to settle "stop naming my year in school" replaced the
        # whole line and took "**Never mention my hardware on air.**" with it,
        # silently removing the listener's most-repeated request. The section
        # guard could not see it because the heading survived.
        lost = [b for b in re.findall(r"\*\*(.+?)\*\*", was) if b not in repl]
        if lost:
            rejected.append({**pt, "why_rejected":
                             f"would delete the directive **{lost[0][:60]}**"})
            continue

        # An edit that changes only digits is almost always the model trying to
        # retune something the brief does not control — item counts, lengths.
        # Those are set in code and rewriting the prose changes nothing while
        # making the brief describe a show that is not being made.
        if re.sub(r"\d+", "#", was).strip() == re.sub(r"\d+", "#", repl).strip():
            rejected.append({**pt, "why_rejected":
                             "only changes a number; those are set in code, not the brief"})
            continue

        pt["_was"] = was
        lines[n - 1] = repl
        applied.append(pt)

    out = "\n".join(l for l in lines if l is not None)
    if profile.endswith("\n") and not out.endswith("\n"):
        out += "\n"
    return out, applied, rejected


def _write_open_requests(items: list[dict]) -> None:
    """Append things the brief cannot express, so they are not lost."""
    if not items:
        return
    ts = datetime.now().isoformat(timespec="seconds")
    lines = [f"\n## {ts}"]
    for it in items:
        if not isinstance(it, dict):
            continue
        req = str(it.get("feedback", "") or it.get("request", "")).strip()
        if not req:
            continue
        lines.append(f"- **{req}**")
        where = str(it.get("where_it_would_live", "")).strip()
        why = str(it.get("reason", "")).strip()
        if why:
            lines.append(f"  - why not the brief: {why}")
        if where:
            lines.append(f"  - would change: {where}")
    if len(lines) == 1:
        return
    with open(OPEN_REQUESTS, "a") as f:
        f.write("\n".join(lines) + "\n")


def digest_feedback(dry_run: bool = False) -> dict:
    """Fold unaddressed feedback into the profile. Returns a report."""
    pending = unconsumed_entries()
    report = {"pending": len(pending), "applied": 0, "unmatched": 0,
              "unresolved": 0, "expired": 0, "consumed": 0, "reverted": False}
    if not pending:
        print("[digest] no unaddressed feedback", file=sys.stderr)
        return report

    profile = PROFILE_PATH.read_text()
    blocks = "\n\n".join(e["block"].strip() for e in pending)
    user = f"""CURRENT BRIEF, line numbered ({len(profile)} characters):
--- BEGIN BRIEF ---
{_numbered(profile)}
--- END BRIEF ---

WHAT THE BRIEF DOES NOT CONTROL:
{_not_in_the_brief()}

UNADDRESSED LISTENER FEEDBACK:
{blocks}

Break the feedback into points and decide each one. Output JSON:
{{
  "points": [
    {{"feedback": "the point, in a few words",
      "kind": "edit" | "unresolved" | "already_done" | "one_off",
      "line": <line number, for kind=edit only>,
      "replace": "the full replacement text for that line, for kind=edit only",
      "reason": "why this kind",
      "where_it_would_live": "for kind=unresolved: what part of the program"}}
  ]
}}"""

    try:
        result = llm_json(DIGEST_SYSTEM, user, max_tokens=3000, temperature=0.2)
    except Exception as e:
        print(f"[digest] failed ({type(e).__name__}: {e}); brief unchanged",
              file=sys.stderr)
        return report

    points = [p for p in (result.get("points") or []) if isinstance(p, dict)]
    by_kind = {}
    for pt in points:
        by_kind.setdefault(str(pt.get("kind", "?")), []).append(pt)
    unresolved = by_kind.get("unresolved", [])
    report["unresolved"] = len(unresolved)
    report["already_done"] = len(by_kind.get("already_done", []))
    report["expired"] = len(by_kind.get("one_off", []))

    new_profile, applied, rejected = _apply_edits(profile, points)
    report["applied"], report["unmatched"] = len(applied), len(rejected)

    for e in applied:
        print(f"[digest] EDIT line {e.get('line')} — {str(e.get('feedback',''))[:80]}",
              file=sys.stderr)
        print(f"[digest]   - {str(e.get('_was',''))[:120]}", file=sys.stderr)
        print(f"[digest]   + {str(e.get('replace',''))[:120]}", file=sys.stderr)
    for e in rejected:
        print(f"[digest] REJECTED edit: {e.get('why_rejected')} "
              f"({str(e.get('feedback',''))[:60]})", file=sys.stderr)
    for u in unresolved:
        print(f"[digest] NOT the brief's to fix: {str(u.get('feedback',''))[:80]}",
              file=sys.stderr)
        print(f"[digest]   would change: {str(u.get('where_it_would_live',''))[:90]}",
              file=sys.stderr)
    for a in by_kind.get("already_done", []):
        print(f"[digest] already in the brief: {str(a.get('feedback',''))[:80]}",
              file=sys.stderr)

    # --- guards, in order of how cheap they are to check ---
    appended = sum(1 for e in applied
                   if str(e.get("replace", "")).startswith(str(e.get("find", "")).rstrip()))
    if appended:
        print(f"[digest] note: {appended}/{len(applied)} edit(s) appended rather "
              f"than rewrote", file=sys.stderr)
    report["appended"] = appended

    growth = len(new_profile) - len(profile)
    if growth > MAX_GROWTH_PER_DIGEST:
        print(f"[digest] REJECTED: brief would grow {growth} chars, over the "
              f"{MAX_GROWTH_PER_DIGEST} limit for one digest. Feedback is meant to be "
              f"folded in by rewriting, not stacked on top. Brief unchanged, feedback "
              f"left pending.", file=sys.stderr)
        report.update(applied=0, reverted=True)
        return report

    if len(new_profile) > MAX_PROFILE_CHARS:
        print(f"[digest] REJECTED: brief would grow to {len(new_profile)} chars, "
              f"over the {MAX_PROFILE_CHARS} ceiling. Feedback must be folded in "
              f"by rewriting, not appending. Brief unchanged.", file=sys.stderr)
        report.update(applied=0, reverted=True)
        return report

    lost = _profile_sections(profile) - _profile_sections(new_profile)
    if lost:
        print(f"[digest] REJECTED: edits would delete section(s) {sorted(lost)}. "
              f"Brief unchanged.", file=sys.stderr)
        report.update(applied=0, reverted=True)
        return report

    if dry_run:
        # Write the candidate somewhere diffable. The console prints truncated
        # find/replace pairs, which is useless for judging an edit whose change
        # is past the truncation point.
        import tempfile, os
        out = pathlib.Path(os.environ.get("DIGEST_DRY_OUT")
                           or (tempfile.gettempdir() + "/profile_candidate.md"))
        out.write_text(new_profile)
        print(f"[digest] dry run; candidate brief written to {out}", file=sys.stderr)
        report["candidate"] = str(out)
        return report

    _write_open_requests(unresolved)

    if applied:
        PROFILE_HISTORY.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        shutil.copy2(PROFILE_PATH, PROFILE_HISTORY / f"profile_{stamp}.md")
        PROFILE_PATH.write_text(new_profile)
        print(f"[digest] brief updated: {len(profile)} -> {len(new_profile)} chars "
              f"(previous version in {PROFILE_HISTORY.name}/profile_{stamp}.md)",
              file=sys.stderr)

    # An entry is done with once it has been acted on OR judged to need nothing.
    # Leaving it pending would re-inject it every run, which is the behaviour
    # this module exists to end. Anything routed to unresolved stays pending
    # only if nothing else in its entry was handled.
    if applied or points:
        report["consumed"] = mark_consumed([e["source"] for e in pending if e["source"]])
        print(f"[digest] {report['consumed']} entr(y/ies) marked as folded in; "
              f"they will not be re-injected", file=sys.stderr)
    return report
