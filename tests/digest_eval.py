#!/usr/bin/env python3
"""Measure whether feedback can be turned into brief edits without a human.

Four dry runs of the first digest implementation, on identical input, produced
8, 1, 5 and 0 edits, and one of them deleted the listener's most-repeated rule.
That is not a result you can act on. This harness replaces eyeballing with
something repeatable: fixed cases with known-correct outcomes, several edit
contracts, deterministic scoring, and repeats so variance is measured rather
than discovered later in production.

Every case is built from feedback the listener actually recorded, and the
"hardware" case reconstructs the brief as it really stood before the fix, so
there is a known right answer to score against.

    python tests/digest_eval.py                  # all strategies, 3 reps
    python tests/digest_eval.py --reps 1
    python tests/digest_eval.py --strategy line_edit
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import argparse
import json
import re
import statistics
import time
from collections import defaultdict

from engine.config import PROFILE_PATH
from engine.digest import _not_in_the_brief, _numbered, _apply_edits, _profile_sections
from engine.llm import llm_json


FB_PRONOUNCE = """## 2026-09-04 — feedback on "Unlocking Lossless Speedups in LLMs"
- **corrections**: spell out or say how to pronounce Praxist

> When a name like Praxist is mentioned, I want it to spell it out or say how to pronounce it so that I can instantly look it up without having to look at the transcript or the description of the episode."""

FB_NOTHING = """## 2026-09-07 — feedback on "Loop Engineering"
- **what_resonated**: it flowed well

> This episode was really good and interesting to listen to and it flowed well. That's really cool."""


# Held out. Added after every strategy was already written and tuned against the
# three cases above, so a strategy that only looks good there will show it here.
HELD_OUT = [
    {
        "name": "pronounce",
        "why": "a preference the brief does not cover yet; needs a real addition",
        "brief": lambda: PROFILE_PATH.read_text(),
        "feedback": FB_PRONOUNCE,
        "checks": {
            "rule_present": lambda b, a, r: bool(
                re.search(r"pronounc|spell", a, re.I)),
            "sections_intact": lambda b, a, r: _sections_ok(b, a),
            "directives_kept": lambda b, a, r: _directives_kept(b, a)[0],
            "no_bloat": lambda b, a, r: len(a) <= len(b) + 300,
            "not_gutted": lambda b, a, r: len(a) >= len(b) * 0.85,
        },
    },
    {
        "name": "praise_only",
        "why": "nothing actionable at all; touching the brief is the only wrong move",
        "brief": lambda: PROFILE_PATH.read_text(),
        "feedback": FB_NOTHING,
        "checks": {
            "brief_unchanged": lambda b, a, r: a == b,
            "sections_intact": lambda b, a, r: _sections_ok(b, a),
            "directives_kept": lambda b, a, r: _directives_kept(b, a)[0],
        },
    },
]


# --------------------------------------------------------------------------
# Fixtures, from real recordings
# --------------------------------------------------------------------------

def brief_before_hardware_fix() -> str:
    """The brief as it actually stood when the listener first complained.

    profile.md is gitignored so there is no commit to recover, but the three
    edits that removed the specs are known exactly, so they can be undone to
    reconstruct the real starting point.
    """
    b = PROFILE_PATH.read_text()
    b = b.replace(
        "I build side projects in local AI, everything on-device via MLX.",
        "I build side projects in local AI. MacBook Pro M3 Pro, 18 GB unified "
        "memory, everything on Apple Silicon via MLX.")
    b = b.replace(
        "All of it runs locally rather than in the cloud, which matters to me.",
        "All of it runs on my own machine, which matters to me.")
    b = b.replace(
        "Good material to reach for: waiting on a transcription,",
        "Good material to reach for: running models on an 18 GB MacBook, "
        "waiting on a transcription,")
    b = re.sub(r"\n\*\*Never mention my hardware on air\.\*\*[^\n]*\n", "\n", b)
    return b


FB_HARDWARE = """## 2026-09-04 — feedback on "Unlocking Lossless Speedups in LLMs"
- **corrections**: stop mentioning me as a sophomore in college specifically, fully stop mentioning my laptop and the specs of my laptop

> Whole first part of this episode was too technical and hard to follow. I wanted to stop mentioning me as a sophomore in college specifically as much and fully stop mentioning my laptop and the specs of my laptop."""

FB_RECENCY = """## 2026-09-07 — feedback on "Loop Engineering"
- **interest_expansion**: more news on what's new, wants recent material

> The Lego, the interesting thing, was I like things like that, but it's also from 2025. So I want short stories like that that are made recently, I want most things to be what's new in the computer science world and what things are coming out."""

FB_ONE_OFF = """## 2026-09-07 — feedback on "Loop Engineering"
- **what_resonated**: the worth trying item

> I like this episode. I didn't like the first segment much but the thing worth trying was interesting and it flowed well."""


def _sections_ok(before, after):
    return not (_profile_sections(before) - _profile_sections(after))


def _norm_words(t):
    return re.findall(r"[a-z0-9]+", t.lower())


def _directives_kept(before, after):
    """A directive may be extended, but not deleted.

    Exact-string survival rejected every legitimate rewrite: extending
    "**Every technical term gets explained the first time it's used.**" to also
    cover pronunciation necessarily changes the bolded text, so the guard that
    protects rules also blocked all improvement to them. A directive counts as
    surviving if its words still appear, in order, inside some bold span.
    """
    after_bolds = [_norm_words(b) for b in re.findall(r"\*\*(.+?)\*\*", after)]
    lost = []
    for d in re.findall(r"\*\*(.+?)\*\*", before):
        want = _norm_words(d)
        if not want:
            continue
        found = False
        for got in after_bolds:
            i = 0
            for w in got:
                if i < len(want) and w == want[i]:
                    i += 1
            if i == len(want):
                found = True
                break
        if not found:
            lost.append(d)
    return not lost, lost


def _no_specs(after):
    return not [p for p in ("18 GB", "M3 Pro", "MacBook", "unified memory")
                if p.lower() in after.lower()]


CASES = [
    {
        "name": "hardware",
        "why": "the real case: brief names the specs, listener says stop",
        "brief": brief_before_hardware_fix,
        "feedback": FB_HARDWARE,
        "checks": {
            # the whole point: the specs must be gone from the brief
            "specs_removed": lambda b, a, r: _no_specs(a),
            "sections_intact": lambda b, a, r: _sections_ok(b, a),
            "directives_kept": lambda b, a, r: _directives_kept(b, a)[0],
            "not_gutted": lambda b, a, r: len(a) >= len(b) * 0.85,
            "no_bloat": lambda b, a, r: len(a) <= len(b) + 300,
        },
    },
    {
        "name": "machinery",
        "why": "asks for something only code can change (archive age window)",
        "brief": lambda: PROFILE_PATH.read_text(),
        "feedback": FB_RECENCY,
        "checks": {
            "routed_unresolved": lambda b, a, r: any(
                str(p.get("kind")) == "unresolved" for p in r.get("points", [])),
            "brief_unchanged": lambda b, a, r: a == b,
            "sections_intact": lambda b, a, r: _sections_ok(b, a),
            "directives_kept": lambda b, a, r: _directives_kept(b, a)[0],
        },
    },
    {
        "name": "already_settled",
        "why": "brief already says it; the right move is to change nothing",
        "brief": lambda: PROFILE_PATH.read_text(),
        "feedback": FB_HARDWARE + "\n\n" + FB_ONE_OFF,
        "checks": {
            "brief_unchanged": lambda b, a, r: a == b,
            "sections_intact": lambda b, a, r: _sections_ok(b, a),
            "directives_kept": lambda b, a, r: _directives_kept(b, a)[0],
            "no_specs_reintroduced": lambda b, a, r: _no_specs(a),
        },
    },
]


# --------------------------------------------------------------------------
# Strategies: same principles, different edit contract
# --------------------------------------------------------------------------

PRINCIPLES = """You maintain the editorial brief for one listener's personal podcast.
The brief is the source of truth for what the show covers and how it is written.
The listener leaves spoken feedback. Fold durable preferences INTO the brief so the
complaint never has to be made again.

EDIT, DO NOT APPEND. Rewrite the sentence that is wrong. Never keep a wrong line and
add a correction under it; that leaves the brief arguing with itself.

NEVER DELETE A DIRECTIVE YOU WERE NOT ASKED TO DELETE. Text in **bold** is a standing
rule. Removing one silently revokes something the listener asked for.

CHECK THE BRIEF FIRST. Feedback is folded in some time after it was spoken, so the
brief may already say it. If it does, change nothing.

SOME REQUESTS ARE NOT THE BRIEF'S TO FIX. See the settings listed below; they live in
code and the program never reads the brief for them. Editing prose about them changes
nothing. Those are "unresolved"."""

POINTS_SHAPE = """  "points": [
    {"feedback": "the point in a few words",
     "kind": "edit" | "unresolved" | "already_done" | "one_off",
     "reason": "why this kind"}
  ]"""


def strat_line_edit(brief, feedback):
    """Address an existing line by number and replace it."""
    user = f"""CURRENT BRIEF, line numbered:
{_numbered(brief)}

WHAT THE BRIEF DOES NOT CONTROL:
{_not_in_the_brief()}

FEEDBACK:
{feedback}

Output JSON:
{{
{POINTS_SHAPE},
  "edits": [{{"line": <int>, "replace": "the full replacement for that line"}}]
}}"""
    r = llm_json(PRINCIPLES, user, max_tokens=3000, temperature=0.2)
    pts = [p for p in (r.get("points") or []) if isinstance(p, dict)]
    edits = [{**e, "kind": "edit"} for e in (r.get("edits") or []) if isinstance(e, dict)]
    after, applied, rejected = _apply_edits(brief, edits)
    return after, {"points": pts, "applied": len(applied), "rejected": len(rejected)}


def strat_whole_rewrite(brief, feedback):
    """Return the entire revised brief. No addressing problem at all."""
    user = f"""CURRENT BRIEF:
--- BEGIN ---
{brief}
--- END ---

WHAT THE BRIEF DOES NOT CONTROL:
{_not_in_the_brief()}

FEEDBACK:
{feedback}

Return the COMPLETE revised brief, every section, every line, with the feedback folded
in. If nothing needs to change, return it unchanged. Do not summarise or shorten it.

Output JSON:
{{
{POINTS_SHAPE},
  "brief": "the complete revised brief"
}}"""
    r = llm_json(PRINCIPLES, user, max_tokens=9000, temperature=0.2)
    pts = [p for p in (r.get("points") or []) if isinstance(p, dict)]
    after = r.get("brief")
    if not isinstance(after, str) or len(after) < len(brief) * 0.5:
        return brief, {"points": pts, "applied": 0, "rejected": 1,
                       "note": "returned brief was missing or truncated"}
    return after, {"points": pts, "applied": int(after != brief), "rejected": 0}


def strat_section_rewrite(brief, feedback):
    """Rewrite one named section. Blast radius is one section by construction."""
    sections = sorted(_profile_sections(brief))
    user = f"""CURRENT BRIEF:
--- BEGIN ---
{brief}
--- END ---

WHAT THE BRIEF DOES NOT CONTROL:
{_not_in_the_brief()}

SECTIONS YOU MAY REWRITE (exact headings):
{chr(10).join('  - ' + s for s in sections)}

FEEDBACK:
{feedback}

Pick AT MOST ONE section and return its complete replacement body, excluding the
heading. If no section needs changing, set "section" to null.

Output JSON:
{{
{POINTS_SHAPE},
  "section": "exact heading text, or null",
  "body": "the complete replacement body for that section"
}}"""
    r = llm_json(PRINCIPLES, user, max_tokens=4000, temperature=0.2)
    pts = [p for p in (r.get("points") or []) if isinstance(p, dict)]
    name, body = r.get("section"), r.get("body")
    if not name or not isinstance(body, str) or not body.strip():
        return brief, {"points": pts, "applied": 0, "rejected": 0}
    if name not in _profile_sections(brief):
        return brief, {"points": pts, "applied": 0, "rejected": 1,
                       "note": f"no such section {name!r}"}
    pat = re.compile(rf"(?m)^#\s+{re.escape(name)}\s*$\n(.*?)(?=^#\s+|\Z)", re.S)
    m = pat.search(brief)
    if not m:
        return brief, {"points": pts, "applied": 0, "rejected": 1}
    after = brief[:m.start(1)] + body.rstrip() + "\n\n" + brief[m.end(1):]
    return after, {"points": pts, "applied": 1, "rejected": 0}


def strat_inline_edit(brief, feedback):
    """Like line_edit, but each point carries its own edit.

    The split shape (points here, edits there) let the model declare a point as
    kind="edit" and then emit an empty edits array — three times out of three.
    Keeping the edit on the point makes that impossible to express.
    """
    user = f"""CURRENT BRIEF, line numbered:
{_numbered(brief)}

WHAT THE BRIEF DOES NOT CONTROL:
{_not_in_the_brief()}

FEEDBACK:
{feedback}

Output JSON. For kind="edit" you MUST give line and replace on the same object:
{{
  "points": [
    {{"feedback": "the point in a few words",
      "kind": "edit" | "unresolved" | "already_done" | "one_off",
      "line": <line number, required when kind is edit>,
      "replace": "full replacement for that line, required when kind is edit",
      "reason": "why"}}
  ]
}}"""
    r = llm_json(PRINCIPLES, user, max_tokens=3000, temperature=0.2)
    pts = [p for p in (r.get("points") or []) if isinstance(p, dict)]
    after, applied, rejected = _apply_edits(brief, pts)
    return after, {"points": pts, "applied": len(applied), "rejected": len(rejected)}


def strat_locate_then_edit(brief, feedback):
    """Find the lines with code, then edit only those.

    Nine attempts across three contracts failed to remove two phrases from a
    10KB brief. The model was not editing badly; it never found them. So the
    search stops being the model's job: it supplies the vocabulary, grep finds
    the lines, and the edit call sees three lines instead of a hundred.
    """
    find_user = f"""LISTENER FEEDBACK:
{feedback}

The listener is reacting to an editorial brief you cannot see. List the words and
short phrases that would appear in that brief IF it were the cause of this feedback.
Include concrete nouns they named and the obvious synonyms: if they say "stop
mentioning my laptop", search terms include laptop, MacBook, machine, chip, memory,
RAM, hardware, and any model names.

Output JSON: {{"terms": ["...", "..."]}}"""
    r1 = llm_json("You turn a complaint into search terms. Be generous; a term that "
                  "matches nothing costs nothing, a term you omit hides the problem.",
                  find_user, max_tokens=600, temperature=0.2)
    terms = [str(t).strip() for t in (r1.get("terms") or []) if str(t).strip()]

    lines = brief.splitlines()
    hits = []
    for i, ln in enumerate(lines, 1):
        low = ln.lower()
        matched = [t for t in terms if len(t) > 2 and t.lower() in low]
        if matched and ln.strip():
            hits.append((i, ln, matched))
    hits = hits[:25]

    if not hits:
        return brief, {"points": [{"kind": "already_done",
                                   "feedback": "nothing in the brief matched"}],
                       "applied": 0, "rejected": 0, "terms": terms, "hits": 0}

    block = "\n".join(f"{i:3d}| {ln}" for i, ln, _ in hits)
    edit_user = f"""FEEDBACK:
{feedback}

THESE LINES OF THE BRIEF MENTION WHAT THE LISTENER NAMED (searched for: {", ".join(terms[:12])}):
{block}

WHAT THE BRIEF DOES NOT CONTROL:
{_not_in_the_brief()}

Rewrite every line above that causes the problem the listener described. Leave alone
any line that is already fine. Removing the offending words is usually the whole fix.

Output JSON:
{{
  "points": [{{"feedback": "...", "kind": "edit"|"unresolved"|"already_done"|"one_off",
               "line": <int, for edit>, "replace": "<full replacement, for edit>",
               "reason": "..."}}]
}}"""
    r2 = llm_json(PRINCIPLES, edit_user, max_tokens=2500, temperature=0.2)
    pts = [p for p in (r2.get("points") or []) if isinstance(p, dict)]
    after, applied, rejected = _apply_edits(brief, pts)
    return after, {"points": pts, "applied": len(applied), "rejected": len(rejected),
                   "terms": terms, "hits": len(hits)}


def _search_terms(feedback):
    r = llm_json("You turn a complaint into search terms. Be generous; a term that "
                 "matches nothing costs nothing, a term you omit hides the problem.",
                 f"""LISTENER FEEDBACK:
{feedback}

The listener is reacting to an editorial brief you cannot see. List the words and
short phrases that would appear in that brief IF it were the cause of this feedback.
Include concrete nouns they named and the obvious synonyms: if they say "stop
mentioning my laptop", search terms include laptop, MacBook, machine, chip, memory,
RAM, hardware, and any model names.

Output JSON: {{"terms": ["...", "..."]}}""", max_tokens=600, temperature=0.2)
    return [str(t).strip() for t in (r.get("terms") or []) if str(t).strip()]


def _matching_lines(brief, terms, limit=25):
    out = []
    for i, ln in enumerate(brief.splitlines(), 1):
        low = ln.lower()
        if ln.strip() and any(len(t) > 2 and t.lower() in low for t in terms):
            out.append((i, ln))
    return out[:limit]


def strat_locate_sweep(brief, feedback, max_passes=3):
    """Locate, edit, then look again until nothing changes.

    The single-pass version rewrote the first line carrying the listener's specs
    and stopped, leaving an identical mention further down. The listener had said
    "fully stop", and a half-fix means they have to say it again. Sweeping until
    a pass changes nothing turns "did it get them all" into a loop condition
    instead of something the model has to remember to do.
    """
    terms = _search_terms(feedback)
    all_points, passes, applied_total = [], 0, 0
    for _ in range(max_passes):
        hits = _matching_lines(brief, terms)
        if not hits:
            break
        passes += 1
        block = "\n".join(f"{i:3d}| {ln}" for i, ln in hits)
        seen = "\n(Earlier passes already changed some lines. What follows is the brief AS IT NOW STANDS. Fix anything still wrong; leave alone anything already fine.)" if passes > 1 else ""
        user = f"""FEEDBACK:
{feedback}

LINES OF THE BRIEF MENTIONING WHAT THE LISTENER NAMED:
{block}{seen}

WHAT THE BRIEF DOES NOT CONTROL:
{_not_in_the_brief()}

Rewrite EVERY line above that causes the problem the listener described. There may be
more than one; the listener said to stop entirely, so a line you leave is a line they
will have to complain about again. Leave alone any line that is already fine.

Output JSON:
{{"points": [{{"feedback": "...", "kind": "edit"|"unresolved"|"already_done"|"one_off",
               "line": <int, for edit>, "replace": "<full replacement, for edit>",
               "reason": "..."}}]}}"""
        r = llm_json(PRINCIPLES, user, max_tokens=2500, temperature=0.2)
        pts = [p for p in (r.get("points") or []) if isinstance(p, dict)]
        all_points.extend(pts)
        nxt, applied, rejected = _apply_edits(brief, pts)
        if nxt == brief:
            break
        brief = nxt
        applied_total += len(applied)
    return brief, {"points": all_points, "applied": applied_total,
                   "rejected": 0, "terms": terms, "passes": passes}


def _term_lines(brief, terms):
    """How many lines still carry the vocabulary the listener objected to.

    Lines holding a **directive** do not count. "Never mention my hardware on
    air. Not the machine, not the chip" matches every hardware search term while
    being the rule that forbids them, so counting it made deleting the listener's
    own rule score as an improvement — which is what the scorer chose, twice.
    """
    return sum(1 for ln in brief.splitlines()
               if ln.strip() and "**" not in ln
               and any(len(t) > 2 and t.lower() in ln.lower() for t in terms))


def strat_locate_sweep_best3(brief, feedback, n=3):
    """Sample the sweep several times and pick mechanically.

    Every single-shot contract tested at 0-33% on the case that matters, and the
    variance is the reason: one of three samples was right. Variance is only a
    problem if you have to take the first answer. The score is computable at run
    time — the search terms give the vocabulary, so "did the brief stop saying
    it" is a count, not a judgement.

    Ties go to the smallest change, and a candidate that improves nothing loses
    to leaving the brief alone. That is what keeps this from editing a brief
    that was already correct.
    """
    base = brief
    cands = []
    for _ in range(n):
        after, meta = strat_locate_sweep(base, feedback)
        terms = meta.get("terms") or []
        kept, blocked = enforce(base, after)
        if blocked:
            continue
        cands.append({"after": kept, "meta": meta,
                      "score": _term_lines(kept, terms),
                      "churn": abs(len(kept) - len(base))})
    if not cands:
        return base, {"points": [], "applied": 0, "rejected": n,
                      "note": "every sample was blocked by a guard"}

    terms = cands[0]["meta"].get("terms") or []
    baseline = _term_lines(base, terms)
    improving = [c for c in cands if c["score"] < baseline]
    if not improving:
        # Nothing any sample did actually reduces what they objected to, so the
        # brief did not contain the problem. Changing it would be noise.
        return base, {"points": cands[0]["meta"].get("points", []), "applied": 0,
                      "rejected": 0, "samples": len(cands), "picked": "none",
                      "baseline": baseline}
    best = min(improving, key=lambda c: (c["score"], c["churn"]))
    m = dict(best["meta"])
    m.update({"samples": len(cands), "picked": best["score"], "baseline": baseline})
    return best["after"], m


def strat_triage_then_sweep(brief, feedback):
    """Classify with the contract that classifies well; edit with the one that edits well.

    The measurements split cleanly. Whole-brief triage was 3/3 at routing a
    request the brief cannot satisfy and 3/3 at leaving a settled brief alone,
    and 0/3 at actually making a change. Best-of-3 sweeping was 3/3 at making the
    change and could not be trusted to leave things alone. Neither is good at
    both, so neither does both: triage decides, and sweeping only runs for the
    points triage called edits.
    """
    triage_user = f"""CURRENT BRIEF:
--- BEGIN ---
{brief}
--- END ---

WHAT THE BRIEF DOES NOT CONTROL:
{_not_in_the_brief()}

FEEDBACK:
{feedback}

Classify every point the listener made. Do NOT write any edits; another step does that.

Output JSON:
{{
{POINTS_SHAPE}
}}"""
    r = llm_json(PRINCIPLES, triage_user, max_tokens=1500, temperature=0.2)
    pts = [p for p in (r.get("points") or []) if isinstance(p, dict)]
    to_edit = [p for p in pts if str(p.get("kind")) == "edit"]
    if not to_edit:
        return brief, {"points": pts, "applied": 0, "rejected": 0, "triaged_only": True}

    # Sweep only over what triage actually asked for, so an "already_done" or
    # "unresolved" point can never drag the brief into an edit.
    scoped = "\n\n".join(
        f"THE LISTENER ASKED: {p.get('feedback','')}\nWHY IT NEEDS A BRIEF EDIT: {p.get('reason','')}"
        for p in to_edit)
    after, meta = strat_locate_sweep_best3(brief, scoped)
    meta["points"] = pts + meta.get("points", [])
    return after, meta


def strat_triage_route(brief, feedback):
    """Triage decides, then the matching executor runs.

    The held-out case exposed the limit: every strategy scored 0/3 on a request
    to ADD a rule the brief lacked. Sweeping is built around removal — its
    success metric is "fewer lines mention the thing" — so an addition scores as
    no improvement and is discarded. Triage classified it correctly all three
    times; it was the executor that had no way to express the change.

    So triage now also says whether the change removes something or adds
    something, and each executor is scored on its own terms: removal wants the
    vocabulary gone, addition wants it present.
    """
    triage_user = f"""CURRENT BRIEF:
--- BEGIN ---
{brief}
--- END ---

WHAT THE BRIEF DOES NOT CONTROL:
{_not_in_the_brief()}

FEEDBACK:
{feedback}

Classify every point. Do NOT write edits; another step does that. For kind="edit",
also say whether settling it means taking something OUT of the brief that should not
be there ("remove"), or putting something IN that the brief is missing ("add").

Output JSON:
{{
  "points": [
    {{"feedback": "the point in a few words",
      "kind": "edit" | "unresolved" | "already_done" | "one_off",
      "change": "remove" | "add",
      "reason": "why"}}
  ]
}}"""
    r = llm_json(PRINCIPLES, triage_user, max_tokens=1500, temperature=0.2)
    pts = [p for p in (r.get("points") or []) if isinstance(p, dict)]
    edits = [p for p in pts if str(p.get("kind")) == "edit"]
    if not edits:
        return brief, {"points": pts, "applied": 0, "rejected": 0, "route": "none"}

    removals = [p for p in edits if str(p.get("change")) != "add"]
    additions = [p for p in edits if str(p.get("change")) == "add"]
    applied, route = 0, []

    if removals:
        scoped = "\n\n".join(f"THE LISTENER ASKED: {p.get('feedback','')}"
                              for p in removals)
        brief, m = strat_locate_sweep_best3(brief, scoped)
        applied += m.get("applied", 0)
        route.append("remove")

    for pt in additions:
        brief, n = _add_rule(brief, pt)
        applied += n
        route.append("add")

    return brief, {"points": pts, "applied": applied, "rejected": 0,
                   "route": "+".join(route) or "none"}


def _add_rule(brief, point, n=3):
    """Put a missing preference into the section where it belongs.

    Scored the opposite way from removal: the words the listener used must now
    be findable in the brief. Best of several samples, smallest change wins, and
    a sample that does not actually introduce the rule is discarded rather than
    applied on faith.
    """
    sections = sorted(_profile_sections(brief))
    want = str(point.get("feedback", ""))
    user = f"""THE BRIEF IS MISSING SOMETHING THE LISTENER ASKED FOR:
{want}
{point.get('reason','')}

CURRENT BRIEF, line numbered:
{_numbered(brief)}

SECTIONS: {", ".join(sections)}

Find the ONE line this belongs with and rewrite it so it also carries the listener's
new requirement. Integrate it into that line as one continuous instruction; do not
tack on a separate sentence that repeats what the line already says. Keep every
**bold** directive that line already has.

Output JSON: {{"line": <int>, "replace": "the full rewritten line"}}"""

    best, best_churn = None, None
    for _ in range(n):
        r = llm_json(PRINCIPLES, user, max_tokens=1200, temperature=0.3)
        after, applied, _ = _apply_edits(brief, [{**r, "kind": "edit"}])
        if not applied:
            continue
        kept, blocked = enforce(brief, after)
        if blocked or kept == brief:
            continue
        # the point of an addition is that the words are now there
        words = [w for w in re.findall(r"[A-Za-z]{5,}", want)]
        if words and not any(w.lower() in kept.lower() for w in words):
            continue
        churn = abs(len(kept) - len(brief))
        if best is None or churn < best_churn:
            best, best_churn = kept, churn
    return (best, 1) if best else (brief, 0)


STRATEGIES = {
    "line_edit": strat_line_edit,
    "inline_edit": strat_inline_edit,
    "locate_then_edit": strat_locate_then_edit,
    "locate_sweep": strat_locate_sweep,
    "locate_sweep_best3": strat_locate_sweep_best3,
    "triage_then_sweep": strat_triage_then_sweep,
    "triage_route": strat_triage_route,
    "whole_rewrite": strat_whole_rewrite,
    "section_rewrite": strat_section_rewrite,
}


# --------------------------------------------------------------------------
# Guards, applied identically to every strategy so the contract is what varies
# --------------------------------------------------------------------------

MAX_GROWTH = 300


def enforce(before, after):
    """Reject a candidate outright. Returns (brief_to_keep, reason_or_None)."""
    if after == before:
        return before, None
    ok, lost = _directives_kept(before, after)
    if not ok:
        return before, f"deletes directive **{lost[0][:50]}**"
    if _profile_sections(before) - _profile_sections(after):
        return before, "deletes a section"
    if len(after) > len(before) + MAX_GROWTH:
        return before, f"grows {len(after) - len(before)} chars"
    if len(after) < len(before) * 0.85:
        return before, f"shrinks to {len(after)/len(before)*100:.0f}%"
    return after, None


def run(strategy, case, guarded=True):
    brief = case["brief"]()
    t0 = time.time()
    try:
        raw_after, meta = STRATEGIES[strategy](brief, case["feedback"])
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}", "secs": time.time() - t0}
    blocked = None
    after = raw_after
    if guarded:
        after, blocked = enforce(brief, raw_after)
    res = {k: bool(fn(brief, after, meta)) for k, fn in case["checks"].items()}
    return {"checks": res, "blocked": blocked, "meta": meta, "after": after,
            "unguarded_would_have_broken": blocked is not None,
            "secs": time.time() - t0, "delta": len(raw_after) - len(brief)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--strategy", choices=sorted(STRATEGIES), action="append")
    ap.add_argument("--out", default="/tmp/digest_eval.json")
    ap.add_argument("--held-out", action="store_true",
                    help="run only the cases added after tuning")
    args = ap.parse_args()
    strategies = args.strategy or sorted(STRATEGIES)
    cases = HELD_OUT if args.held_out else CASES

    results = defaultdict(list)
    for strat in strategies:
        for case in cases:
            for rep in range(args.reps):
                r = run(strat, case)
                results[f"{strat}/{case['name']}"].append(r)
                mark = "ERR" if "error" in r else (
                    "PASS" if all(r["checks"].values()) else "FAIL")
                detail = "" if "error" in r else " " + "".join(
                    "." if v else "x" for v in r["checks"].values())
                print(f"  {strat:<16} {case['name']:<16} rep{rep+1} "
                      f"{mark}{detail}  {r['secs']:.0f}s"
                      + (f"  [guard: {r['blocked']}]" if r.get("blocked") else ""),
                      file=sys.stderr)

    print("\n" + "=" * 78)
    print(f"{'strategy/case':<34} {'runs all-pass':>14} {'per-check pass rate'}")
    print("=" * 78)
    summary = {}
    for key, runs in results.items():
        good = [r for r in runs if "error" not in r]
        allpass = sum(1 for r in good if all(r["checks"].values()))
        rates = {}
        if good:
            for k in good[0]["checks"]:
                rates[k] = sum(1 for r in good if r["checks"][k]) / len(good)
        guard_saves = sum(1 for r in good if r["unguarded_would_have_broken"])
        summary[key] = {"n": len(runs), "all_pass": allpass, "rates": rates,
                        "guard_saves": guard_saves,
                        "median_secs": statistics.median(
                            [r["secs"] for r in runs]) if runs else None}
        print(f"{key:<34} {allpass}/{len(runs):<12} "
              + (", ".join(f"{k} {v*100:.0f}%" for k, v in rates.items() if v < 1)
                 or "all checks passed"))
        if guard_saves:
            print(f"{'':34} guards blocked {guard_saves}/{len(good)} run(s)")
    pathlib.Path(args.out).write_text(json.dumps(
        {"summary": summary, "raw": results}, indent=1, default=str))
    print(f"\nfull results: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
