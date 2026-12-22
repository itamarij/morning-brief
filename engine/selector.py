"""Editorial selector (v3): picks a basket from REAL fetched candidates.

v2 asked the model to invent news from the profile alone, which produced
confident fabrications ("humidity ruins Apple Silicon NPUs", "MetalFX v2.2
kernel fusion", 70B models running on 18GB). v3 fetches real dated items
first and constrains the model to choosing among them by index.

The 'interesting' item used to be the one model-originated slot, on the theory
that lateral picks have no feed. That made it unverifiable — research went
looking for sources supporting a connection the model had just invented, found
none, and dropped it in 10 of 17 runs. It now binds to a separate archive pool
(older, high-signal HN posts) exactly like news and try bind to today's feeds.

That pool is kept strictly apart from today's candidates: news and 'worth trying'
must be current, and archive material in that list would put year-old claims on
air as if they were breaking. The slot stays inside CS — a cool project, a piece
of history, an unfamiliar corner of the field — just lighter than the news items.
"""
import re
import sys
from collections import Counter
from datetime import date, timedelta

from .config import PROFILE_PATH, COVERAGE_LOG, DOMAINS, episode_date
from .llm import llm_json
from .feeds import (
    gather_candidates, format_candidates, enrich_candidates, fetch_hn_archive,
)


SHORTLIST_SYSTEM = """You are triaging a morning's worth of real headlines for a personalized
audio brief. You will read a numbered candidate list and pick a SHORTLIST worth investigating
further — the full text of your shortlisted items will be fetched before the final decision.

Judge only from what you can see. Do not assume you know what an article says beyond its title;
if a headline is ambiguous but promising, shortlist it and let the fetch settle it.

Pick for: relevance to the listener's stated interests, substance (enough there for several
minutes of discussion), domain spread, and freshness."""


SELECTOR_SYSTEM = """You are the editorial curator of a personalized daily audio brief for one listener.

You will be given a numbered list of REAL, dated items fetched this morning from Hacker News, arXiv, GitHub, and news search. Your job is to choose which of them deserve airtime today, and to frame each one.

ABSOLUTE RULES:
- News and 'worth trying' picks MUST come from the numbered candidate list. Reference them by their number. You may not invent items, versions, package names, or releases. If you are tempted to write about something not in the list, you are wrong — pick from the list.
- Each candidate includes ACTUAL CONTENT fetched from its page. Your topic and angle must describe what that content actually says. Do NOT extrapolate from the headline into a subject the article isn't about — a post titled "Elevators" about disk scheduling is not a post about distributed locking.
- Do not embellish a candidate with details it does not contain. If the content says a repo exists, do not invent its benchmark numbers.
- If a candidate's content is missing or unhelpful, prefer a different candidate whose content you can actually read.
- The 'interesting thing' MUST also come from a numbered candidate — from the LATERAL ARCHIVE list, by its L-number. It is not written from your own knowledge. It stays inside computer science: a cool project, a piece of CS history, a corner of the field the listener would never otherwise look at, or a strong technical argument. Lighter than the news items and not career-critical, but still CS and still worth their time.

THE 'WORTH LOOKING INTO' SLOT — SOMETHING THEY COULD USE OR LEARN:
A tool to install, a technique, an emerging technology, an approach gaining ground.
It does NOT have to be runnable. An idea worth understanding qualifies, as long as it is
concrete enough to act on: they should finish the segment knowing what it is for, what it
replaces, and what they would do with it first.

This used to demand an install path, and the only feed that reliably produces those is
GitHub's trending list. In practice that meant this slot returned agent wrappers and AI
tooling every single time — a mascot generator, an LLM router, a lint config — while the
listener kept asking for a database, a profiler, something from a corner of the field
they have never touched. The constraint was the cause. Reach wider now.

Still not valid: a pure research result with nothing to do about it, or a product
announcement with no substance. If nothing today is genuinely worth their time here,
omit it rather than forcing one.

BIAS THIS SLOT TOWARD WIDENING THE MAP. The listener already builds local AI on Apple
Silicon; another MLX package teaches them almost nothing. A database, a profiler, a
networking tool, a debugger, a build system, something from a corner of the field they
have never touched — that is worth far more to them than one more inference runtime,
even if the inference runtime is more impressive. Reach for the unfamiliar corner.

EDITORIAL JUDGMENT:
- Pick what would most improve this listener's map of the field, not what is most exciting.
- Spread across domains. Do not stack every pick in one area.
- Prefer items with enough substance for several minutes of real discussion.
- Read the feedback log — it tells you what has and hasn't worked for this person.
- Choose with conviction and say why.

RELEVANCE TEST — apply this before picking anything:
Ask "could this listener use this, at their level, this month?" If the honest answer is
no, do not pick it however impressive the work is.

Specifically REJECT:
- Specialist research requiring graduate background they don't have. A correct paper they
  cannot follow is worse than no item — it is dead airtime.
- Anything that can only be explained by walking through a proof or a derivation. This is
  audio and they cannot see a diagram. Note the difference: TELLING them a surprising
  result exists and why it is beautiful is fine and wanted. MAKING them follow the maths
  is not.

Do NOT reject an item for being well known. The first segment is explicitly the
"don't let me be out of the loop" part: a major model release or a big company's
announcement is exactly what belongs there, provided it is real and it matters.

FAVOUR things that change what they do or how they see the field: tools they could
install, shifts in how software is built, how the industry hires and organises, ideas
that reframe something they already half-know.

Your topic text must describe THE CANDIDATE YOU CHOSE. Do not write a topic about
something a candidate merely mentions in passing — if a listicle references an
interesting paper, the paper is not your item; the listicle is."""


# Reject only clear mismatches; flag borderline ones for observation.
MIN_TOPIC_OVERLAP = 0.25
WEAK_TOPIC_OVERLAP = 0.40

_STOPWORDS = set("""the a an and or of for to in on with is are was were be been being this
that these those it its as at by from up out if then than so such very more most other some
any how what what why when where which who into over under about after before new using use
uses used can could will would should may might must not no do does did have has had""".split())


def _keywords(text: str, n: int = 6) -> list[str]:
    """The most *distinctive* words in a topic.

    Taking the first N words dilutes long descriptive topics with generic filler
    ("unifies", "single", "code"), which made real picks score as mismatches.
    Proper nouns, hyphenated terms and long words identify a subject; short
    common words do not.
    """
    words = re.findall(r"[A-Za-z][A-Za-z0-9\-\.]{2,}", text)
    seen, cands = set(), []
    for w in words:
        lw = w.lower()
        if lw in _STOPWORDS or lw in seen:
            continue
        seen.add(lw)
        distinct = (w[0].isupper() * 2) + ("-" in w or "." in w) + (len(w) >= 8)
        cands.append((distinct, len(w), lw))
    cands.sort(reverse=True)
    return [w for _, _, w in cands[:n]]


# --- Repeat suppression -------------------------------------------------
# Telling the model "do not repeat" in the prompt does not work. Measured over
# one week: TurboFieldfare aired 4 times and the same jfrog SQLite post 3 times,
# every one of them from the identical URL, while the coverage log sat in the
# prompt saying not to. Feeds legitimately re-offer a hot story for days, so an
# item that was the best pick yesterday stays the best pick forever unless
# something removes it. Enforce in code; the prompt is advisory.
COVERAGE_COOLDOWN_DAYS = 14   # a developing story may come back after this
TITLE_REPEAT_OVERLAP = 0.5    # fraction of a candidate's keywords seen in a past topic
TITLE_REPEAT_MIN_SHARED = 2   # ...and at least this many, so one common word can't trigger
MIN_SURVIVING_CANDIDATES = 20  # below this, fall back to URL-only filtering


def _normalize_url(u: str) -> str:
    """Comparable form of a URL: no scheme, no www, no query/fragment, no arXiv version."""
    if not u:
        return ""
    u = u.strip().lower()
    u = re.sub(r"^https?://", "", u)
    u = re.sub(r"^www\.", "", u)
    u = u.split("#")[0].split("?")[0].rstrip("/")
    # arxiv.org/abs/2607.28591v1 and ...v2 are the same paper
    u = re.sub(r"(arxiv\.org/abs/[\d.]+)v\d+$", r"\1", u)
    return u


def _norm_kw(word: str) -> str:
    """Fold a keyword so 'turbo-fieldfare' and 'TurboFieldfare' compare equal."""
    return re.sub(r"[^a-z0-9]", "", word.lower())


def _parse_coverage(within_days: int = COVERAGE_COOLDOWN_DAYS) -> tuple[set[str], list[set[str]]]:
    """Recent picks from the coverage log: (normalized URLs, keyword sets per topic)."""
    if not COVERAGE_LOG.exists():
        return set(), []
    cutoff = date.today() - timedelta(days=within_days)
    urls: set[str] = set()
    topic_kws: list[set[str]] = []
    for line in COVERAGE_LOG.read_text().splitlines():
        m = re.match(r"^(\d{4}-\d{2}-\d{2})\s+\[\w+\]\s+<[^>]*>:\s*(.+)$", line.strip())
        if not m:
            continue
        try:
            when = date.fromisoformat(m.group(1))
        except ValueError:
            continue
        if when < cutoff:
            continue
        rest = m.group(2).strip()
        # Topics themselves contain " — ", so take the URL as the final field only
        # when it actually looks like one.
        head, sep, tail = rest.rpartition(" — ")
        if sep and re.match(r"^https?://\S+$", tail):
            topic, url = head.strip(), tail
        else:
            topic, url = rest, ""
        if url:
            urls.add(_normalize_url(url))
        # Take *all* distinctive words from the logged topic, not a top-8 sample.
        # Logged topics are long prose sentences while candidate titles are short;
        # sampling both at 8 compared two non-overlapping slices and matched
        # nothing. Overlap is scored against the candidate's keyword count, so a
        # wider past-topic set only improves recall.
        kws = {_norm_kw(k) for k in _keywords(topic, n=60)}
        topic_kws.append({k for k in kws if k})
    return urls, topic_kws


def _covered_reason(cand: dict, urls: set[str], topic_kws: list[set[str]]) -> str | None:
    """Why this candidate is a repeat, or None if it's fresh."""
    u = _normalize_url(cand.get("url", ""))
    if u and u in urls:
        return "same URL as a recent pick"
    kws = {_norm_kw(k) for k in _keywords(cand.get("title", ""), n=8)}
    kws = {k for k in kws if k}
    if not kws:
        return None
    for prev in topic_kws:
        shared = kws & prev
        if len(shared) >= TITLE_REPEAT_MIN_SHARED and len(shared) / len(kws) >= TITLE_REPEAT_OVERLAP:
            return f"topic overlaps a recent pick ({', '.join(sorted(shared)[:3])})"
    return None


def drop_recently_covered(candidates: list[dict]) -> list[dict]:
    """Remove candidates already aired inside the cooldown window.

    Runs before the shortlist so repeats never reach the model at all — asking it
    to cross-reference 40 log lines against 70 candidates by eye is what failed.
    """
    urls, topic_kws = _parse_coverage()
    if not urls and not topic_kws:
        return candidates

    kept, dropped = [], []
    for c in candidates:
        reason = _covered_reason(c, urls, topic_kws)
        (dropped.append((c, reason)) if reason else kept.append(c))

    # A filter that empties the candidate pool kills the pipeline. If title
    # matching is over-firing, fall back to URL-only rather than starving.
    if len(kept) < MIN_SURVIVING_CANDIDATES:
        print(f"[selector] repeat filter left only {len(kept)} candidates — "
              f"relaxing to URL-only", file=sys.stderr)
        kept = [c for c in candidates if _normalize_url(c.get("url", "")) not in urls]
        dropped = [(c, "same URL as a recent pick") for c in candidates if c not in kept]

    for c, reason in dropped:
        print(f"[selector] skipping covered: {c.get('title','')[:60]} — {reason}",
              file=sys.stderr)
    if dropped:
        print(f"[selector] {len(dropped)} candidate(s) dropped as recently covered, "
              f"{len(kept)} remain", file=sys.stderr)
    return kept


def _topic_matches_candidate(topic: str, cand: dict) -> float:
    """How well the written topic actually describes the chosen candidate. 0..1

    Guards a real failure: the model picked an OpenAI blog listicle but wrote a
    topic describing a quantum-computing paper the listicle merely mentioned in
    passing. The bound "source" then didn't document the topic at all.

    Title is weighted heaviest — body text mentioning a term in passing is
    exactly the trap, whereas a title is what the page is *about*.
    """
    kws = _keywords(topic)
    if not kws:
        return 0.0

    title = cand.get("title", "").lower()
    body = " ".join([cand.get("summary", ""), cand.get("content", "")]).lower()
    if not title.strip() and not body.strip():
        return 1.0  # nothing to check against; don't penalise

    title_hits = sum(1 for k in kws if k in title) / len(kws)
    body_hits = sum(1 for k in kws if k in body) / len(kws) if body.strip() else 0.0
    return 0.6 * title_hits + 0.4 * body_hits


def _load_recent_coverage(n: int = 40) -> str:
    if not COVERAGE_LOG.exists():
        return "(no prior episodes)"
    text = COVERAGE_LOG.read_text().strip()
    if not text:
        return "(no prior episodes)"
    return "\n".join(text.split("\n")[-n:])


def _load_recent_feedback(n: int = 6) -> str:
    """Feedback that still needs to reach a prompt.

    Was the last 30 LINES of the log. Entries run about a dozen lines, so the
    third one silently evicted the first, and the cut landed mid-entry — the
    model received half a block with no indication anything was missing. This
    counts entries instead, and skips anything the digest has already folded
    into the brief, since the brief now says it and repeating it here is how a
    settled complaint ends up arguing with the document that absorbed it.
    """
    from .digest import recent_feedback_text
    return recent_feedback_text(max_entries=n)


def _recent_domain_counts(n_lines: int = 24) -> Counter:
    """Count domains used in recent episodes so we can push for rotation."""
    counts = Counter()
    if not COVERAGE_LOG.exists():
        return counts
    for line in COVERAGE_LOG.read_text().strip().split("\n")[-n_lines:]:
        for d in DOMAINS:
            if f"<{d}>" in line:
                counts[d] += 1
    return counts


def _rotation_note() -> str:
    counts = _recent_domain_counts()
    if not counts:
        return "No domain history yet — spread today's picks across different areas."
    over = [d for d, c in counts.most_common(2) if c >= 2]
    under = [d for d in DOMAINS if counts.get(d, 0) == 0]
    parts = [f"Recent domain usage: {dict(counts)}."]
    if over:
        parts.append(f"OVER-USED lately, avoid unless genuinely major: {', '.join(over)}.")
    if under:
        parts.append(f"NOT COVERED recently, strongly prefer: {', '.join(under)}.")
    return " ".join(parts)


def pick_basket(n_news: int = 3, include_try: bool = True, include_interesting: bool = True) -> dict:
    """Pick today's basket from real fetched candidates."""
    profile = PROFILE_PATH.read_text()
    coverage = _load_recent_coverage()
    feedback = _load_recent_feedback()
    rotation = _rotation_note()

    all_candidates = gather_candidates()
    if not all_candidates:
        raise RuntimeError("No candidates fetched — check network / feeds.py")

    all_candidates = drop_recently_covered(all_candidates)
    if not all_candidates:
        raise RuntimeError("Every candidate was recently covered — nothing fresh to pick from")

    # --- Stage 1: shortlist from headlines -------------------------------
    n_slots = n_news + (1 if include_try else 0)
    n_short = max(6, min(12, n_slots * 4))
    short_prompt = f"""LISTENER PROFILE (abridged)
{profile[:2500]}

DOMAIN ROTATION GUIDANCE
{rotation}

CANDIDATES
{format_candidates(all_candidates)}

Shortlist the {n_short} most promising candidate numbers for today's episode.
Spread them across domains. Output JSON: {{"shortlist": [<int>, ...]}}"""

    try:
        picked_nums = llm_json(SHORTLIST_SYSTEM, short_prompt, max_tokens=400, temperature=0.6)
        idxs = [int(n) - 1 for n in picked_nums.get("shortlist", []) if str(n).strip().lstrip("-").isdigit()]
        idxs = [i for i in idxs if 0 <= i < len(all_candidates)][:n_short]
    except Exception as e:
        print(f"[selector] shortlist failed ({e}); falling back to head of list", file=sys.stderr)
        idxs = []
    if len(idxs) < n_slots + 2:
        idxs = list(dict.fromkeys(idxs + list(range(min(n_short, len(all_candidates))))))[:n_short]

    shortlisted = [all_candidates[i] for i in idxs]
    print(f"[selector] shortlisted {len(shortlisted)} candidates", file=sys.stderr)

    # --- Stage 2: fetch real content, then pick ---------------------------
    candidates = enrich_candidates(shortlisted)
    candidate_block = format_candidates(candidates, with_content=True)

    # --- Lateral pool: the 'interesting' slot only ------------------------
    # Kept strictly separate from today's candidates. News and 'worth trying'
    # must be current; archive material in that list would put year-old claims
    # on air as if they were today's. Nothing below is offered for those slots.
    lateral: list[dict] = []
    lateral_block = ""
    if include_interesting:
        try:
            # Show more of the pool than a news shortlist would. The slot wants
            # material that is lighter than the news but still CS — a project, a
            # piece of history, an unfamiliar corner — and a small sample of the
            # archive is often all news-shaped retrospectives with nothing that
            # fits.
            pool = drop_recently_covered(fetch_hn_archive(limit=40))
            lateral = enrich_candidates(pool[:12])
        except Exception as e:
            print(f"[selector] lateral pool failed ({e}); "
                  f"interesting slot will be skipped", file=sys.stderr)
            lateral = []
        if lateral:
            lateral_block = format_candidates(lateral, with_content=True, prefix="L")
        else:
            include_interesting = False

    news_slots = ",\n    ".join(
        '{"candidate_number": <int>, "topic": "...", "angle": "...", '
        '"why_now": "...", "domain": "<one of: ' + "|".join(DOMAINS) + '>"}'
        for _ in range(n_news)
    )
    parts = [f'  "news": [\n    {news_slots}\n  ]']
    if include_try:
        parts.append(
            '  "try": {"candidate_number": <int>, "topic": "...", "angle": "...", '
            '"why": "...", "domain": "<domain>", '
            '"first_step": "the concrete first thing they would do with it — a command '
            'if there is one, otherwise what to read or try first"}'
        )
    if include_interesting:
        parts.append(
            '  "interesting": {"candidate_number": "<the L-number, e.g. \\"L3\\">", '
            '"topic": "what the archive piece is actually about", '
            '"angle": "why this is worth their attention — what it reframes, '
            'what is surprising or admirable about it", '
            '"why": "what corner of computing this opens up for them", '
            '"domain": "<one of: ' + "|".join(DOMAINS) + '>"}'
        )
    parts.append('  "rationale": "one-sentence editorial thread for today"')
    shape = "{\n" + ",\n".join(parts) + "\n}"

    wanted = [f"{n_news} news item(s) chosen from TODAY'S candidates"]
    if include_try:
        wanted.append("1 worth-trying item chosen from TODAY'S candidates")
    if include_interesting:
        wanted.append("1 interesting-thing item chosen from the LATERAL ARCHIVE list")

    lateral_section = ""
    if include_interesting:
        lateral_section = f"""
LATERAL ARCHIVE — for the 'interesting thing' slot ONLY
================
These are older, highly-rated pieces: essays, deep dives, retrospectives, oddities.
They are NOT today's news and must NEVER be used for a news or worth-trying pick.
Because they are old, do not present anything here as current or breaking.

WHAT THIS SLOT IS FOR — the listener calls it the part they would most hate to lose.
It does NOT have to be about computers. A piece of maths with a surprising result, an
idea from information theory or physics, a strange project, a piece of computing history,
an argument that reframes something they half-understood.

It must stay ADJACENT: formal, technical, idea-driven. Maths, theory, engineering, the
history of how we got here. NOT music, sport, nature or human interest — an earlier
version wandered there and it was wrong. The test is whether it would make a curious
technical person want to go and read about it.

Pick the thing that makes them excited about some corner of computing:
  - A COOL PROJECT someone is building — ambitious, strange or beautiful. A homemade
    CPU, a wild compiler, a demoscene trick, software that shouldn't work but does.
  - CS HISTORY — how we got here. Why a design won, what the dead ends were, the
    famous arguments, systems ahead of their time, why a standard looks like that.
  - A CORNER OF THE FIELD THEY'D NEVER OTHERWISE LOOK AT — graphics, formal methods,
    compilers, embedded, databases, security research. The piece that would make them
    want to take that course.
  - A GOOD TECHNICAL ARGUMENT — opinionated, by someone who knows the field cold, the
    kind that reframes something they half-understood.

THE TEST: does this make them want to go read more about a part of computing they
weren't thinking about this morning? If yes, it belongs here.

Do NOT pick: another item shaped like today's news, a product announcement, or a
forced metaphor. It should feel clearly different from the headlines, and it should
still leave them knowing something they did not know.

Your "topic" must describe what the piece is actually about. Your "angle" is your own
reading of it — why it's worth their attention, what it reframes, what's surprising
about it. Keep those two separate.
{lateral_block}
"""

    user_prompt = f"""LISTENER PROFILE
================
{profile}

TODAY'S REAL CANDIDATES (fetched {date.today().isoformat()})
================
{candidate_block}
{lateral_section}
RECENT EPISODES COVERED (do not repeat; may build on)
================
{coverage}

DOMAIN ROTATION GUIDANCE
================
{rotation}

RECENT LISTENER FEEDBACK
================
{feedback}

TASK
================
Pick: {'; '.join(wanted)}.

For each news and try pick, set "candidate_number" to the [N] of the item you chose
from TODAY'S candidate list. For the interesting item, set "candidate_number" to the
[LN] of the item you chose from the LATERAL ARCHIVE list. Never mix the two lists.
Your "topic" should describe the REAL item — do not rename it into something it isn't.

Output JSON in exactly this shape:
{shape}"""

    # The prompt now carries a second candidate list, so the response is longer
    # than it used to be; too tight a ceiling truncates it mid-object.
    result = llm_json(SELECTOR_SYSTEM, user_prompt, max_tokens=4000, temperature=0.7)

    # A truncated-then-repaired response can come back missing whole slots. That
    # used to pass silently and produce a one-item basket, which is indistinguishable
    # downstream from "the selector chose not to fill the slot" — and is a large part
    # of how episodes ended up thin.
    missing = [name for name, wanted in
               (("news", True), ("try", include_try), ("interesting", include_interesting))
               if wanted and not result.get(name)]
    if missing:
        print(f"[selector] WARNING: response is missing requested slot(s): "
              f"{', '.join(missing)} — the episode will be short by that many items",
              file=sys.stderr)

    # --- Bind picks back to real candidates, drop anything unbindable ---
    def _bind(item: dict, pool: list[dict] | None = None,
              expect_lateral: bool = False) -> dict | None:
        pool = candidates if pool is None else pool
        raw = str(item.get("candidate_number", "")).strip()
        is_lateral = raw.upper().startswith("L")
        # The two pools have separate index spaces. A news pick citing "L3", or an
        # interesting pick citing a plain number, means the model crossed the lists —
        # which is exactly how stale archive material would reach a news slot.
        if is_lateral != expect_lateral:
            print(f"[selector] dropping pick — candidate {raw!r} is from the wrong "
                  f"list: {item.get('topic','')[:60]}", file=sys.stderr)
            return None
        try:
            idx = int(raw.upper().lstrip("L")) - 1
        except (TypeError, ValueError):
            print(f"[selector] dropping pick with no candidate number: {item.get('topic')}", file=sys.stderr)
            return None
        if not (0 <= idx < len(pool)):
            print(f"[selector] dropping pick with out-of-range number {raw}: {item.get('topic')}", file=sys.stderr)
            return None
        c = pool[idx]

        # Only reject when the topic clearly describes something other than the
        # chosen candidate. This threshold is deliberately permissive: an overly
        # strict version rejected every legitimate pick and killed the pipeline.
        overlap = _topic_matches_candidate(item.get("topic", ""), c)
        if overlap < MIN_TOPIC_OVERLAP:
            print(f"[selector] dropping pick — topic doesn't describe candidate [{raw}] "
                  f"(overlap {overlap*100:.0f}%)", file=sys.stderr)
            print(f"[selector]   topic:     {item.get('topic','')[:90]}", file=sys.stderr)
            print(f"[selector]   candidate: {c['title'][:90]}", file=sys.stderr)
            return None
        if overlap < WEAK_TOPIC_OVERLAP:
            print(f"[selector] note: weak topic/source overlap {overlap*100:.0f}% "
                  f"for [{raw}] {c['title'][:60]}", file=sys.stderr)

        item["source_url"] = c["url"]
        item["source_title"] = c["title"]
        item["source_name"] = c["source"]
        item["source_date"] = c.get("date", "")
        item["topic_source_overlap"] = round(overlap, 2)
        return item

    def _clean_domain(item: dict) -> dict:
        """Keep domain tags inside the known vocabulary so rotation counting works."""
        d = str(item.get("domain", "")).strip().lower().replace(" ", "-").replace("_", "-")
        if d not in DOMAINS:
            match = next((k for k in DOMAINS if k in d or d in k), None)
            if match:
                d = match
            else:
                print(f"[selector] unknown domain {item.get('domain')!r} -> 'other'", file=sys.stderr)
                d = "other"
        item["domain"] = d
        return item

    # One candidate must not fill two slots — an episode that covers the same
    # project as both "news" and "worth trying" wastes a segment.
    # Keyed by the raw label so the two pools stay in separate namespaces —
    # today's "[3]" and the archive's "[L3]" are different items.
    used_numbers: set[str] = set()

    def _claim(item: dict) -> bool:
        n = str(item.get("candidate_number", "")).strip().upper()
        if not n:
            return True
        if n in used_numbers:
            print(f"[selector] dropping duplicate use of candidate [{n}]: "
                  f"{item.get('topic','')[:70]}", file=sys.stderr)
            return False
        used_numbers.add(n)
        return True

    bound_news = []
    for item in (result.get("news") or [])[:n_news]:
        b = _bind(item)
        if b and _claim(b):
            bound_news.append(_clean_domain(b))
    result["news"] = bound_news

    if include_try and result.get("try"):
        bound = _bind(result["try"])
        if bound and _claim(bound):
            result["try"] = _clean_domain(bound)
        else:
            result.pop("try", None)
    else:
        result.pop("try", None)

    # The interesting item now binds to a real archive document, exactly like news
    # and try. It used to be model-originated, which made it unverifiable: research
    # went looking for sources supporting a connection the model had just invented,
    # found none, and dropped it in 10 of 17 runs. Grounding it in a fetched piece
    # turns "is this synthesis true?" (undecidable) into "does this document say
    # what the topic claims?" (the check that already works everywhere else).
    if not include_interesting:
        result.pop("interesting", None)
    elif result.get("interesting"):
        bound = _bind(result["interesting"], pool=lateral, expect_lateral=True)
        if bound and _claim(bound):
            result["interesting"] = _clean_domain(bound)
        else:
            result.pop("interesting", None)
    else:
        result.pop("interesting", None)

    if not result["news"] and not result.get("try") and not result.get("interesting"):
        raise RuntimeError("Selector produced no bindable picks")

    # --- Report ---
    print(f"[selector] rationale: {result.get('rationale', '')}", file=sys.stderr)
    for i, n in enumerate(result["news"], 1):
        print(f"[selector] news {i} <{n.get('domain','?')}>: {n.get('topic','')}", file=sys.stderr)
        print(f"[selector]        source: {n.get('source_url','')}", file=sys.stderr)
    if result.get("try"):
        t = result["try"]
        print(f"[selector] try <{t.get('domain','?')}>: {t.get('topic','')}", file=sys.stderr)
        print(f"[selector]        source: {t.get('source_url','')}", file=sys.stderr)
    if result.get("interesting"):
        it = result["interesting"]
        print(f"[selector] interesting <{it.get('domain','?')}>: {it.get('topic','')}", file=sys.stderr)
        print(f"[selector]        source: {it.get('source_url','')} "
              f"({it.get('source_date','?')})", file=sys.stderr)
        print(f"[selector]        angle: {it.get('angle','')}", file=sys.stderr)

    return result


def log_covered(basket: dict):
    """Append picked items to coverage_log.md, tagged with domain for rotation."""
    today = episode_date().isoformat()
    lines = []
    for n in basket.get("news", []):
        lines.append(f"{today} [news] <{n.get('domain','?')}>: {n.get('topic','')} — {n.get('source_url','')}")
    if basket.get("try"):
        t = basket["try"]
        lines.append(f"{today} [try] <{t.get('domain','?')}>: {t.get('topic','')} — {t.get('source_url','')}")
    if basket.get("interesting"):
        i = basket["interesting"]
        # Now carries a source URL, so the repeat filter can see it. Without one,
        # the same lateral pick came back four times in two days.
        lines.append(f"{today} [interesting] <{i.get('domain','?')}>: "
                     f"{i.get('topic','')} — {i.get('source_url','')}")
    if lines:
        with open(COVERAGE_LOG, "a") as f:
            f.write("\n".join(lines) + "\n")


def basket_title(basket: dict) -> str:
    news = basket.get("news", [])
    if news:
        return news[0].get("topic", "episode")
    if basket.get("try"):
        return basket["try"].get("topic", "episode")
    if basket.get("interesting"):
        return basket["interesting"].get("topic", "episode")
    return "episode"
