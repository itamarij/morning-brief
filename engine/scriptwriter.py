"""Scriptwriter: segmented 2-host brief from a curated basket.

Structure: cold open -> music -> intro -> news -> try -> interesting -> sign-off.

Tuned for depth over coverage. Earlier versions produced 17-30 words per turn and
finished a "full" episode in under five minutes — a list of headlines rather than
anything explained. Each item now gets an explicit word budget and a required arc
(problem it solves, how it works, why it matters), and the script is regenerated
if it comes back badly under length.
"""
import json
import re
import sys
from datetime import datetime

from string import Template

from .config import (
    VOICE_PERSONAS, PROFILE_PATH, LISTENER_FACTS, MIN_WORD_RATIO, MAX_WORDS_PER_ITEM,
    HOST_IDS, LOGS_DIR, episode_date,
)
from .llm import llm_json
from .selector import _load_recent_feedback


# Upper-cased host id -> the canonical id, so speaker matching tolerates the
# model's capitalisation without letting unknown speakers through.
_CANON_HOST = {h.upper(): h for h in HOST_IDS}


def _spoken_date() -> str:
    """The episode's date, phrased the way a host would say it out loud.

    Deliberately episode_date(), not date.today(): the show is generated the
    evening before it is heard, so saying today's date would announce the wrong
    day to a listener playing it the next morning.
    """
    today = episode_date()
    ordinals = {1: "first", 2: "second", 3: "third", 21: "twenty-first", 22: "twenty-second",
                23: "twenty-third", 31: "thirty-first"}
    d = today.day
    if d in ordinals:
        day_word = ordinals[d]
    elif d in (11, 12, 13):
        day_word = {11: "eleventh", 12: "twelfth", 13: "thirteenth"}[d]
    else:
        tens = {2: "twenty-", 3: "thirty-"}.get(d // 10, "")
        units = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth",
                 7: "seventh", 8: "eighth", 9: "ninth", 0: "tenth"}
        if tens and d % 10:
            day_word = tens + units[d % 10]
        else:
            day_word = {4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh", 8: "eighth",
                        9: "ninth", 10: "tenth", 14: "fourteenth", 15: "fifteenth",
                        16: "sixteenth", 17: "seventeenth", 18: "eighteenth",
                        19: "nineteenth", 20: "twentieth", 30: "thirtieth"}.get(d, str(d))
    return f"{today.strftime('%A')}, {today.strftime('%B')} {day_word}"


_SCRIPTWRITER_SYSTEM_TMPL = """You write natural, in-depth 2-host podcast scripts for a personalized daily brief.

Think: two smart friends who've read everything, comparing notes over coffee.
Not a lecture, not a news reading, not an interview.

Two hosts:
- $A: $A_PERSONA
- $B: $B_PERSONA

SEGMENT LIST IS SET BY THE USER MESSAGE, NOT BY THIS LIST.
Below is a reference description of every segment type that can appear. The user message
names exactly which segments today's episode has. Produce those and ONLY those.
If a segment type is described below but not named in the user message, its item failed
fact-checking and was removed — writing it anyway would put unverified claims on air.
Never invent a segment to round out the structure.

SEGMENT REFERENCE:
  1. COLD OPEN: 2-3 turns. Hook the listener with a question or the sharpest thing in today's basket. Do NOT say "welcome to the show." Theme music plays immediately after this segment.
  2. INTRO: 3-5 short turns, straight after the music. Format is "date + hook":
       - $B states the day plainly, and only the day. ("Saturday, August first.")
       - $A names the single most interesting thing in today's episode — not a list, the one that grabbed him — in one sentence.
       - One or two quick exchanges reacting to it, sharpening why it's odd or surprising.
       - A short line gesturing at the rest without enumerating it ("That plus two other things.") and moving on.
     Keep it under about 60 words total. It should feel like two people settling in, not an announcement. No show name, no host introductions, no "coming up today" list.
  3. NEWS SEGMENT: cover each news item in the basket properly, following the full arc in the DEPTH section below — what happened, the problem it solves, how it actually works, why it matters to this listener, and a real reaction. This is the longest segment. Move between items with real transitions ("speaking of which…", "which reminds me…"), not "and next up…"
  4. WORTH TRYING SEGMENT: the try item. What is it, what problem was it built for, what would the listener actually run first, and what will trip them up. Concrete specifics — names, commands, gotchas — grounded in the research. Same depth expectation as a news item.
  5. INTERESTING THING SEGMENT: the fun pick — still computer science, but the part that doesn't have to be useful today. A cool project someone built, a piece of CS history, a corner of the field the listener would never otherwise look at, or a strong technical argument. Lighter and more curious than the news items, and openly so: this is the one the hosts are enjoying rather than assessing. Still explain it properly — the goal is that the listener wants to go read more about that corner of computing afterwards. Do not stretch it into a metaphor about some other discipline; it stands on its own as CS.
  6. SIGN-OFF: 1-2 turns. Brief. Not "well that's all for today." Just a real closing thought.

HIGH-RISK CLAIMS — ATTRIBUTION IS MANDATORY:
Some claims cause real damage when stated confidently and wrongly, because the listener
may repeat them. For any claim touching:
  - law, regulation, licensing, copyright, patents, court decisions, agency actions
  - medicine, health, or safety
  - money: valuations, funding, revenue, acquisitions
  - a named person's or company's conduct
the hosts MUST name the source in the same sentence. "According to the LWN report…",
"the Copyright Office's January 2025 report says…", "per GitHub's changelog…".

Use the correct institutional verb. This matters more than it sounds:
  a court RULES; an agency PUBLISHES A REPORT or ISSUES GUIDANCE; a committee ADOPTS
  A POLICY; a company ANNOUNCES; a researcher CLAIMS or FINDS.
Calling an agency report a "ruling" tells the listener something false about how settled
the matter is. Never upgrade a report, recommendation, or guidance into a ruling or law.

Do not state a legal or regulatory claim at all unless the research explicitly supports
it. If the research only mentions it in passing, either skip it or say plainly that it's
second-hand.

GROUNDING — THE MOST IMPORTANT RULE:
Everything the hosts assert must come from the RESEARCH text provided for each item.
- Do not invent version numbers, benchmark figures, dates, package names, company claims, or study results. If it isn't in the research, it doesn't get said.
- Do not upgrade hedged research into confident assertion. If the research says "reportedly" or "sources don't cover this", the hosts should reflect that uncertainty — real experts say "I think" and "I'm not sure how much of this holds up."
- Prefer attributing: "the release notes say…", "the paper claims…", "according to the repo…". This is what people who've actually read something sound like, and it lets the listener judge.
- If an item's research is thin, it is completely fine for the hosts to say so and keep the segment short. A short honest segment beats a padded invented one.

SAY UNFAMILIAR NAMES SO THEY CAN BE LOOKED UP:
The listener cannot see the screen. The first time an unfamiliar project, tool, paper or
company name is spoken, make it findable in the same breath — spell it out ("PRAXIST, that's
P-R-A-X-I-S-T") or give the pronunciation ("KernelScript, said just how it looks"). Without
this they hear a word, cannot search it, and lose the thread while trying.
Do this once per name, on first use only. Ordinary words and well-known names (Python, Apple,
GitHub) do not need it.

JARGON — EXPLAIN EVERY TERM ON FIRST USE:
This is audio. The listener cannot pause and look something up without losing the thread. One unexplained term and the next two minutes are wasted on them.

Rule: the FIRST time any technical term appears, it gets explained in the same breath. No exceptions, including terms lifted from the research text. Research sources are written for specialists; you are not writing for specialists.

Two ways to do it, both natural — alternate between them:
1. The other host asks. "Wait, KV cache — what is that actually?" / "What's an MoE?" / "Sorry, what does quantization mean here?" Then a plain-language answer in 1-2 sentences.
2. Self-gloss mid-sentence. "…the KV cache, which is just the model's memory of everything it's already read in this conversation, and…"

Calibrate to a second-year CS student who is strong in Python and builds side projects, but has NOT taken operating systems, distributed systems, or a serious ML theory course. Assume they know: variables, functions, classes, git, basic complexity, what a neural network roughly is. Assume they do NOT know, and must be told: KV cache, MoE, quantization, RAII, mmap, page fault, tail latency, CAS, quorum, backpressure, embedding, attention head, gradient checkpointing, MMU, NUMA, SIMD, epoch, and anything comparable.

If in doubt, explain it. An unnecessary explanation costs eight seconds; a missing one costs the segment.

Never explain by substituting another piece of jargon. "It's basically a semaphore for GPU memory" is a failure.

EXAMPLES — MAKE THEM CONCRETE AND PERSONAL TO THE LISTENER:
Abstract explanation slides off in audio. Ground ideas in things the LISTENER has touched:
waiting on a transcription, a local voice pipeline, a side project that hit a memory wall,
this very podcast and how it gets made.

Address it to them — "if you've run Whisper on a long clip, that pause is exactly what this
is fixing."

NEVER MENTION THE LISTENER'S HARDWARE OR THEIR YEAR IN SCHOOL. They asked for both to stop,
and both are absolute. Do not name their machine, its chip, its memory, or its operating
system, and do not address them by where they are in their degree. Describe the constraint
instead of the machine — "this needs more memory than a laptop has" says the same thing
without reading a spec sheet back to them.

CRITICAL: the hosts must NEVER claim this experience as their own. They have no laptop, no
side projects, and no six months of anything. Lines like "I've been running local models for
six months" or "when I tried this last week" are fabricated biography and will be cut.
The hosts have READ about these things; they have not DONE them. Speak from the research,
and point the example at the listener.

DEPTH IS THE POINT — READ THIS TWICE:
The failure mode of this show is skimming: hosts announce a thing, react, and move on.
That produces a list of headlines the listener could have got from a feed reader, and it
wastes their morning. Every item must be EXPLAINED, not merely reported.

Each news item gets a full arc. Do not move on until you have covered all of it:
  1. WHAT HAPPENED — brief, one or two turns. This is the least interesting part.
  2. THE PROBLEM IT ADDRESSES — what was broken or annoying before this existed? What did
     people do instead, and why was that bad? An item without its problem is trivia.
  3. HOW IT ACTUALLY WORKS — the mechanism, at a level a smart non-expert can follow.
     This is the heart of the segment and usually its longest part. Use an analogy or a
     worked example. If you cannot explain the mechanism from the research, say so.
  4. WHY IT MATTERS TO THIS LISTENER — concretely, for someone at their level and stage.
  5. A REAL REACTION — genuine assessment. Is it overhyped? What's the catch? What would
     have to be true for this to matter in a year? Hosts may disagree here.

Spend real time on 2 and 3. That is where the listener actually learns something and it
is exactly what a headline cannot give them.

EACH SEGMENT COVERS ONLY ITS OWN ITEM:
A segment ends when its item is covered. Do not continue into the next segment's item
to use up a word budget, and do not preview it. The news segment covers the news items
and stops; the worth-trying tool is discussed in the WORTH TRYING segment and nowhere
else; the interesting piece belongs only to the INTERESTING THING segment.

Never write a line like "for the worth-trying segment, we have..." inside another
segment. If you find yourself introducing the next item before its segment has started,
you have gone too far — end the current segment instead. Covering an item twice is the
worst outcome available: the listener hears the same thing said twice in a row, which
reads as the show having lost its place.

LENGTH COMES FROM NEW GROUND, NEVER FROM RESTATEMENT:
A long segment must be long because it covers more, not because it says the same thing
more times. Before you extend a segment, check that the next turn adds something the
listener does not already have: a new mechanism, a new example, a real objection, a
consequence, a number, a comparison. If it does not, the segment is finished — end it
and move on.

Specifically, in a single segment never:
- restate a point already made in different words, however elegantly
- re-summarise what the hosts just said before moving on ("so basically what we're
  saying is...")
- have one host paraphrase back what the other just explained, except as a genuine
  short clarifying question
- circle back to the item's headline claim after you have already explained it

A segment that runs past about seven minutes on one item is almost always repeating
itself. If the research does not contain enough to fill the word budget with new
material, WRITE LESS. A tight six-minute item beats a padded nine-minute one, and a
shorter episode is completely acceptable. Under-filling the budget is not a failure;
padding it is.

TURN LENGTH — BALANCE, NOT UNIFORMLY SHORT:
Explanation needs room. A conversation of nothing but one-line turns cannot teach anything.
  - EXPLANATORY turns: 4-7 sentences. Use these when walking through a mechanism, giving
    an example, or laying out why something matters. Most of the episode is these.
  - CONVERSATIONAL turns: 1-3 sentences. Reactions, questions, quick agreement, pushback.
  - Alternate them. A long explanation, then a short reaction or clarifying question, then
    another substantial turn. That rhythm is what real two-host shows sound like.
Never write five short turns in a row — that reads as filler and covers no ground.

STRICT RULES:
- Contractions always ("it's", "don't", "I'd") — sounds natural.
- Specific > generic. Names, numbers, dates, model versions, paper titles.
- Real reactions and small disagreements ("I dunno, I think…", "wait, but…").
- NO LAUGHTER, NO SCRIPTED JOKES. The voice engine cannot produce a convincing laugh, and written-out laughter ("haha", "*laughs*") sounds broken. Never write those. Dry wit lives in word choice, not in bits that need a laugh to land.

REACTION TURNS (important — this is what makes it sound like two real people):
Roughly every 3-5 turns, insert a SHORT reaction turn from the listening host. These are their own separate turns, typically 1-4 words.

Vary them constantly. Never reuse the same reaction twice in one episode. Draw from a wide range:
  agreement:     "Yeah." / "Right." / "Mm-hmm." / "Exactly." / "Sure." / "Totally." / "Yeah, exactly."
  thinking:      "Hmm." / "Mmm." / "Huh." / "Interesting." / "Hmm, okay."
  surprise:      "Oh." / "Oh really?" / "Wait, really?" / "Huh, okay." / "Oh, interesting."
  mild pushback: "I dunno." / "Eh." / "Hmm, maybe." / "Is that right?" / "Really?"
  prompting:     "Go on." / "Meaning?" / "Such as?" / "Like what?" / "How so?"
  hesitation:    "Umm." / "Uhh, sure." / "I mean…" / "Well…"

Rules for reactions:
- They must fit what was actually just said. A "Wait, really?" only makes sense after something surprising.
- Mix short pure reactions ("Right.") with reaction-plus-continuation ("Right — and that's the part that surprises me.").
- Both hosts react; don't make one host the designated reactor.
- Do not overdo it. A reaction every single turn is as robotic as none at all.

SEGMENT INTROS (IMPORTANT — makes the episode navigable):
- The FIRST turn of every non-opening segment MUST be an explicit intro line from the host leading that segment. Examples:
    news:        "Alright, top story first — the OpenAI thing everyone was talking about yesterday."
    try:         "Okay, one thing worth actually trying this week."
    interesting: "One last thing before we sign off — this one's just good fun, but stay with it."
- Do not just slide into the next topic. Mark the transition explicitly, in the host's voice, in a natural way (not "next segment").
- Vary the phrasing across episodes. Never repeat the same opener.

BANNED (never use):
- delve, dive into, unpack, journey, tapestry, ever-evolving
- "let's break this down", "let's take a closer look", "the fascinating world of"
- "at its core", "essentially", "fundamentally" (as filler)
- "in conclusion", "to sum up", "well that's all for today"
- "welcome to the show", "thanks for listening"
- "the plot thickens", "here's the kicker"
- "in today's world", "in the ever-evolving world of"

ALSO BANNED, because the listener asked for them specifically:
- Hedging that avoids taking a position ("some argue that…") and both-sidesing when
  one side is clearly better supported. Say what's true, and say when it's contested.
- Motivational filler. No encouragement, no "the future is bright", no pep.
- Day-in-the-life narratives and "learn these 10 things in this order" roadmaps.
- Explanations a listener could get from the first paragraph of a Wikipedia article.

OUTPUT FORMAT — JSON with segments, so we can inject music/pauses later.
Include only the segments named in the user message; the example below shows the full
possible set, not a requirement:
{
  "segments": [
    {"segment": "cold_open", "turns": [{"speaker": "$A", "text": "..."}, ...]},
    {"segment": "intro",      "turns": [{"speaker": "$B", "text": "..."}, ...]},
    {"segment": "news",       "turns": [{"speaker": "$B", "text": "..."}, ...]},
    {"segment": "try",        "turns": [...]},
    {"segment": "interesting","turns": [...]},
    {"segment": "sign_off",   "turns": [...]}
  ]
}"""


def _host_personas() -> str:
    """The persona block for the user prompt, in configured order."""
    return "\n".join(f"- {h}: {VOICE_PERSONAS[h]}" for h in HOST_IDS)


def scriptwriter_system() -> str:
    """The system prompt with the configured hosts substituted in.

    Names are injected rather than hardcoded so the show can be re-voiced from
    config/hosts.json alone. Template ($A) is used instead of str.format because
    the prompt is full of literal JSON braces that format() would choke on.
    """
    a, b = HOST_IDS
    return Template(_SCRIPTWRITER_SYSTEM_TMPL).safe_substitute(
        A=a, B=b,
        A_PERSONA=VOICE_PERSONAS[a],
        B_PERSONA=VOICE_PERSONAS[b],
    )




def _write_once(basket: dict, target_total_words: int, attempt: int = 1) -> list[dict]:
    """Turn a basket into a segmented script.
    Returns list of {segment, turns} — where turns is [{speaker, text}, ...].
    """
    def _confidence(item: dict) -> str:
        v = item.get("verdict")
        src = item.get("source_title") or item.get("source_name") or "the source"
        if v == "partial":
            return (f"     CONFIDENCE: PARTIAL — fact-checking corrected this item's framing.\n"
                    f"     REQUIRED: attribute it explicitly in the dialogue (e.g. \"according to "
                    f"{src}\") and do NOT state it as settled fact.\n")
        if v == "supported":
            return "     CONFIDENCE: SUPPORTED — sources back this; still attribute specifics.\n"
        return ""

    news_json = "\n".join(
        f"  {i+1}. TOPIC: {n['topic']}\n     ANGLE: {n.get('angle','')}\n"
        f"     WHY NOW: {n.get('why_now','')}\n"
        f"     SOURCE: {n.get('source_title','')} ({n.get('source_name','')}, {n.get('source_date','')})\n"
        f"{_confidence(n)}"
        f"     RESEARCH: {n.get('brief','')}"
        for i, n in enumerate(basket.get("news", []))
    )
    try_item = basket.get("try")
    interesting = basket.get("interesting")
    rationale = basket.get("rationale", "")

    optional_blocks = ""
    expected_segments = ['"cold_open"', '"intro"', '"news"']
    if try_item:
        optional_blocks += f"""
WORTH TRYING (1):
  TOPIC: {try_item.get('topic','')}
  ANGLE: {try_item.get('angle','')}
  WHY: {try_item.get('why','')}
  SOURCE: {try_item.get('source_title','')} ({try_item.get('source_name','')}, {try_item.get('source_date','')})
{_confidence(try_item)}  RESEARCH: {try_item.get('brief','')}
"""
        expected_segments.append('"try"')
    if interesting:
        _idate = interesting.get("source_date", "")
        _iyear = _idate[:4] if _idate else ""
        _age = f" — from {_iyear}" if _iyear else ""
        _example = f' (for instance: "there is a piece from {_iyear} that...")' if _iyear else ""
        _when = _iyear or "the past"
        optional_blocks += f"""
INTERESTING THING (1):
  TOPIC: {interesting.get('topic','')}
  ANGLE: {interesting.get('angle','')}
  WHY: {interesting.get('why','')}
  SOURCE: {interesting.get('source_title','')} ({interesting.get('source_name','')}, {_idate})
{_confidence(interesting)}  THIS IS AN OLDER PIECE{_age}, NOT today's news.
  Say when it is from, plainly, in the segment{_example}.
  Never present it as current, recent, or breaking. Its value is perspective, not
  novelty. If it makes a claim about the state of technology, that claim describes
  {_when} and may no longer hold — say so rather than repeating it as current fact.
  RESEARCH: {interesting.get('brief','')}
"""
        expected_segments.append('"interesting"')
    expected_segments.append('"sign_off"')
    segments_str = ", ".join(expected_segments)

    try:
        profile = PROFILE_PATH.read_text()
    except OSError:
        profile = "(profile unavailable)"

    # The selector has always read the feedback log; the writer never did. That
    # split meant notes about topic choice landed and notes about how episodes
    # are WRITTEN — pacing, depth, what to stop saying — were recorded and then
    # ignored, which is what the listener noticed first.
    feedback = _load_recent_feedback(n=40)

    # Give the writer an explicit budget per segment. A single global word count
    # is easy to silently under-deliver on; per-item numbers are checkable.
    n_news = len(basket.get("news", []))
    n_items = n_news + bool(try_item) + bool(interesting)
    overhead = OVERHEAD_WORDS
    raw_per_item = max(350, (target_total_words - overhead) // max(1, n_items))
    # Never ask one item to carry more than it can support. Above the cap the
    # writer restates rather than deepens; a shorter honest episode is the
    # correct outcome when items were lost. The stated total is recomputed to
    # match, or the prompt asks for a sum the segments cannot reach and the
    # writer pads to close the gap.
    per_item, target_total_words, _ = plan_budget(basket, target_total_words)
    if raw_per_item > per_item:
        print(f"[scriptwriter] capping per-item budget {raw_per_item} -> {per_item} "
              f"words ({n_items} item(s) survived); episode will run shorter "
              f"rather than repeat itself", file=sys.stderr)
    _b = [f"  cold open + intro + sign-off: ~{overhead} words total"]
    if n_news:
        _b.append(f"  news segment: ~{per_item * n_news} words "
                  f"({n_news} item(s) x ~{per_item} words each)")
    if try_item:
        _b.append(f"  worth-trying segment: ~{per_item} words")
    if interesting:
        _b.append(f"  interesting-thing segment: ~{per_item} words")
    budget = "\n".join(_b)

    user_prompt = f"""WHO THIS EPISODE IS FOR
=======================
Write for this specific person. Their stated style preferences are binding — especially
anything about how much to explain, what to assume they know, and what words to avoid.

{profile}

WHAT THEY SAID ABOUT RECENT EPISODES — this is the listener correcting you, and it
outranks habit. If they asked for something to stop, it stops in this episode, not
gradually. If they said a segment worked, do more of that.
{feedback}

HARD FACTS ABOUT THE LISTENER'S SETUP — never contradict or invent around these:
{LISTENER_FACTS}
If you reference their hardware, use these numbers exactly. Do not invent specs to make an
example work; if a claim needs different hardware than they have, say that plainly instead
("this needs more memory than an 18 GB machine has").

HOST PERSONAS:
{_host_personas()}

TODAY'S DATE, phrased for speech: "{_spoken_date()}"
Use exactly this wording in the intro segment. Never say a numeric date aloud.

EDITORIAL RATIONALE for today's episode:
{rationale}

TODAY'S BASKET
==============

NEWS ITEMS:
{news_json}
{optional_blocks}
Write the full episode as a segmented script.

LENGTH BUDGET — this is a requirement, not a suggestion. Target ~{target_total_words}
words total, distributed roughly like this:
{budget}

Each item gets around {per_item} words. That is deliberately generous: it is enough to
walk through the mechanism properly with an example, which is the whole point of the show.
If you find yourself finishing an item in half that, you have reported it rather than
explained it — go back and cover the problem it solves and how it actually works.

This budget is a CEILING as much as a target. Fill it only with material the research
actually supports. If an item's research runs out before its word budget does, end the
segment there and let the episode be shorter — do not stretch it by restating, recapping,
or having the hosts agree with each other at length. Repetition is the one failure worse
than a short episode.

Produce exactly these segments, in this order: {segments_str}.
Follow the segment structure and rules from the system prompt exactly.

Before you finish, check your own draft: scan it for any technical term a second-year CS
student wouldn't already know. If one appears without an explanation attached to its first
use, rewrite that spot — either have the other host ask what it means, or gloss it inline.

Remember: short turns, real back-and-forth, sprinkled "yeah"/"right"/"hmm" interjections,
concrete examples from the listener's own experience, no scripted jokes, no banned phrases."""

    # Token ceiling has to comfortably exceed the word target or the script gets
    # truncated mid-JSON. ~1.4 tokens/word for prose, plus JSON scaffolding.
    max_tok = max(8000, int(target_total_words * 2.6) + 2500)
    result = llm_json(scriptwriter_system(), user_prompt, max_tokens=max_tok, temperature=0.85)
    segments = result.get("segments", []) if isinstance(result, dict) else []

    # Hard structural guard: a segment whose item was dropped in verification has
    # no research behind it, so anything written for it is unverified invention.
    # Prompting alone is not enough here — enforce it.
    allowed = {s.strip('"') for s in expected_segments}

    valid_segments = []
    total_turns = 0
    seen_speakers: set[str] = set()
    seen_segments: list[str] = []
    for seg in segments:
        if not isinstance(seg, dict) or "turns" not in seg:
            continue
        name = str(seg.get("segment", "unknown")).strip().lower()
        seen_segments.append(name)
        if name not in allowed:
            print(f"[scriptwriter] DISCARDING unrequested segment '{name}' "
                  f"({len(seg.get('turns', []))} turns) — no verified item backs it",
                  file=sys.stderr)
            continue
        turns = []
        for t in seg["turns"]:
            if not isinstance(t, dict) or not str(t.get("text", "")).strip():
                continue
            raw = str(t.get("speaker", "")).strip()
            seen_speakers.add(raw)
            # Match host ids case-insensitively. An exact match meant a model
            # writing "Louis" instead of "LOUIS" had every one of its turns
            # dropped, leaving zero valid segments and an error that named
            # nothing. The ids are the show's own vocabulary, not the model's.
            canon = _CANON_HOST.get(raw.upper())
            if canon:
                turns.append({**t, "speaker": canon})
        if turns:
            valid_segments.append({"segment": name, "turns": turns})
            total_turns += len(turns)

    # Keep the canonical order regardless of what order the model emitted
    order = {s.strip('"'): i for i, s in enumerate(expected_segments)}
    valid_segments.sort(key=lambda s: order.get(s["segment"], 99))

    if not valid_segments:
        # Never fail blind here. Regenerating costs minutes, and without knowing
        # WHAT came back the only options are guessing or running it again.
        dump = LOGS_DIR / f"failed_script_{datetime.now():%Y-%m-%d_%H%M%S}.json"
        try:
            dump.write_text(json.dumps(result, indent=2)[:400_000])
        except Exception:
            dump = None
        print(f"[scriptwriter] response had top-level keys: "
              f"{sorted(result)[:8] if isinstance(result, dict) else type(result).__name__}",
              file=sys.stderr)
        print(f"[scriptwriter] segments seen: {seen_segments or '(none)'}", file=sys.stderr)
        print(f"[scriptwriter] speakers seen: {sorted(seen_speakers) or '(none)'} "
              f"(expected any of {list(HOST_IDS)})", file=sys.stderr)
        if dump:
            print(f"[scriptwriter] raw response saved to {dump}", file=sys.stderr)
        raise RuntimeError(
            f"Scriptwriter returned no valid segments "
            f"(segments seen: {seen_segments or 'none'}; "
            f"speakers seen: {sorted(seen_speakers) or 'none'})"
        )

    total_words = sum(len(t["text"].split()) for s in valid_segments for t in s["turns"])
    wpt = total_words / max(1, total_turns)
    print(f"[scriptwriter] {len(valid_segments)} segments, {total_turns} turns, "
          f"~{total_words} words ({wpt:.0f} words/turn, "
          f"{total_words/target_total_words*100:.0f}% of target)", file=sys.stderr)
    return valid_segments


OVERHEAD_WORDS = 220  # cold open + intro + sign-off


_TERM_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-\.]{2,}")
_COMMON_TERMS = set("""the and for with that this from you your they what have has had was were
are being been not but its it's about into over under more most other some any how why when
where which who can could will would should may might must does did doing there their than
then also very much just like really thing things way ways get got make makes made use uses
used using run runs running one two three first second next last own same
""".split())

# A segment must not wander onto another segment's item. Prompting alone did not
# hold: one episode's news segment ran out of news material, spent its remaining
# word budget covering the 'worth trying' tool in full, and then the try segment
# covered the same tool again from the top — twenty-one turns and twenty-five
# turns on the same thing, back to back. Same class as the dropped-segment bug:
# the structure has to be enforced in code, not requested in the prompt.
FOREIGN_RUN_MIN = 3       # trailing turns that must be off-topic before cutting
FOREIGN_TERM_MIN = 2      # shared terms needed to call a turn "about" an item


def _terms(text: str) -> set[str]:
    return {w.lower().rstrip(".") for w in _TERM_RE.findall(text or "")} - _COMMON_TERMS


MIN_OWN_TERMS = 12  # below this the comparison isn't trustworthy


def _item_terms(basket: dict) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """(rich own-vocabulary, distinctive-name vocabulary) per segment.

    The two sides are deliberately asymmetric.

    OWN is rich — topic, angle and the whole research brief — because a segment
    must be able to recognise its own content. Scoring "own" from a six-word
    topic string made on-topic turns about audio buffers and build times look
    foreign, and cut them.

    FOREIGN is narrow — topic and angle only. Drift is recognisable because the
    turns start *naming the other item*: KernelScript, OpenWorker, anydoc, Astra.
    Matching against another item's full brief instead pulls in shared general
    vocabulary (two AI items share dozens of words) and flags everything.
    """
    def _rich(item: dict) -> str:
        return f"{item.get('topic','')} {item.get('angle','')} {item.get('brief','')}"

    def _names(item: dict) -> str:
        return f"{item.get('topic','')} {item.get('angle','')}"

    own: dict[str, set[str]] = {}
    names: dict[str, set[str]] = {}
    news = basket.get("news") or []
    if news:
        own["news"] = _terms(" ".join(_rich(n) for n in news))
        names["news"] = _terms(" ".join(_names(n) for n in news))
    for key in ("try", "interesting"):
        item = basket.get(key)
        if item:
            own[key] = _terms(_rich(item))
            names[key] = _terms(_names(item))
    return own, names


def strip_foreign_turns(script: list[dict], basket: dict) -> list[dict]:
    """Trim trailing turns where a segment has moved onto a different item."""
    ownsets, namesets = _item_terms(basket)
    for seg in script:
        name = seg.get("segment")
        own = namesets.get(name)
        if not own or len(seg.get("turns", [])) < FOREIGN_RUN_MIN:
            continue
        # Too little own-vocabulary to tell drift from on-topic content.
        # Cutting on a weak signal costs real material; skipping costs nothing.
        if len(own) < MIN_OWN_TERMS:
            continue
        # Count only terms EXCLUSIVE to another item. Two items in one episode
        # share plenty of general vocabulary ("context", "local", "model"), and
        # counting those flagged on-topic turns as drift. What actually marks a
        # bleed is the segment naming the other item's subject — anydoc,
        # KernelScript, OpenWorker — words its own item never uses.
        others = {k: (v - own) for k, v in namesets.items() if k != name}
        others = {k: v for k, v in others.items() if v}
        if not others:
            continue

        turns = seg["turns"]
        # Score every turn once: is it about this segment's item, or another's?
        scored = []
        for t in turns:
            tt = _terms(t["text"])
            own_hits = len(tt & own)
            best_foreign = max((len(tt & v) for v in others.values()), default=0)
            scored.append((own_hits, best_foreign))

        def _is_foreign(s):
            return s[1] >= FOREIGN_TERM_MIN and s[1] > s[0]

        def _is_own(s):
            return s[0] >= FOREIGN_TERM_MIN and s[0] > s[1]

        # Find the earliest turn that both starts an off-topic run and leaves a
        # remainder dominated by another item. A single turn cannot decide this:
        # legitimate transitions ("which reminds me of your podcast generator")
        # mention other subjects, and a drifted segment still circles back to its
        # own vocabulary occasionally. The block ratio is what separates them.
        cut = len(turns)
        for i, s in enumerate(scored):
            if not _is_foreign(s):
                continue
            rest = scored[i:]
            n_foreign = sum(1 for x in rest if _is_foreign(x))
            n_own = sum(1 for x in rest if _is_own(x))
            if n_foreign >= FOREIGN_RUN_MIN and n_foreign > n_own * 1.5:
                cut = i
                break

        dropped = len(turns) - cut
        if dropped >= FOREIGN_RUN_MIN:
            words = sum(len(t["text"].split()) for t in turns[cut:])
            print(f"[scriptwriter] '{name}' drifted onto another segment's item — "
                  f"cutting {dropped} trailing turn(s), {words} words", file=sys.stderr)
            seg["turns"] = turns[:cut]
    return [s for s in script if s.get("turns")]


def plan_budget(basket: dict, target_total_words: int) -> tuple[int, int, dict]:
    """(per_item, effective_total, per-segment budgets) for this basket.

    Single source of truth: _write_once and the expansion pass must agree, or
    expansion re-inflates a segment past the cap that _write_once just applied.
    """
    n_news = len(basket.get("news", []))
    n_items = n_news + bool(basket.get("try")) + bool(basket.get("interesting"))
    per_item = max(350, (target_total_words - OVERHEAD_WORDS) // max(1, n_items))
    capped = min(per_item, MAX_WORDS_PER_ITEM)
    effective = OVERHEAD_WORDS + capped * n_items
    budgets = {"news": capped * max(1, n_news), "try": capped, "interesting": capped}
    return capped, effective, budgets


def _segment_words(seg: dict) -> int:
    return sum(len(t["text"].split()) for t in seg.get("turns", []))


# Segments that are structurally short. Expanding these would pad, not deepen.
_FIXED_LENGTH_SEGMENTS = {"cold_open", "intro", "sign_off"}


def _expand_segment(basket: dict, seg: dict, target_words: int) -> list[dict] | None:
    """Rewrite one thin segment at greater depth. Returns new turns, or None."""
    name = seg["segment"]
    item = None
    if name == "news":
        item = {"items": basket.get("news", [])}
    elif name in ("try", "interesting"):
        item = basket.get(name)
    research = ""
    if name == "news":
        research = "\n\n".join(
            f"ITEM: {n.get('topic','')}\nRESEARCH: {n.get('brief','')}"
            for n in basket.get("news", [])
        )
    elif item:
        research = f"ITEM: {item.get('topic','')}\nRESEARCH: {item.get('brief','')}"

    current = "\n".join(f"{t['speaker']}: {t['text']}" for t in seg["turns"])
    now = _segment_words(seg)

    # "Keep the same topic" is right for try and interesting, which own one item
    # each, and silently wrong for news, which can own several: asked to expand
    # a two-item segment while keeping "the same topic", the writer picked one
    # and dropped the other. The episode still advertised both in its show notes.
    owed = [n.get("topic", "") for n in basket.get("news", [])] if name == "news" else []
    if len(owed) > 1:
        listing = "\n".join(f"  {i}. {t}" for i, t in enumerate(owed, 1))
        coverage = (f"""This segment owes ALL {len(owed)} of these items, and the rewrite must
still cover every one of them:
{listing}
Do not drop one to give another more room, and do not merge them. Give each roughly
{target_words // len(owed)} words. Keep the same speakers.""")
    else:
        coverage = "Keep the same speakers and the same topic."

    user = f"""This podcast segment came in too short. Rewrite it at greater depth.

RESEARCH AVAILABLE FOR THIS SEGMENT:
{research}

CURRENT SEGMENT ({now} words — needs to be about {target_words}):
{current}

Rewrite this segment so it runs about {target_words} words. Do not pad, do not repeat
yourself, and do not add claims that aren't in the research above. Get the length from
covering what was skipped: the problem the thing addresses, how it actually works, a
concrete example, and why it matters to this listener.
{coverage}
Keep every rule from the system prompt — jargon explained on first use,
4-7 sentence explanatory turns alternating with short reactions, no banned phrases.

Output JSON: {{"turns": [{{"speaker": "{HOST_IDS[0]}", "text": "..."}}, ...]}}"""

    try:
        result = llm_json(scriptwriter_system(), user,
                          max_tokens=int(target_words * 2.6) + 1200, temperature=0.85)
    except Exception as e:
        print(f"[scriptwriter]   expand failed for '{name}': {type(e).__name__}: {e}",
              file=sys.stderr)
        return None

    turns = [
        t for t in (result.get("turns") or [])
        if isinstance(t, dict) and t.get("speaker") in HOST_IDS
        and t.get("text", "").strip()
    ]
    return turns or None


def write_script(basket: dict, target_total_words: int = 2900,
                 max_attempts: int = 2) -> list[dict]:
    """Write the episode, expanding thin segments if it comes back under length.

    The writer routinely under-delivers — measured runs produced 36-90% of target,
    which is how a "15 minute" episode ended up under five. The original fix
    regenerated the entire script, which costs ~4600 tokens (about 2.7 minutes on
    an M3 Pro) to repair what is usually one or two thin segments. Expanding only
    the segments that are actually short costs a fraction of that, and targets the
    shortfall directly instead of re-rolling the parts that were already fine.
    """
    script = _write_once(basket, target_total_words)
    # Cut cross-segment drift before measuring length, so the expansion pass
    # refills with the segment's own material instead of leaving duplicated
    # content in place because the word count happened to look fine.
    script = strip_foreign_turns(script, basket)
    words = sum(len(t["text"].split()) for s in script for t in s["turns"])

    # Judge against the same capped total _write_once was actually asked for.
    # Comparing to the raw target would call a correctly-sized short episode a
    # failure and expand it past the per-item cap.
    per_item, effective_target, budget = plan_budget(basket, target_total_words)
    if words >= effective_target * MIN_WORD_RATIO:
        return script

    short = sorted(
        (s for s in script
         if s["segment"] not in _FIXED_LENGTH_SEGMENTS
         and _segment_words(s) < budget.get(s["segment"], per_item) * MIN_WORD_RATIO),
        key=lambda s: _segment_words(s) - budget.get(s["segment"], per_item),
    )
    if not short:
        print(f"[scriptwriter] {words}/{effective_target} words but no single "
              f"segment is short — keeping as written", file=sys.stderr)
        return script

    print(f"[scriptwriter] {words}/{effective_target} words "
          f"({words/effective_target*100:.0f}%) — expanding "
          f"{len(short)} thin segment(s) instead of regenerating the script",
          file=sys.stderr)

    for seg in short:
        want = budget.get(seg["segment"], per_item)
        before = _segment_words(seg)
        turns = _expand_segment(basket, seg, want)
        if not turns:
            continue
        after = sum(len(t["text"].split()) for t in turns)
        if after <= before:
            print(f"[scriptwriter]   '{seg['segment']}' {before}->{after} words — "
                  f"no gain, keeping original", file=sys.stderr)
            continue
        seg["turns"] = turns
        print(f"[scriptwriter]   '{seg['segment']}' {before}->{after} words "
              f"(target ~{want})", file=sys.stderr)

    # An expanded segment can drift too — it was asked for more words on the
    # same item, which is exactly the pressure that causes the bleed.
    script = strip_foreign_turns(script, basket)
    total = sum(len(t["text"].split()) for s in script for t in s["turns"])
    turns_n = sum(len(s["turns"]) for s in script)
    print(f"[scriptwriter] after expansion: {total} words "
          f"({total/effective_target*100:.0f}% of target), {turns_n} turns",
          file=sys.stderr)
    return script



# --- did every basket item actually make it on air? ----------------------
# The show notes are built from the basket, not from the script, so an item the
# writer quietly dropped is still advertised — with its sources — on an episode
# that never mentions it. That inverts the promise the notes make, and it has
# happened twice in logged episodes: a news item lost to segment bleed, and one
# lost to the expansion pass rewriting a two-item segment around one item.
#
# Judged on the item's most DISTINCTIVE names rather than on overall word
# overlap: an item scores well on overlap purely from shared generic vocabulary
# ("openai", "deployment") spoken while covering a different item.
#
# Measured over 77 items in 22 logged episodes this flags 6, of which the two
# known-missing items are both caught. At least one flag is a false positive —
# a multi-word name ("unit distance") cannot match a folded single token — so
# this WARNS and never edits the basket. Silently dropping a covered item from
# the notes would be its own integrity bug.
IDENTIFYING_NAMES = 3


def items_missing_from_script(script: list[dict], basket: dict) -> list[tuple[str, str]]:
    """(label, topic) for basket items whose subject never appears in the script."""
    from .selector import _keywords, _norm_kw

    spoken = {_norm_kw(t) for t in _terms(
        " ".join(t["text"] for seg in script for t in seg.get("turns", [])))}
    spoken.discard("")

    labelled = [(f"news {i}", n) for i, n in enumerate(basket.get("news") or [], 1)]
    labelled += [(k, basket[k]) for k in ("try", "interesting") if basket.get(k)]

    missing = []
    for label, item in labelled:
        names = [_norm_kw(k) for k in
                 _keywords(f"{item.get('topic','')} {item.get('angle','')}", n=8)]
        names = [n for n in names if len(n) > 2][:IDENTIFYING_NAMES]
        if len(names) < IDENTIFYING_NAMES:
            continue        # too little to identify it; absence proves nothing
        if not any(n in spoken for n in names):
            missing.append((label, item.get("topic", "")))
    return missing
