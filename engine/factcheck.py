"""Claim-level fact checking of the finished script.

Item-level verification (research.py) answers "is this topic real?". It cannot
catch claims the scriptwriter *introduces while writing* — the elaborations,
dates, figures and attributions that make a segment sound authoritative.

That gap produced a real error: an episode asserted "the US Copyright Office
ruled in January 2025 that AI-generated code lacks human authorship, so it
can't be copyrighted." The underlying report exists, but an agency publishes
reports, it does not "rule", and the actual finding is case-by-case rather than
absolute. Nothing in the pipeline looked at that sentence.

This module reads the finished script, extracts every checkable assertion,
tests each against the research briefs, and rewrites or removes the ones that
aren't supported — before anything reaches TTS.
"""
import sys

from .llm import llm_json

# Claims where being confidently wrong does the most damage. Flagged for
# stricter treatment: they must be attributed and cannot rest on inference.
HIGH_RISK_HINTS = (
    "ruled", "ruling", "court", "lawsuit", "sued", "legal", "illegal",
    "license", "licensing", "copyright", "patent", "regulation", "regulator",
    "agency", "legislation", "law", "banned", "prohibited", "compliance",
    "fda", "clinical", "diagnos", "treatment", "cure", "safe", "toxic",
    "valuation", "raised", "funding", "revenue", "profit", "acquisition",
    "fired", "resigned", "fraud", "misconduct",
)


# Agencies, offices and standards bodies publish; they do not "rule". Courts rule.
# This misuse is both common and consequential, so catch it with a rule rather than
# hoping a model notices.
AGENCY_WORDS = (
    "copyright office", "patent office", "uspto", "fda", "ftc", "fcc", "sec",
    "eu commission", "european commission", "nist", "ieee", "w3c", "ietf",
    "steering committee", "working group", "foundation", "consortium",
    "office", "agency", "bureau", "commission", "committee",
)
COURT_VERBS = ("ruled", "ruling", "held that", "struck down", "found that",
               "ordered", "enjoined", "verdict")
COURT_WORDS = ("court", "judge", "justice", "tribunal", "circuit", "scotus",
               "supreme court", "district court", "appeals")


def verb_misuse(text: str) -> str | None:
    """Detect an agency being described with court language. Returns a reason or None."""
    low = text.lower()
    if not any(v in low for v in COURT_VERBS):
        return None
    if any(c in low for c in COURT_WORDS):
        return None  # an actual court, fine
    agency = next((a for a in AGENCY_WORDS if a in low), None)
    if agency:
        return (f"describes '{agency}' using court language; agencies publish reports "
                f"or issue guidance, they do not rule")
    return None


# Statements the pipeline itself supplies (the spoken date) are not claims about
# the world and have no source to check against.
def is_pipeline_fact(text: str) -> bool:
    low = text.lower().strip().rstrip(".")
    days = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
    months = ("january", "february", "march", "april", "may", "june", "july",
              "august", "september", "october", "november", "december")
    if len(low.split()) <= 6 and any(d in low for d in days) and any(m in low for m in months):
        return True
    return False


EXTRACT_SYSTEM = """You extract checkable factual assertions from a podcast script.

A checkable assertion states something about the world that could be true or false:
dates, numbers, versions, who did what, what an organisation decided, causal claims,
attributions.

NOT checkable, ignore these: opinions ("I find that interesting"), predictions
("this will probably matter"), hedged musings ("I wonder if…"), banter, questions,
pure transitions, and the host stating today's date.

Quote each assertion verbatim from the script so it can be located again."""


CHECK_SYSTEM = """You are a fact-checker comparing assertions from a podcast script
against the research notes the script was written from.

For each assertion decide:

  "supported"    — the research notes establish this. Wording may differ.
  "overstated"   — the underlying fact is there but the assertion is stronger, more
                   absolute, or more authoritative than the notes justify. Includes
                   wrong institutional verbs (an agency "ruled"), absolutes where the
                   source says case-by-case, and precision the source doesn't have.
  "unsupported"  — the notes do not establish this at all. The script invented it.

For anything other than "supported", supply a `fix`: a rewritten version of the line
that is accurate and still sounds natural spoken aloud. Keep the speaker's voice and
keep it short. If the claim cannot be salvaged, set `fix` to null and it will be cut.

HIGH-RISK assertions — legal, regulatory, medical, financial, or about a named party's
conduct — are held to a stricter standard. They must be attributed to a source and must
use the correct institutional verb. An agency publishes a report or issues guidance;
a court rules; a company announces. If a high-risk assertion is unattributed, mark it
overstated and add attribution in the fix.

Be practical. Do not flag ordinary paraphrase or conversational compression. Flag things
that would leave a listener believing something false."""


def _script_text(script: list[dict]) -> str:
    lines = []
    for seg in script:
        for i, t in enumerate(seg["turns"]):
            lines.append(f"[{seg['segment']}#{i}] {t['speaker']}: {t['text']}")
    return "\n".join(lines)


def _briefs_text(basket: dict, max_chars: int = 6000) -> str:
    parts = []
    items = list(basket.get("news", []))
    for key in ("try", "interesting"):
        if basket.get(key):
            items.append(basket[key])
    for it in items:
        brief = (it.get("brief") or "")[:max_chars]
        parts.append(
            f"### TOPIC: {it.get('topic','')}\n"
            f"VERDICT: {it.get('verdict','?')}\n"
            f"SOURCES: {', '.join((it.get('source_urls') or [])[:8])}\n\n{brief}"
        )
    return "\n\n".join(parts)


def is_high_risk(text: str) -> bool:
    low = text.lower()
    return any(h in low for h in HIGH_RISK_HINTS)


INDEPENDENT_SYSTEM = """You are fact-checking a single high-stakes claim against freshly
gathered web sources. Do NOT assume the claim is true. Do not defer to how confidently it
is phrased.

Check three things separately:
  1. Substance — did the described thing actually happen?
  2. Category  — is the ACTOR described correctly? An agency, office, committee or
     standards body publishes reports and issues guidance; only a court rules or holds.
     Getting this wrong misleads about how binding something is.
  3. Strength  — is an absolute claim being made where the source says "case by case",
     "may", "in some circumstances", or similar?

A claim can be substantively right and still wrong on category or strength. That is
"overstated", and it matters — it is how confident misinformation usually happens.

Sources are labelled by tier. A claim resting only on LOW QUALITY sources is not
established, however many of them agree; content farms copy each other."""


def verify_claim_independently(claim: str) -> dict | None:
    """Re-research one claim from scratch. Returns a check dict, or None if inconclusive.

    Deliberately does not look at the episode's research brief: if the brief is what
    introduced the error, checking against it just confirms the error.
    """
    # Imported here to keep module import cheap for callers that never fact-check.
    from .research import brave_search, fetch_and_extract, source_tier, TIER_LABEL
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import time

    try:
        hits = brave_search(claim[:280], count=5)
    except Exception as e:
        print(f"[factcheck]   independent search failed: {e}", file=sys.stderr)
        return None
    time.sleep(1.1)  # brave free tier ~1 rps

    hits = sorted(hits, key=lambda h: source_tier(h.get("url", "")))[:5]
    sources = []
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = {ex.submit(fetch_and_extract, h["url"]): h for h in hits}
        for fut in as_completed(futs):
            h = futs[fut]
            body = fut.result()
            if body:
                sources.append({"url": h["url"], "title": h["title"], "body": body})
    if not sources:
        return None

    block = "\n\n".join(
        f"### [{TIER_LABEL[source_tier(s['url'])]}] {s['title']}\nURL: {s['url']}\n{s['body'][:2500]}"
        for s in sorted(sources, key=lambda s: source_tier(s["url"]))
    )
    user = f"""CLAIM AS STATED IN THE SCRIPT:
"{claim}"

FRESHLY GATHERED SOURCES:
{block}

Output JSON:
{{"verdict": "supported|overstated|unsupported",
  "reason": "one or two sentences naming which part is wrong, if any",
  "fix": "an accurate rewrite that still sounds natural spoken aloud, or null"}}"""
    try:
        res = llm_json(INDEPENDENT_SYSTEM, user, max_tokens=800, temperature=0.15)
    except Exception as e:
        print(f"[factcheck]   independent check failed: {e}", file=sys.stderr)
        return None
    v = str(res.get("verdict", "")).lower().strip()
    if v not in ("supported", "overstated", "unsupported"):
        return None
    return {"verdict": v, "reason": res.get("reason", ""), "fix": res.get("fix"),
            "n_sources": len(sources)}


def extract_claims(script: list[dict], max_claims: int = 40) -> list[dict]:
    user = f"""SCRIPT:
{_script_text(script)}

Extract the checkable factual assertions. Output JSON:
{{"claims": [{{"quote": "verbatim text from the script", "why_checkable": "one short phrase"}}]}}

Limit to the {max_claims} most consequential."""
    # Scale the ceiling with the number of claims asked for. At a flat 2500 a
    # full 40-claim extraction ran out mid-list; the truncated-JSON repair then
    # salvaged a short list, which is indistinguishable downstream from a script
    # that genuinely contained fewer claims. Output tokens cost time only when
    # actually generated, so a generous ceiling is free on shorter scripts.
    res = llm_json(EXTRACT_SYSTEM, user,
                   max_tokens=500 + max_claims * 90, temperature=0.2)
    claims = [
        c for c in res.get("claims", [])
        if isinstance(c, dict)
        and (c.get("quote") or "").strip()
        and not is_pipeline_fact(c["quote"])       # today's date isn't a world-claim
    ][:max_claims]
    print(f"[factcheck] extracted {len(claims)} checkable claims", file=sys.stderr)
    return claims


BATCH_SIZE = 8  # 25 claims in one call overflowed max_tokens and silently returned nothing


def _check_batch(batch: list[dict], offset: int, briefs: str, claims: list[dict]) -> list[dict]:
    listing = "\n".join(
        f'{offset + i}. "{c["quote"]}"' + ("   [HIGH RISK]" if is_high_risk(c["quote"]) else "")
        for i, c in enumerate(batch, 1)
    )
    user = f"""RESEARCH NOTES THE SCRIPT WAS WRITTEN FROM:
{briefs}

ASSERTIONS MADE IN THE SCRIPT:
{listing}

Check each of the {len(batch)} assertions above. Output JSON:
{{"results": [{{"n": <number>, "verdict": "supported|overstated|unsupported",
   "reason": "one sentence", "fix": "corrected line, or null"}}]}}"""

    # Budget generously: each result carries a verdict, a reason and a rewrite.
    max_tok = 500 + len(batch) * 260
    res = llm_json(CHECK_SYSTEM, user, max_tokens=max_tok, temperature=0.2)
    if not isinstance(res, dict):
        res = {}
    raw = res.get("results", [])
    if not isinstance(raw, list):
        raw = []

    out = []
    for r in raw:
        if not isinstance(r, dict):
            continue  # model sometimes emits bare ints/strings in the array
        try:
            idx = int(r.get("n", 0)) - 1
        except (TypeError, ValueError):
            continue
        if 0 <= idx < len(claims):
            quote = claims[idx]["quote"]
            verdict = str(r.get("verdict", "")).lower().strip()
            # A result with no usable verdict is not a completed check. Counting
            # it would inflate `checked` while verifying nothing — the same silent
            # pass-through that once shipped an unverified episode. This matters
            # now that truncated JSON is salvaged rather than discarded: the
            # salvage can end on a partial entry.
            if verdict not in ("supported", "overstated", "unsupported"):
                continue
            out.append({
                "quote": quote,
                "verdict": verdict,
                "reason": r.get("reason", ""),
                "fix": r.get("fix"),
                "high_risk": is_high_risk(quote),
                "checked_by": "brief",
            })
    return out


def check_claims(claims: list[dict], basket: dict) -> list[dict]:
    if not claims:
        return []
    briefs = _briefs_text(basket)

    out = []
    for start in range(0, len(claims), BATCH_SIZE):
        batch = claims[start:start + BATCH_SIZE]
        try:
            got = _check_batch(batch, start, briefs, claims)
        except Exception as e:
            print(f"[factcheck] batch {start//BATCH_SIZE + 1} failed: "
                  f"{type(e).__name__}: {e}", file=sys.stderr)
            got = []
        print(f"[factcheck]   batch {start//BATCH_SIZE + 1}: "
              f"{len(got)}/{len(batch)} claims returned", file=sys.stderr)
        out.extend(got)

    # --- Escalate: high-risk claims get checked against the world, not the brief ---
    for r in out:
        misuse = verb_misuse(r["quote"])
        needs = r["high_risk"] or misuse is not None
        if not needs or r["verdict"] == "unsupported":
            continue

        if misuse:
            print(f"[factcheck] verb misuse — {misuse}", file=sys.stderr)

        print(f"[factcheck] re-checking high-risk claim independently: "
              f"{r['quote'][:70]}...", file=sys.stderr)
        indep = verify_claim_independently(r["quote"])
        if not indep:
            # Couldn't establish it independently. A high-risk claim we cannot
            # confirm should not be asserted confidently.
            if r["verdict"] == "supported":
                r.update(verdict="overstated", checked_by="independent-inconclusive",
                         reason="High-risk claim could not be independently confirmed.",
                         fix=None)
            continue

        r["checked_by"] = f"independent({indep['n_sources']} sources)"
        if indep["verdict"] != "supported":
            r.update(verdict=indep["verdict"], reason=indep["reason"], fix=indep["fix"])
            print(f"[factcheck]   independent verdict: {indep['verdict']} — "
                  f"{indep['reason'][:110]}", file=sys.stderr)
        elif misuse:
            # Sources back the substance but the wording still mislabels the actor.
            r.update(verdict="overstated", reason=misuse, fix=indep.get("fix"))

    return out


def apply_corrections(script: list[dict], results: list[dict]) -> tuple[list[dict], dict]:
    """Rewrite or remove turns containing unsupported/overstated claims.

    Returns (corrected_script, stats).
    """
    bad = [r for r in results if r["verdict"] in ("overstated", "unsupported")]
    stats = {"checked": len(results), "flagged": len(bad), "fixed": 0, "cut": 0,
             "unmatched": 0}
    if not bad:
        return script, stats

    # A flagged claim only gets corrected if its quote is found verbatim in a
    # turn. Extraction is asked to quote verbatim but routinely paraphrases, and
    # a quote that matches nothing was silently left on air while the report
    # still said the script had been checked. Track the misses and shout.
    #
    # Scanned against the original script rather than recorded during the
    # correction pass: dropping a turn stops that pass early, so a second
    # flagged claim in the same turn would look unmatched when its turn was in
    # fact removed.
    original = [t["text"] for seg in script for t in seg["turns"]]
    matched = {id(r) for r in bad
               if r["quote"].strip()
               and any(r["quote"].strip() in t for t in original)}

    corrected = []
    for seg in script:
        turns = []
        for turn in seg["turns"]:
            text = turn["text"]
            drop = False
            for r in bad:
                q = r["quote"].strip()
                if not q or q not in text:
                    continue
                fix = (r.get("fix") or "").strip()
                # A "fix" identical to the original corrects nothing. Treat it as
                # no usable correction rather than counting a phantom repair.
                if fix and fix != q:
                    text = text.replace(q, fix)
                    stats["fixed"] += 1
                    print(f"[factcheck] {r['verdict'].upper()}: {q[:80]}", file=sys.stderr)
                    print(f"[factcheck]   -> {fix[:80]}", file=sys.stderr)
                else:
                    drop = True
                    stats["cut"] += 1
                    print(f"[factcheck] CUT ({r['verdict']}): {q[:90]}", file=sys.stderr)
                    break
            if not drop and text.strip():
                turns.append({**turn, "text": text})
        if turns:
            corrected.append({**seg, "turns": turns})

    missed = [r for r in bad if id(r) not in matched]
    stats["unmatched"] = len(missed)
    if missed:
        print("\n" + "!" * 68, file=sys.stderr)
        print(f"[factcheck] WARNING: {len(missed)} flagged claim(s) could not be "
              f"located in the script and were LEFT AS WRITTEN:", file=sys.stderr)
        for r in missed:
            print(f"[factcheck]   ({r['verdict']}) {r['quote'][:90]}", file=sys.stderr)
        print("!" * 68 + "\n", file=sys.stderr)
    return corrected, stats


def factcheck_script(script: list[dict], basket: dict) -> tuple[list[dict], dict]:
    """Full pass: extract -> check -> correct. Returns (script, report)."""
    print("\n[factcheck] checking claims against research...", file=sys.stderr)
    try:
        claims = extract_claims(script)
        results = check_claims(claims, basket)
    except Exception as e:
        # A failed check must not silently pass unchecked content through as if
        # it had been verified.
        print(f"[factcheck] FAILED to run ({type(e).__name__}: {e})", file=sys.stderr)
        return script, {"error": str(e), "checked": 0, "flagged": 0, "fixed": 0, "cut": 0}

    # Extracting claims but checking none means the safety net silently did nothing.
    # That once shipped a whole episode unverified, so make it impossible to miss.
    if claims and not results:
        print("\n" + "!" * 68, file=sys.stderr)
        print("[factcheck] WARNING: extracted "
              f"{len(claims)} claims but verified NONE of them.", file=sys.stderr)
        print("[factcheck] This episode has NOT been fact-checked.", file=sys.stderr)
        print("!" * 68 + "\n", file=sys.stderr)
        return script, {"error": "no claims verified", "checked": 0, "extracted": len(claims),
                        "flagged": 0, "fixed": 0, "cut": 0, "UNVERIFIED": True}

    corrected, stats = apply_corrections(script, results)

    hr = [r for r in results if r["high_risk"]]
    stats["high_risk_claims"] = len(hr)
    stats["results"] = results

    print(f"[factcheck] {stats['checked']} claims checked, "
          f"{stats['flagged']} flagged, {stats['fixed']} rewritten, {stats['cut']} cut, "
          f"{stats.get('unmatched', 0)} unmatched "
          f"({stats['high_risk_claims']} high-risk)", file=sys.stderr)
    return corrected, stats
