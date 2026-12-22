"""Research agent (v3): deepen and VERIFY an already-real item.

Changes from v2:
  * The item's own source URL is always fetched first and given priority.
  * All generated queries actually run (v2 broke out of the loop early and
    never executed the 5th 'lateral' query).
  * A verification pass can REJECT an item whose premise the sources don't
    support — so a bad pick is dropped instead of confidently narrated.
"""
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import trafilatura

from .config import BRAVE_API_KEY
from .llm import llm_json, llm_chat


class ResearchRejected(Exception):
    """Raised when sources do not support the item's premise."""


# --------------------------------------------------------------------------
# Source quality
# --------------------------------------------------------------------------
# Search results are a mix of primary sources and reword-the-press-release
# content farms. Weighting matters: a claim is only as good as where it came
# from, and several farms now publish AI-written copy that confidently invents
# specifics. Rank primary sources first and let low-tier pages fall off the end.

PRIMARY_DOMAINS = (
    "arxiv.org", "github.com", "github.blog", "gcc.gnu.org", "gnu.org",
    "kernel.org", "lwn.net", "copyright.gov", ".gov", "python.org",
    "developer.apple.com", "developer.mozilla.org", "w3.org", "ietf.org",
    "rfc-editor.org", "acm.org", "ieee.org", "nature.com", "science.org",
    "openai.com", "anthropic.com", "deepmind.google", "ai.meta.com",
    "huggingface.co", "pytorch.org", "docs.rs", "rust-lang.org",
)

REPUTABLE_DOMAINS = (
    "phoronix.com", "theregister.com", "arstechnica.com", "wired.com",
    "nytimes.com", "wsj.com", "reuters.com", "apnews.com", "bloomberg.com",
    "theverge.com", "infoworld.com", "zdnet.com", "news.ycombinator.com",
    "stackoverflow.com", "wikipedia.org", "simonwillison.net", "lesswrong.com",
    "acm.org", "usenix.org", "semianalysis.com",
)

LOW_QUALITY_MARKERS = (
    "techtimes.com", "hyper.ai", "deafvibes.com", "peppereyes.com",
    "appreviewlab", "aidailypost", "byteiota", "explainx.ai", "insiderllm",
    "techplanet.today", "r2drop", "toolhalla", "pinggy.io", "overchat.ai",
    "aimagicx", "sitepoint.com/best-", "dev.to/",
)


def source_tier(url: str) -> int:
    """0 = primary, 1 = reputable secondary, 2 = unknown, 3 = likely low quality."""
    u = url.lower()
    if any(d in u for d in LOW_QUALITY_MARKERS):
        return 3
    if any(d in u for d in PRIMARY_DOMAINS):
        return 0
    if any(d in u for d in REPUTABLE_DOMAINS):
        return 1
    return 2


def rank_sources(sources: list[dict]) -> list[dict]:
    """Best sources first, so trimming drops the weakest."""
    return sorted(sources, key=lambda s: (source_tier(s.get("url", "")), -len(s.get("body", ""))))


QUERY_GEN_SYSTEM = """You generate web search queries for a research assistant.
Target authoritative sources — official docs, release notes, papers, primary reporting,
well-known technical blogs. Avoid queries that would surface SEO listicles."""

BRIEF_SYSTEM = """You are a research synthesizer preparing notes for a podcast script.

Work ONLY from the provided sources. If the sources do not establish something, do not
assert it. Never fill gaps with plausible-sounding detail — no invented version numbers,
benchmark figures, dates, or feature names.

Sources are labelled by tier. Weight them accordingly: prefer PRIMARY SOURCES for any
specific fact. Treat LOW QUALITY sources as leads to confirm elsewhere, never as the
sole basis for a claim — several of them publish AI-written copy that invents specifics.

ATTRIBUTION IS MANDATORY for any of the following, because these are where a confident
error does the most damage:
  - legal, regulatory, licensing, or policy claims
  - court decisions, agency actions, legislation
  - medical, health, or safety claims
  - financial figures, valuations, funding, market claims
  - anything about a named person or company's conduct

For those, write the claim with its source attached inline — "according to the LWN
report", "the Copyright Office's January 2025 report states" — and use the precise
institutional verb. An agency publishes a report or issues guidance; it does not "rule".
A court rules. A company announces. Getting this wrong misleads listeners about how
settled something is.

If a high-risk claim rests only on a secondary source, say so explicitly in the brief
("only reported second-hand by X; no primary source found").

Where sources are thin, say so plainly rather than inventing coverage. A short honest
brief beats a padded one.

Cover: what the thing actually is, the problem it addresses, how it works at a level a
smart non-expert can follow, concrete specifics worth quoting, relevant context, and any
genuine disagreement in the sources.

Write flowing prose, no bullet lists."""

VERIFY_SYSTEM = """You are a fact-checking editor deciding whether sources support a claimed topic.

VERDICTS — read these carefully. Most items should be "supported".

"supported" — the sources establish the topic is real and describe it accurately enough
    that a listener would not be misled. Minor wording differences, extra detail in the
    sources, or a slightly punchier phrasing are all still SUPPORTED. This is the normal,
    expected verdict for a well-sourced item. Do not withhold it for trivial imprecision.

"partial" — the thing is real but the stated framing would actively mislead someone:
    a wrong causal claim, a mischaracterised mechanism, a wrong category
    (e.g. calling an agency report a court "ruling"), a materially wrong number,
    or a claim of significance the sources contradict. Supply corrected_framing.

"unsupported" — genuine fabrication: the thing does not appear to exist, or the central
    claim is flatly contradicted.

CALIBRATION EXAMPLES

Topic: "GitHub launched stacked pull requests in public preview"
Sources: GitHub changelog announcing exactly that, plus coverage.
-> supported. Accurately described. Do NOT downgrade to partial just because the
   sources add detail the topic omits.

Topic: "KernelScript is a DSL for eBPF that compiles to C"
Sources: the arXiv paper describing precisely this.
-> supported.

Topic: "TurboFieldfare runs Gemma 4 26B in 2 GB of RAM"
Sources: the project runs a 26B-A4B mixture-of-experts variant, keeping ~1.35 GB
resident and streaming the rest from SSD.
-> partial. The headline number is real but the mechanism is misrepresented; a
   listener would conclude something false about what fits in memory.

Topic: "The US Copyright Office ruled in January 2025 that AI code cannot be copyrighted"
Sources: the Office published a *report* in Jan 2025 concluding wholly AI-generated
output lacks human authorship, assessed case by case.
-> partial. Right date, right substance, wrong category ("ruled" implies a court) and
   wrong absoluteness ("cannot be" vs case-by-case).

Topic: "Humidity degrades Apple Silicon NPU inference quality"
Sources: nothing supports this; thermal behaviour is unrelated.
-> unsupported.

A steady diet of "partial" for everything is a failure. If sources back the topic,
say supported."""


# --------------------------------------------------------------------------
# Search + fetch
# --------------------------------------------------------------------------

def generate_queries(topic: str, angle: str, n: int = 4) -> list[str]:
    user = f"""Topic: {topic}
Angle: {angle}

Generate {n} web search queries to research this properly. Mix:
- one that would find the primary/official source (docs, release notes, the paper itself)
- one specific/technical for depth
- one for context or history
- one for criticism, limitations, or skeptical takes

Respond as JSON: {{"queries": ["...", "..."]}}"""
    result = llm_json(QUERY_GEN_SYSTEM, user, max_tokens=400, temperature=0.6)
    queries = [q for q in result.get("queries", []) if isinstance(q, str) and q.strip()][:n]
    print(f"[research] {len(queries)} queries", file=sys.stderr)
    return queries


# The free Brave tier is ~1 request/sec. With items researched concurrently the
# old per-loop sleep no longer spaces requests correctly, so throttle globally.
_BRAVE_LOCK = threading.Lock()
_BRAVE_MIN_INTERVAL = 1.1
_brave_last = 0.0


def brave_search(query: str, count: int = 4) -> list[dict]:
    if not BRAVE_API_KEY:
        raise RuntimeError("BRAVE_API_KEY not set")
    global _brave_last
    with _BRAVE_LOCK:
        wait = _BRAVE_MIN_INTERVAL - (time.time() - _brave_last)
        if wait > 0:
            time.sleep(wait)
        _brave_last = time.time()
    r = requests.get(
        "https://api.search.brave.com/res/v1/web/search",
        headers={"X-Subscription-Token": BRAVE_API_KEY, "Accept": "application/json"},
        params={"q": query, "count": count},
        timeout=15,
    )
    r.raise_for_status()
    return [
        {"title": x.get("title", ""), "url": x.get("url", ""), "snippet": x.get("description", "")}
        for x in r.json().get("web", {}).get("results", [])
    ]


def fetch_and_extract(url: str, timeout: int = 15) -> str | None:
    """Fetch and extract article text. Returns None if the page isn't usable."""
    try:
        r = requests.get(url, timeout=timeout, headers={
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
        })
        r.raise_for_status()
        text = trafilatura.extract(r.text, include_comments=False, include_tables=False)
        if not text or len(text) < 600:
            return None
        # Reject obvious consent walls / error pages that pass the length check
        head = text[:400].lower()
        junk = ("enable javascript", "cookies to continue", "access denied",
                "are you a robot", "page not found", "403 forbidden", "subscribe to read")
        if any(j in head for j in junk):
            return None
        return text
    except Exception as e:
        print(f"[research]   skip {url[:70]}: {type(e).__name__}", file=sys.stderr)
    return None


def plan_research(topic: str, angle: str, primary_url: str | None = None) -> dict:
    """Phase 1 (LLM): decide what to search for. Cheap; must run before fetching."""
    return {"topic": topic, "angle": angle, "primary_url": primary_url,
            "queries": generate_queries(topic, angle)}


def collect_sources(plan: dict, label: str = "", per_query: int = 4,
                    max_urls: int = 12) -> list[dict]:
    """Phase 2 (network only): search + fetch. Safe to run for several items at once.

    Split out from the LLM phases so every item's network work can overlap. Run
    per-item and sequentially, four items each waited on their own searches and
    twelve page fetches before the next item started; run together, that wait is
    paid once. No LLM call happens in here.
    """
    seen: set[str] = set()
    ordered: list[dict] = []
    tag = f"[{label}] " if label else ""

    if plan.get("primary_url"):
        seen.add(plan["primary_url"])
        ordered.append({"title": "(primary source)", "url": plan["primary_url"]})

    # Run every query — v2 broke early and silently skipped the last ones.
    for q in plan.get("queries", []):
        try:
            hits = brave_search(q, count=per_query)
        except Exception as e:
            print(f"[research]   {tag}search failed '{q[:40]}': {e}", file=sys.stderr)
            continue
        for h in hits:
            if h["url"] and h["url"] not in seen:
                seen.add(h["url"])
                ordered.append(h)

    to_fetch = ordered[:max_urls]
    sources = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futures = {ex.submit(fetch_and_extract, h["url"]): h for h in to_fetch}
        for fut in as_completed(futures):
            h = futures[fut]
            body = fut.result()
            if body:
                sources.append({"url": h["url"], "title": h["title"], "body": body})

    print(f"[research] {tag}{len(sources)}/{len(to_fetch)} usable sources", file=sys.stderr)
    return sources


def gather_sources(topic: str, angle: str, primary_url: str | None = None,
                   per_query: int = 4, max_urls: int = 12) -> list[dict]:
    """Plan + collect in one call (kept for single-item use)."""
    plan = plan_research(topic, angle, primary_url)
    return collect_sources(plan, per_query=per_query, max_urls=max_urls)


# --------------------------------------------------------------------------
# Verify + synthesize
# --------------------------------------------------------------------------

TIER_LABEL = {0: "PRIMARY SOURCE", 1: "reputable secondary",
              2: "unverified source", 3: "LOW QUALITY — treat with suspicion"}


# Prompt processing runs at a few hundred tokens/sec, so source text is the single
# largest time cost in research: 12 sources at 3500 chars is ~10k tokens, about 40
# seconds of prefill before the model emits anything — paid twice per item. Sources
# are already tier-ranked, so capping the count keeps the best material and drops
# the long tail that contributed least.
VERIFY_MAX_SOURCES, VERIFY_SOURCE_CHARS = 6, 1800
BRIEF_MAX_SOURCES, BRIEF_SOURCE_CHARS = 8, 2500


def _sources_block(sources: list[dict], max_chars: int, max_sources: int | None = None) -> str:
    ranked = rank_sources(sources)
    if max_sources is not None:
        ranked = ranked[:max_sources]
    return "\n\n".join(
        f"### [{TIER_LABEL[source_tier(s['url'])]}] {s['title']}\n"
        f"URL: {s['url']}\n{s['body'][:max_chars]}"
        for s in ranked
    )


def verify(topic: str, angle: str, sources: list[dict]) -> dict:
    """Check whether sources support the topic. Returns {verdict, reason, corrected_framing}."""
    user = f"""CLAIMED TOPIC: {topic}
CLAIMED ANGLE: {angle}

SOURCES:
{_sources_block(sources, VERIFY_SOURCE_CHARS, VERIFY_MAX_SOURCES)}

Do these sources support the claimed topic?

Output JSON:
{{
  "verdict": "supported" | "partial" | "unsupported",
  "reason": "one or two sentences on what the sources do and don't establish",
  "corrected_framing": "if partial, the accurate version of the topic; otherwise null"
}}"""
    result = llm_json(VERIFY_SYSTEM, user, max_tokens=600, temperature=0.2)

    # The model occasionally returns a list, a scalar, or a nested wrapper.
    # Normalise rather than crashing mid-episode.
    if isinstance(result, list):
        result = next((x for x in result if isinstance(x, dict)), {})
    if not isinstance(result, dict):
        result = {}
    if "verdict" not in result:
        nested = next((v for v in result.values()
                       if isinstance(v, dict) and "verdict" in v), None)
        if nested:
            result = nested

    verdict = str(result.get("verdict", "")).lower().strip()
    if verdict not in ("supported", "partial", "unsupported"):
        verdict = "partial"  # unknown verdict → treat cautiously
    result = dict(result)
    result["verdict"] = verdict
    return result


def synthesize_brief(topic: str, angle: str, sources: list[dict],
                     max_source_chars: int = BRIEF_SOURCE_CHARS) -> str:
    if not sources:
        raise ResearchRejected("no sources")
    user = f"""Topic: {topic}
Angle: {angle}

SOURCES:
{_sources_block(sources, max_source_chars, BRIEF_MAX_SOURCES)}

Write a research brief of about 500-800 words for a podcast segment on this.
Ground every claim in the sources above. Where they're thin, say so.
Flowing prose, no bullet lists."""
    brief = llm_chat(BRIEF_SYSTEM, user, max_tokens=2400, temperature=0.4)
    print(f"[research] brief: {len(brief)} chars", file=sys.stderr)
    return brief


def analyse_sources(topic: str, angle: str, sources: list[dict]) -> dict:
    """Phase 3 (LLM): verify, then synthesise the brief. Sources already fetched."""
    if len(sources) < 2:
        raise ResearchRejected(f"only {len(sources)} usable source(s)")

    v = verify(topic, angle, sources)
    print(f"[research] verdict: {v['verdict']} — {v.get('reason','')[:140]}", file=sys.stderr)

    if v["verdict"] == "unsupported":
        raise ResearchRejected(f"unsupported: {v.get('reason','')}")

    effective_topic = topic
    if v["verdict"] == "partial" and v.get("corrected_framing"):
        effective_topic = v["corrected_framing"]
        print(f"[research] reframed -> {effective_topic[:120]}", file=sys.stderr)

    brief = synthesize_brief(effective_topic, angle, sources)
    return {
        "brief": brief,
        "verdict": v["verdict"],
        "reason": v.get("reason", ""),
        "corrected_framing": v.get("corrected_framing"),
        "effective_topic": effective_topic,
        "source_urls": [s["url"] for s in sources],
    }


def do_research(topic: str, angle: str, primary_url: str | None = None) -> dict:
    """Plan -> collect -> analyse, for a single item.

    Raises ResearchRejected if the item can't be supported.
    """
    sources = gather_sources(topic, angle, primary_url=primary_url)
    return analyse_sources(topic, angle, sources)
