"""Real-source feed fetching.

This module exists to solve the single biggest failure mode of the pipeline:
if the selector is asked to "pick news" with nothing but a profile to go on,
it invents plausible-sounding but fake stories. Every downstream stage then
treats the fabrication as a premise to support.

So: fetch real, dated, linkable items FIRST. The selector may then only choose
from things that demonstrably exist.

All sources here are keyless public APIs except Brave (already configured).
"""
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from xml.etree import ElementTree

import requests

from .config import BRAVE_API_KEY

UA = {"User-Agent": "morning-show/1.0 (personal podcast generator)"}
HTTP_TIMEOUT = 20


# --------------------------------------------------------------------------
# Hacker News  (Algolia API — keyless)
# --------------------------------------------------------------------------

def fetch_hn(limit: int = 30, days: int = 4, min_points: int = 80) -> list[dict]:
    """Recent high-signal HN front-page stories."""
    since = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp())
    url = "https://hn.algolia.com/api/v1/search"
    params = {
        "tags": "story",
        "numericFilters": f"created_at_i>{since},points>{min_points}",
        "hitsPerPage": limit,
    }
    out = []
    try:
        r = requests.get(url, params=params, headers=UA, timeout=HTTP_TIMEOUT)
        r.raise_for_status()
        for h in r.json().get("hits", []):
            link = h.get("url") or f"https://news.ycombinator.com/item?id={h.get('objectID')}"
            out.append({
                "source": "hackernews",
                "title": (h.get("title") or "").strip(),
                "url": link,
                "date": (h.get("created_at") or "")[:10],
                "signal": f"{h.get('points', 0)} points, {h.get('num_comments', 0)} comments",
                "summary": "",
            })
    except Exception as e:
        print(f"[feeds] HN failed: {e}", file=sys.stderr)
    return [x for x in out if x["title"]]


# --------------------------------------------------------------------------
# arXiv  (Atom API — keyless)
# --------------------------------------------------------------------------

_ARXIV_NS = {"a": "http://www.w3.org/2005/Atom",
             "arxiv": "http://arxiv.org/schemas/atom"}


def fetch_arxiv(categories: list[str], per_cat: int = 6, days: int = 10) -> list[dict]:
    """Recent papers from the given arXiv categories.

    One OR'd query rather than one request per category. Four back-to-back
    requests reliably tripped arXiv's rate limiter, and once it starts returning
    429 it keeps doing so for a while — a run lost every paper, which silently
    removes the whole research-paper pool from selection and makes a thin episode
    much more likely. Retrying in-run only burned two minutes without recovering,
    so the fix is to ask once instead of asking again.
    """
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    out = []
    query = "+OR+".join(f"cat:{c}" for c in categories)
    try:
        r = requests.get(
            "https://export.arxiv.org/api/query"
            f"?search_query={query}&sortBy=submittedDate&sortOrder=descending"
            f"&max_results={per_cat * len(categories)}",
            headers=UA, timeout=HTTP_TIMEOUT,
        )
        r.raise_for_status()
        root = ElementTree.fromstring(r.text)
        for entry in root.findall("a:entry", _ARXIV_NS):
            title = (entry.findtext("a:title", "", _ARXIV_NS) or "").strip()
            link = (entry.findtext("a:id", "", _ARXIV_NS) or "").strip()
            pub = (entry.findtext("a:published", "", _ARXIV_NS) or "").strip()
            summary = re.sub(r"\s+", " ", entry.findtext("a:summary", "", _ARXIV_NS) or "").strip()
            prim = entry.find("arxiv:primary_category", _ARXIV_NS)
            cat = prim.get("term") if prim is not None else "arxiv"
            try:
                if datetime.fromisoformat(pub.replace("Z", "+00:00")) < cutoff:
                    continue
            except ValueError:
                pass
            out.append({
                "source": f"arxiv:{cat}",
                "title": re.sub(r"\s+", " ", title),
                "url": link,
                "date": pub[:10],
                "signal": f"arXiv {cat}",
                "summary": summary[:600],
            })
    except Exception as e:
        print(f"[feeds] arxiv failed: {e}", file=sys.stderr)
    return out


# --------------------------------------------------------------------------
# GitHub  (search API — keyless at low volume)
# --------------------------------------------------------------------------

def fetch_github_trending(limit: int = 15, days: int = 30, min_stars: int = 150) -> list[dict]:
    """Recently created repos gaining traction — a good 'worth trying' source."""
    since = (datetime.now(timezone.utc) - timedelta(days=days)).date().isoformat()
    out = []
    try:
        r = requests.get(
            "https://api.github.com/search/repositories",
            params={
                "q": f"created:>{since} stars:>{min_stars}",
                "sort": "stars", "order": "desc", "per_page": limit,
            },
            headers={**UA, "Accept": "application/vnd.github+json"},
            timeout=HTTP_TIMEOUT,
        )
        r.raise_for_status()
        for repo in r.json().get("items", []):
            out.append({
                "source": "github",
                "title": f"{repo.get('full_name')} — {repo.get('description') or 'no description'}",
                "url": repo.get("html_url", ""),
                "date": (repo.get("created_at") or "")[:10],
                "signal": f"{repo.get('stargazers_count', 0)} stars, {repo.get('language') or 'n/a'}",
                "summary": (repo.get("description") or "")[:400],
            })
    except Exception as e:
        print(f"[feeds] github failed: {e}", file=sys.stderr)
    return out


# --------------------------------------------------------------------------
# Brave news  (for industry / career signal, which has no good free feed)
# --------------------------------------------------------------------------

def fetch_brave_news(queries: list[str], per_query: int = 5) -> list[dict]:
    if not BRAVE_API_KEY:
        return []
    out = []
    for q in queries:
        try:
            r = requests.get(
                "https://api.search.brave.com/res/v1/news/search",
                headers={"X-Subscription-Token": BRAVE_API_KEY, "Accept": "application/json"},
                params={"q": q, "count": per_query, "freshness": "pw"},  # past week
                timeout=HTTP_TIMEOUT,
            )
            r.raise_for_status()
            for item in r.json().get("results", []):
                out.append({
                    "source": "news",
                    "title": (item.get("title") or "").strip(),
                    "url": item.get("url", ""),
                    "date": (item.get("page_age") or "")[:10],
                    "signal": item.get("meta_url", {}).get("hostname", "news"),
                    "summary": (item.get("description") or "")[:400],
                })
            time.sleep(1.1)  # brave free tier is ~1 rps
        except Exception as e:
            print(f"[feeds] brave news '{q}' failed: {e}", file=sys.stderr)
    return [x for x in out if x["title"]]


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------

ARXIV_CATEGORIES = [
    "cs.LG",  # machine learning
    "cs.DC",  # distributed / parallel computing
    "cs.DS",  # data structures & algorithms
    "cs.OS",  # operating systems
]

INDUSTRY_QUERIES = [
    "software engineering internship hiring trends",
    "tech industry job market engineers",
]


def gather_candidates(max_items: int = 70) -> list[dict]:
    """Fetch from every source in parallel and return a deduped candidate list."""
    print("[feeds] fetching real sources...", file=sys.stderr)
    # arXiv is deliberately absent. It was 34% of the pool and put a specialist
    # paper into a NEWS slot in three of three sampled baskets: cyber-financial
    # contagion modelling, an enterprise AI measurement protocol, stencil
    # computation for HPC. The profile's relevance test rejects exactly that
    # ("specialist research requiring graduate background", "the interesting
    # content is a proof or heavy formalism") and the listener's own feedback
    # said the show was too technical to follow. A third of the menu was food
    # they had already said they could not eat.
    #
    # The profile does still ask for roughly one ML-research item, and this does
    # not abandon that. Papers worth discussing reach Hacker News with real
    # argument attached, and that is a far better relevance filter than the raw
    # submission firehose. fetch_arxiv() is kept, unused, for when a better
    # filter exists than "it was submitted recently".
    jobs = {
        "hn": lambda: fetch_hn(),
        "github": lambda: fetch_github_trending(),
        "news": lambda: fetch_brave_news(INDUSTRY_QUERIES),
    }
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futures = {name: ex.submit(fn) for name, fn in jobs.items()}
        for name, fut in futures.items():
            try:
                got = fut.result()
                print(f"[feeds]   {name}: {len(got)} items", file=sys.stderr)
                results.extend(got)
            except Exception as e:
                print(f"[feeds]   {name}: FAILED {e}", file=sys.stderr)

    # Dedupe by URL, then by normalized title
    seen_url, seen_title, deduped = set(), set(), []
    for item in results:
        u = item.get("url", "")
        t = re.sub(r"\W+", "", item.get("title", "").lower())[:80]
        if not u or u in seen_url or t in seen_title:
            continue
        # Drop hosts with no extractable article text. These enrich to nothing, so
        # the selector would be choosing from a bare headline — the exact failure
        # that stage-2 content fetching exists to prevent.
        if any(d in u.lower() for d in _UNREADABLE_DOMAINS):
            continue
        seen_url.add(u)
        seen_title.add(t)
        deduped.append(item)

    print(f"[feeds] {len(deduped)} unique candidates", file=sys.stderr)
    return deduped[:max_items]


# Sites that publish news. The archive pool exists to find essays, deep dives and
# retrospectives — old *news* is the one thing it must not surface, since a
# two-year-old news story is simply wrong rather than timeless.
_NEWSY_DOMAINS = (
    "nytimes", "bloomberg", "reuters", "techcrunch", "theverge", "cnbc", "wsj.com",
    "businessinsider", "cnn.com", "bbc.co", "forbes", "wired.com", "arstechnica",
    "theguardian", "ft.com", "axios", "washingtonpost", "vice.com", "engadget",
    "venturebeat", "apnews", "npr.org", "politico", "cnet.com",
)

# Titles that describe a dated event rather than an idea. Domain filtering alone
# let "Charlie Kirk killed at event in Utah" into the lateral pool — a two-year-old
# breaking-news story about a real person's death is the worst possible outcome for
# a slot meant to surface timeless essays, both because it is stale and because the
# hosts would be narrating a killing as a curiosity. Essays survive their news cycle;
# event reports do not.
_EVENT_TITLE_RE = re.compile(
    r"\b("
    r"killed|kills|dies|died|death of|dead at|obituary|shot|shooting|stabb|murder|"
    r"arrested|indicted|convicted|charged with|lawsuit|sues|sued|"
    r"resigns?|resigned|steps down|stepping down|fired|laid off|layoffs?|"
    r"acquires|acquired|acquisition|merger|ipo|raises \$|funding round|valuation|"
    r"announces|announcing|introducing|launches|launching|now available|"
    r"released today|is out|ships|shipping|"
    r"earthquake|hurricane|wildfire|outage|breach|hacked|ransomware"
    r")\b",
    re.IGNORECASE,
)


# Hosts whose pages carry no extractable article text. A candidate from one of
# these enriches to nothing, so the selector picks it from the headline alone and
# the segment ends up with no research behind it.
_UNREADABLE_DOMAINS = (
    "twitter.com", "x.com", "t.co", "youtube.com", "youtu.be", "reddit.com",
    "linkedin.com", "facebook.com", "instagram.com", "tiktok.com",
    "news.ycombinator.com", "threads.net", "mastodon.social", "bsky.app",
)


def fetch_hn_archive(limit: int = 25, min_days: int = 180, max_days: int = 1825,
                     n_bands: int = 3) -> list[dict]:
    """High-signal HN posts from the *past*, for the lateral 'interesting' slot only.

    Deliberately a separate pool from gather_candidates(): news and 'worth trying'
    must stay fresh, and letting archive material into that list would put
    year-old claims on air as current. Nothing here is ever offered for those slots.

    Points are sampled in mid-range bands rather than taken from the top. The
    highest-scoring HN posts of any period are dominated by breaking news spikes
    (an acquisition, a security incident, an obituary), which is exactly the wrong
    material here. The 300-1200 range is where the essays and deep dives live.
    Bands are randomised so different slices surface on different days.
    """
    now = datetime.now(timezone.utc)
    lo_ts = int((now - timedelta(days=max_days)).timestamp())
    hi_ts = int((now - timedelta(days=min_days)).timestamp())

    seen, out = set(), []
    for _ in range(n_bands):
        hi_pts = random.randint(450, 1200)
        lo_pts = max(250, hi_pts - random.randint(150, 400))
        params = {
            "tags": "story",
            "numericFilters": (f"created_at_i>{lo_ts},created_at_i<{hi_ts},"
                               f"points>{lo_pts},points<{hi_pts}"),
            "hitsPerPage": 40,
        }
        try:
            r = requests.get("https://hn.algolia.com/api/v1/search", params=params,
                             headers=UA, timeout=HTTP_TIMEOUT)
            r.raise_for_status()
            hits = r.json().get("hits", [])
        except Exception as e:
            print(f"[feeds] HN archive band failed: {e}", file=sys.stderr)
            continue

        for h in hits:
            link = h.get("url")
            title = (h.get("title") or "").strip()
            if not link or not title or link in seen:
                continue
            low = link.lower()
            if any(d in low for d in _NEWSY_DOMAINS) or any(d in low for d in _UNREADABLE_DOMAINS):
                continue
            if _EVENT_TITLE_RE.search(title):
                continue
            seen.add(link)
            created = (h.get("created_at") or "")[:10]
            out.append({
                "source": "hn-archive",
                "title": title,
                "url": link,
                "date": created,
                "signal": f"{h.get('points', 0)} points, posted {created[:4]}",
                "summary": "",
            })

    random.shuffle(out)
    out = out[:limit]
    print(f"[feeds]   hn-archive: {len(out)} lateral candidates", file=sys.stderr)
    return out


def format_candidates(items: list[dict], with_content: bool = False,
                      prefix: str = "") -> str:
    """Render the candidate list for the selector prompt."""
    lines = []
    for i, it in enumerate(items, 1):
        line = f"[{prefix}{i}] ({it['source']}, {it.get('date','?')}) {it['title']}"
        if it.get("signal"):
            line += f"  <{it['signal']}>"
        line += f"\n     URL: {it['url']}"
        if it.get("summary"):
            line += f"\n     {it['summary'][:300]}"
        if with_content and it.get("content"):
            line += f"\n     ACTUAL CONTENT: {it['content']}"
        lines.append(line)
    return "\n".join(lines)


def enrich_candidates(items: list[dict], max_chars: int = 1600) -> list[dict]:
    """Fetch the real page text for a shortlist of candidates.

    Without this the selector only sees a headline and invents what the article
    says — e.g. reading an HN post titled "Elevators" (disk scheduling) as being
    about distributed locking. Grounding the pick in actual content prevents that.
    """
    import trafilatura

    def _grab(item: dict) -> dict:
        try:
            r = requests.get(item["url"], timeout=HTTP_TIMEOUT, headers={
                "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
            })
            r.raise_for_status()
            text = trafilatura.extract(r.text, include_comments=False, include_tables=False)
            if text and len(text) > 200:
                item["content"] = re.sub(r"\s+", " ", text)[:max_chars]
        except Exception as e:
            print(f"[feeds]   enrich skip {item['url'][:60]}: {type(e).__name__}", file=sys.stderr)
        return item

    print(f"[feeds] enriching {len(items)} shortlisted candidates...", file=sys.stderr)
    with ThreadPoolExecutor(max_workers=8) as ex:
        enriched = list(ex.map(_grab, items))
    got = sum(1 for i in enriched if i.get("content"))
    print(f"[feeds] got real content for {got}/{len(enriched)}", file=sys.stderr)
    return enriched
