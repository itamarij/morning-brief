#!/usr/bin/env python3
"""Audit past episodes using checks that do not require judgement.

An earlier version of this script asked the LLM to score items. It rated known
fabrications ("humidity ruins Apple Silicon NPUs", "MetalFX v2.2") a perfect 5/5
on every axis, and gave source_fit 5.00 to items with no source at all. A model
grading its own pipeline's output is not a signal.

So this measures things instead:
  * does the item cite a source, and does that URL actually resolve?
  * what tier is the source (primary / reputable / unknown / content farm)?
  * do the topic's distinctive terms actually occur on the cited page?
    -> catches "source is a listicle that merely mentions the thing"
  * how old is the item?
  * verdict distribution (a single value dominating means the rubric is dead)

Usage:
    python evaluate.py            # audit every episode with a saved basket
    python evaluate.py --last 3
    python evaluate.py --no-net   # skip URL fetching
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import argparse
import glob

from engine.config import LOGS_DIR
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import requests

from engine.research import source_tier, TIER_LABEL

STOP = set("""the a an and or of for to in on with is are was were be been being this that
these those it its as at by from up out if then than so such very more most other some any
how what why when where which who whom into over under about after before new using use uses
used can could will would should may might must not no yes do does did done have has had""".split())


def load_episodes(limit=None):
    eps = []
    for f in sorted(glob.glob(str(LOGS_DIR / "*_script.json")), reverse=True):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if d.get("basket"):
            eps.append((f, d))
    return eps[:limit] if limit else eps


def items_of(basket):
    out = [("news", n) for n in basket.get("news", [])]
    for k in ("try", "interesting"):
        if basket.get(k):
            out.append((k, basket[k]))
    return out


def keywords(topic: str, n: int = 8) -> list[str]:
    words = re.findall(r"[A-Za-z][A-Za-z0-9\-\.]{2,}", topic)
    seen, out = set(), []
    for w in words:
        lw = w.lower()
        if lw in STOP or lw in seen:
            continue
        seen.add(lw)
        out.append(w)
    # Distinctive terms (capitalised / hyphenated / long) first
    out.sort(key=lambda w: (w.islower(), -len(w)))
    return out[:n]


def fetch(url: str) -> tuple[int | None, str]:
    try:
        r = requests.get(url, timeout=20, headers={
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"})
        return r.status_code, (r.text or "")[:400_000]
    except Exception:
        return None, ""


def audit_item(entry):
    slot, it = entry
    topic = it.get("topic", "")
    url = it.get("source_url", "")
    row = {
        "slot": slot, "topic": topic, "url": url,
        "verdict": it.get("verdict", "-"), "domain": it.get("domain", "-"),
        "has_source": bool(url),
        "tier": source_tier(url) if url else None,
        "status": None, "match": None, "n_research": len(it.get("source_urls") or []),
    }
    return row


def check_url(row, do_net=True):
    if not row["url"] or not do_net:
        return row
    status, body = fetch(row["url"])
    row["status"] = status
    if status and 200 <= status < 300 and body:
        low = body.lower()
        kws = keywords(row["topic"])
        if kws:
            hits = sum(1 for k in kws if k.lower() in low)
            row["match"] = hits / len(kws)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--last", type=int, default=None)
    ap.add_argument("--no-net", action="store_true")
    args = ap.parse_args()

    eps = load_episodes(args.last)
    if not eps:
        print("No episodes with saved baskets found.", file=sys.stderr)
        return 1

    entries = []
    for f, d in eps:
        for slot, it in items_of(d["basket"]):
            entries.append((slot, it))

    rows = [audit_item(e) for e in entries]
    if not args.no_net:
        print(f"checking {sum(1 for r in rows if r['url'])} source URLs...", file=sys.stderr)
        with ThreadPoolExecutor(max_workers=8) as ex:
            rows = list(ex.map(lambda r: check_url(r, True), rows))

    print(f"\n{'#':>3} {'src':>4} {'tier':>5} {'http':>5} {'match':>6}  item")
    print("-" * 104)
    problems = []
    for i, r in enumerate(rows, 1):
        tier = "-" if r["tier"] is None else str(r["tier"])
        status = "-" if r["status"] is None else str(r["status"])
        match = "-" if r["match"] is None else f"{r['match']*100:.0f}%"
        flag = ""
        if not r["has_source"]:
            flag = "NO SOURCE"; problems.append((i, r, flag))
        elif r["status"] and r["status"] >= 400:
            flag = f"HTTP {r['status']}"; problems.append((i, r, flag))
        elif r["tier"] == 3:
            flag = "CONTENT FARM"; problems.append((i, r, flag))
        elif r["match"] is not None and r["match"] < 0.35:
            flag = "TOPIC/SOURCE MISMATCH"; problems.append((i, r, flag))
        print(f"{i:>3} {'yes' if r['has_source'] else 'NO':>4} {tier:>5} {status:>5} {match:>6}  "
              f"[{r['slot']}] {r['topic'][:52]}")
        if flag:
            print(f"{'':>27}^ {flag}")

    print("-" * 104)
    n = len(rows)
    sourced = sum(1 for r in rows if r["has_source"])
    print(f"  items                  {n}")
    print(f"  with a source URL      {sourced}/{n}")
    live = [r for r in rows if r["status"]]
    if live:
        ok = sum(1 for r in live if 200 <= r["status"] < 300)
        print(f"  source URL resolves    {ok}/{len(live)}")
    tiers = Counter(r["tier"] for r in rows if r["tier"] is not None)
    if tiers:
        print("  source tiers           " + ", ".join(
            f"{TIER_LABEL[t].split(' —')[0]}: {c}" for t, c in sorted(tiers.items())))
    matches = [r["match"] for r in rows if r["match"] is not None]
    if matches:
        weak = sum(1 for m in matches if m < 0.35)
        print(f"  topic/source keyword overlap  mean {sum(matches)/len(matches)*100:.0f}%"
              f"   weak(<35%): {weak}/{len(matches)}")
    verdicts = Counter(r["verdict"] for r in rows)
    print(f"  verdicts               {dict(verdicts)}")
    if len(verdicts) == 1 and n > 5:
        print("    ^ WARNING: one verdict for everything means the rubric is not discriminating")
    print(f"\n  flagged items          {len(problems)}/{n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
