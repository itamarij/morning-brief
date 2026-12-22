#!/usr/bin/env python3
"""Main orchestrator: generate today's morning-brief episode end-to-end.

Steps:
  1. selector.pick_basket()     → news/try/interesting basket
  2. research.do_research()     → research brief per item
  3. scriptwriter.write_script()→ segmented 2-host script
  4. tts.render_script()        → wav file in episodes/
  5. log to coverage_log.md
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from engine.config import (
    EPISODES_DIR, LOGS_DIR, EPISODE_PROFILES, DEFAULT_PROFILE, episode_date,
)
from engine.selector import pick_basket, log_covered, basket_title
from engine.research import (
    plan_research, collect_sources, analyse_sources, ResearchRejected,
)
from engine.scriptwriter import write_script, items_missing_from_script
from engine.factcheck import factcheck_script
from engine.tts import render_script
from engine.shownotes import write_notes
from engine.interview import ingest_inbox
from engine.digest import digest_feedback


def _slug(text: str, max_len: int = 60) -> str:
    s = re.sub(r"[^\w\s-]", "", text.lower())
    s = re.sub(r"[\s_-]+", "-", s).strip("-")
    return s[:max_len]


def _analyse_item(item: dict, label: str, sources: list) -> bool:
    """Verify + brief one item in place, from already-fetched sources.

    Returns False if it should be dropped. An item that can't be verified is
    DROPPED, never faked. v2 substituted a placeholder brief on failure, which
    the scriptwriter then narrated as fact.
    """
    try:
        res = analyse_sources(item.get("topic", ""), item.get("angle", ""), sources)
    except ResearchRejected as e:
        print(f"[main] DROPPING {label} — {e}", file=sys.stderr)
        return False
    except Exception as e:
        print(f"[main] DROPPING {label} — research error: {type(e).__name__}: {e}", file=sys.stderr)
        return False

    item["brief"] = res["brief"]
    item["verdict"] = res["verdict"]
    item["source_urls"] = res["source_urls"]
    if res.get("corrected_framing"):
        item["topic"] = res["effective_topic"]
        print(f"[main] {label} reframed after verification", file=sys.stderr)
    return True


def _research_basket(basket: dict) -> dict:
    """Research every item; drop any that fail verification.

    Three phases rather than one loop per item. The network work (searches plus
    a dozen page fetches each) is the part that parallelises, so it runs for all
    items at once in phase 2; the LLM phases stay sequential because they share
    one GPU and would only contend.
    """
    labelled = [(item, f"news {i}") for i, item in enumerate(basket.get("news", []), 1)]
    if basket.get("try"):
        labelled.append((basket["try"], "try"))
    if basket.get("interesting"):
        labelled.append((basket["interesting"], "interesting"))
    if not labelled:
        return basket

    # Phase 1 (LLM, sequential): what to search for.
    plans = {}
    for item, label in labelled:
        print(f"\n--- planning {label}: {item.get('topic','')[:70]}", file=sys.stderr)
        try:
            plans[label] = plan_research(item.get("topic", ""), item.get("angle", ""),
                                         primary_url=item.get("source_url"))
        except Exception as e:
            print(f"[main] DROPPING {label} — query planning failed: "
                  f"{type(e).__name__}: {e}", file=sys.stderr)

    # Phase 2 (network, concurrent): search + fetch for every item together.
    print(f"\n[main] fetching sources for {len(plans)} item(s) concurrently...", file=sys.stderr)
    t0 = time.time()
    fetched: dict[str, list] = {}
    with ThreadPoolExecutor(max_workers=max(1, len(plans))) as ex:
        futures = {ex.submit(collect_sources, p, label): label
                   for label, p in plans.items()}
        for fut in as_completed(futures):
            label = futures[fut]
            try:
                fetched[label] = fut.result()
            except Exception as e:
                print(f"[main] source collection failed for {label}: "
                      f"{type(e).__name__}: {e}", file=sys.stderr)
                fetched[label] = []
    print(f"[main] sources gathered in {time.time()-t0:.0f}s", file=sys.stderr)

    # Phase 3 (LLM, sequential): verify + brief.
    kept_news, keep_try, keep_interesting = [], False, False
    for item, label in labelled:
        if label not in fetched:
            continue
        print(f"\n--- verifying {label}: {item.get('topic','')[:70]}", file=sys.stderr)
        if not _analyse_item(item, label, fetched[label]):
            continue
        if label.startswith("news"):
            kept_news.append(item)
        elif label == "try":
            keep_try = True
        else:
            keep_interesting = True

    basket["news"] = kept_news
    if not keep_try:
        basket.pop("try", None)
    if not keep_interesting:
        basket.pop("interesting", None)

    remaining = len(basket.get("news", [])) + bool(basket.get("try")) + bool(basket.get("interesting"))
    print(f"\n[main] {remaining} item(s) survived verification", file=sys.stderr)
    return basket


def _count_items(basket: dict) -> int:
    return (len(basket.get("news", []))
            + bool(basket.get("try")) + bool(basket.get("interesting")))


def _top_up_basket(basket: dict, prof: dict, min_items: int) -> dict:
    """Fetch extra news items when too few survived verification.

    Only the news slots are topped up: 'try' needs something runnable and
    'interesting' comes from the archive pool, so neither is reliably refillable
    on demand. Already-covered items are filtered by the selector, and the picks
    that already survived are logged before this runs, so the top-up naturally
    avoids duplicating them.
    """
    need = min_items - _count_items(basket)
    print(f"\n=== 2b. TOPPING UP ({_count_items(basket)} item(s) survived, "
          f"want {min_items}) ===", file=sys.stderr)
    try:
        extra = pick_basket(n_news=need + 1, include_try=False, include_interesting=False)
    except RuntimeError as e:
        print(f"[main] top-up selection failed: {e}", file=sys.stderr)
        return basket

    have = {n.get("source_url") for n in basket.get("news", [])}
    fresh = [n for n in extra.get("news", []) if n.get("source_url") not in have]
    if not fresh:
        print("[main] top-up found nothing new", file=sys.stderr)
        return basket

    extra_basket = _research_basket({"news": fresh})
    added = extra_basket.get("news", [])[:need]
    if added:
        basket["news"] = basket.get("news", []) + added
        for n in added:
            print(f"[main] topped up with: {n.get('topic','')[:70]}", file=sys.stderr)
        # Coverage is logged by the caller once the final basket is settled —
        # logging here too would record every topped-up item twice.
    else:
        print("[main] top-up items also failed verification", file=sys.stderr)
    return basket


def _build_verified_basket(prof: dict, max_attempts: int = 2) -> dict:
    """Pick and verify a basket, re-picking once if everything gets rejected.

    Verification rejecting every item is a signal the selector had a bad morning,
    not a reason to abandon the episode.
    """
    last_err = None
    for attempt in range(1, max_attempts + 1):
        print(f"\n=== 1. EDITORIAL SELECTOR (attempt {attempt}/{max_attempts}) ===", file=sys.stderr)
        try:
            basket = pick_basket(
                n_news=prof["n_news"],
                include_try=prof["include_try"],
                include_interesting=prof["include_interesting"],
            )
        except RuntimeError as e:
            # e.g. every pick failed the topic/source coherence check. Retry with
            # a fresh selection rather than aborting the episode.
            last_err = str(e)
            print(f"[main] selection failed: {e}", file=sys.stderr)
            continue
        print("\n=== 2. RESEARCH + VERIFICATION ===", file=sys.stderr)
        basket = _research_basket(basket)
        survived = _count_items(basket)

        # Attrition is the real cause of thin episodes: over one week surviving
        # items fell 5, 4, 4, 4, 3, 3, 2, and a 2-item episode has no way to reach
        # a sensible runtime except by padding. Top up the missing news slots
        # rather than accepting a short show or re-rolling the whole basket —
        # this costs nothing on runs where enough items survive.
        min_items = prof.get("min_items", 1)
        if survived and survived < min_items:
            basket = _top_up_basket(basket, prof, min_items)
            survived = _count_items(basket)

        if survived:
            # Record the picks as soon as they survive verification, not after
            # TTS. A run that dies (or is Ctrl+C'd) between here and the end used
            # to leave its picks unlogged and therefore re-pickable tomorrow,
            # which is part of how the same items aired four days running. The
            # trade is that an abandoned run still burns its items — correct,
            # since the point is to keep moving to fresh material.
            log_covered(basket)
            return basket
        last_err = "every item failed verification"
        print(f"[main] attempt {attempt} produced nothing verifiable; re-picking", file=sys.stderr)

    raise RuntimeError(
        f"Could not assemble a verifiable episode after {max_attempts} attempts ({last_err}). "
        "Nothing truthful to build from — better to ship no episode than a fabricated one."
    )


def main():
    ap = argparse.ArgumentParser(description="Generate a morning-brief episode.")
    ap.add_argument("--short", action="store_true",
                    help="Fast test episode: 1 news item + 1 tool tip, ~700 words.")
    ap.add_argument("--profile", choices=sorted(EPISODE_PROFILES), default=None,
                    help=f"Episode length profile (default: {DEFAULT_PROFILE}).")
    args = ap.parse_args()

    name = args.profile or ("short" if args.short else DEFAULT_PROFILE)
    prof = EPISODE_PROFILES[name]

    t_start = time.time()
    today = episode_date().isoformat()   # the day you'll hear it, not today
    print(f"[main] profile={name} "
          f"(news={prof['n_news']}, try={prof['include_try']}, "
          f"interesting={prof['include_interesting']}, ~{prof['target_words']}w)", file=sys.stderr)

    # 0. Feedback, before selection. The selector reads feedback_log.md, so
    # anything left on the phone since the last run has to be transcribed and
    # filed BEFORE the basket is picked, or it only lands in tomorrow's episode.
    # A failure here must never take down the episode.
    print("\n=== 0. FEEDBACK ===", file=sys.stderr)
    try:
        ingest_inbox()
    except Exception as e:
        print(f"[main] feedback ingestion failed ({type(e).__name__}: {e}); "
              f"continuing without it", file=sys.stderr)

    # Fold what they said into the brief before anything reads the brief. A
    # complaint that only ever reached the prompt sat alongside the profile line
    # that caused it, and lost. Editing the source of truth is what stops the
    # same note being given twice.
    try:
        digest_feedback()
    except Exception as e:
        print(f"[main] feedback digest failed ({type(e).__name__}: {e}); "
              f"brief unchanged", file=sys.stderr)

    # 1 + 2. Pick and verify (re-picks once if everything is rejected)
    basket = _build_verified_basket(prof)

    # 3. Script
    print("\n=== 3. SCRIPTWRITER ===", file=sys.stderr)
    script = write_script(basket, target_total_words=prof["target_words"])

    # 3b. Claim-level fact check — catches assertions the writer introduced that
    # item-level verification never saw.
    print("\n=== 3b. FACT CHECK ===", file=sys.stderr)
    script, fc_report = factcheck_script(script, basket)
    if not script:
        raise RuntimeError("Fact-checking removed every segment — nothing truthful left.")

    # Save script for debugging / review
    slug = _slug(basket_title(basket))
    suffix = "" if name == "full" else f"_{name}"
    script_path = LOGS_DIR / f"{today}_{slug}{suffix}_script.json"
    with open(script_path, "w") as f:
        json.dump({"basket": basket, "script": script, "factcheck": fc_report}, f, indent=2)
    print(f"[main] script saved to {script_path}", file=sys.stderr)

    # 4. TTS
    print("\n=== 4. TTS RENDER ===", file=sys.stderr)
    wav_path = EPISODES_DIR / f"{today}_{slug}{suffix}.wav"
    duration = render_script(script, str(wav_path))

    # 5. Show notes (sources). Coverage was logged at verification time.
    # Warn if the notes are about to advertise something the audio never said.
    missing = items_missing_from_script(script, basket)
    if missing:
        print("\n" + "!" * 68, file=sys.stderr)
        print("[main] WARNING: the show notes will list item(s) that do not appear "
              "in the audio:", file=sys.stderr)
        for label, topic in missing:
            print(f"[main]   {label}: {topic[:90]}", file=sys.stderr)
        print("[main] The notes and the episode disagree. Check before publishing.",
              file=sys.stderr)
        print("!" * 68 + "\n", file=sys.stderr)

    notes_path = write_notes(basket, basket_title(basket), wav_path)

    n_sources = sum(len(i.get("source_urls", []) or [])
                    for i in list(basket.get("news", []))
                    + [x for x in (basket.get("try"), basket.get("interesting")) if x])

    elapsed = time.time() - t_start
    print("\n=== DONE ===", file=sys.stderr)
    print(f"Duration: {duration:.1f}s   Wall-clock: {elapsed:.1f}s", file=sys.stderr)
    print(f"Audio:  {wav_path}", file=sys.stderr)
    print(f"Notes:  {notes_path}   ({n_sources} sources)", file=sys.stderr)


if __name__ == "__main__":
    main()
