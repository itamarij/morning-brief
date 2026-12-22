#!/usr/bin/env python3
"""Everything that can be verified without generating an episode.

A full run is ~23 minutes and burns real compute, so it is worth knowing the
pipeline is sound before starting one. This exercises config, every module's
importability, the pure logic in each stage, the safety guards, and the
publish path — and re-checks the specific bugs fixed in this codebase so they
cannot silently regress.

    python tests/preflight.py           # fast checks only
    python tests/preflight.py --slow    # also load the LLM and TTS models
    python tests/preflight.py --net     # also hit the network (feeds, R2)
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import argparse
import json
import shutil
import traceback

PASS, FAIL, SKIP = [], [], []


def check(name):
    def deco(fn):
        def run(*a, **kw):
            try:
                detail = fn(*a, **kw)
                PASS.append((name, detail or ""))
                print(f"  \033[32mPASS\033[0m  {name}" + (f"  — {detail}" if detail else ""))
            except AssertionError as e:
                FAIL.append((name, str(e)))
                print(f"  \033[31mFAIL\033[0m  {name}  — {e}")
            except Exception as e:
                FAIL.append((name, f"{type(e).__name__}: {e}"))
                print(f"  \033[31mFAIL\033[0m  {name}  — {type(e).__name__}: {e}")
                if "-v" in sys.argv:
                    traceback.print_exc()
        return run
    return deco


def section(title):
    print(f"\n\033[1m{title}\033[0m")


# ---------------------------------------------------------------- config ---
@check("config: all paths resolve and required files exist")
def t_paths():
    from engine.config import (PROFILE_PATH, VOICES_DIR, EPISODES_DIR, LOGS_DIR,
                               COVERAGE_LOG, INBOX_DIR, COVER_ART, INTRO_MUSIC)
    missing = [str(p) for p in (PROFILE_PATH, COVER_ART) if not p.exists()]
    assert not missing, f"missing: {missing}"
    # Intro music is optional and user-supplied; the renderer skips it cleanly.
    music = "yes" if INTRO_MUSIC.exists() else "none (optional)"
    for d in (VOICES_DIR, EPISODES_DIR, LOGS_DIR, INBOX_DIR):
        assert d.exists(), f"missing dir {d}"
    return (f"profile {PROFILE_PATH.stat().st_size}B, "
            f"coverage {COVERAGE_LOG.stat().st_size}B, music {music}")


@check("config: secrets present")
def t_secrets():
    from engine.config import BRAVE_API_KEY, FEED_ID
    assert BRAVE_API_KEY, "BRAVE_API_KEY missing — research will fail mid-run"
    assert FEED_ID, "FEED_ID missing"
    return f"brave set, feed id {len(FEED_ID)} chars"


@check("config: hosts valid, exactly two, audio present")
def t_hosts():
    from engine.config import HOST_IDS, VOICE_REFS, VOICE_PERSONAS, N_HOSTS
    assert len(HOST_IDS) == N_HOSTS, f"{len(HOST_IDS)} hosts, need {N_HOSTS}"
    import soundfile as sf
    for h in HOST_IDS:
        p = pathlib.Path(VOICE_REFS[h])
        assert p.exists(), f"{h}: missing {p.name}"
        d = sf.info(str(p)).duration
        assert 3 <= d <= 120, f"{h}: {d:.1f}s clip is unusable"
        assert len(VOICE_PERSONAS[h]) > 30, f"{h}: persona too thin"
    return " + ".join(HOST_IDS)


@check("config: publishing limits sane")
def t_limits():
    from engine.config import MAX_PUBLISHED_GB, KEEP_EPISODES
    assert MAX_PUBLISHED_GB > 0 and KEEP_EPISODES > 0
    return f"cap {MAX_PUBLISHED_GB} GB, keep {KEEP_EPISODES}"


@check("imports: every engine module")
def t_imports():
    mods = ["config","llm","feeds","selector","research","scriptwriter",
            "factcheck","tts","shownotes","feed","interview","net","publish"]
    for m in mods:
        __import__(f"engine.{m}")
    return f"{len(mods)} modules"


# ------------------------------------------------------------ date logic ---
@check("episode_date: evening run dates for the next morning")
def t_date():
    from datetime import datetime
    from engine.config import episode_date
    d = datetime(2026, 10, 5, 21, 30)
    assert episode_date(d).isoformat() == "2026-10-06", "21:30 must produce tomorrow"
    assert episode_date(datetime(2026,10,5,7,30)).isoformat() == "2026-10-05", "catch-up must stay same day"
    assert episode_date(datetime(2026,10,5,0,30)).isoformat() == "2026-10-05", "past midnight must stay same day"
    return "21:30->+1, 07:30->same, 00:30->same"


# ------------------------------------------------- repeat suppression ------
@check("selector: URL normalisation collapses real variants")
def t_urlnorm():
    from engine.selector import _normalize_url as n
    a = n("https://github.com/drumih/turbo-fieldfare")
    for v in ["http://github.com/drumih/turbo-fieldfare",
              "https://www.github.com/drumih/turbo-fieldfare/",
              "https://github.com/drumih/turbo-fieldfare?utm_source=hn"]:
        assert n(v) == a, f"{v} did not normalise to {a}"
    assert n("http://arxiv.org/abs/2607.28591v1") == n("http://arxiv.org/abs/2607.28591v2"), "arxiv versions differ"
    return "scheme/www/query/trailing-slash/arxiv-version"


@check("selector: real coverage log parses and blocks known repeats")
def t_dedup():
    from engine.selector import _parse_coverage, _covered_reason
    urls, kws = _parse_coverage(within_days=100000)
    assert urls, "no URLs parsed from coverage_log"
    hit = _covered_reason({"title":"TurboFieldfare","url":"https://github.com/drumih/turbo-fieldfare"}, urls, kws)
    assert hit, "known repeat not detected"
    fresh = _covered_reason({"title":"Postgres 19 adds incremental view maintenance",
                             "url":"https://postgresql.org/about/news/pg19"}, urls, kws)
    assert not fresh, f"false positive: {fresh}"
    return f"{len(urls)} urls, {len(kws)} topics"


# ------------------------------------------------------- scriptwriter ------
@check("scriptwriter: prompt builds and contains the configured hosts")
def t_prompt():
    from engine.scriptwriter import scriptwriter_system
    from engine.config import HOST_IDS
    s = scriptwriter_system()
    assert "$A" not in s and "$B" not in s, "unsubstituted placeholders"
    for h in HOST_IDS:
        assert h in s, f"{h} missing from prompt"
    return f"{len(s)} chars"


@check("scriptwriter: per-item budget capped so lost items don't inflate segments")
def t_budget():
    from engine.scriptwriter import plan_budget
    from engine.config import MAX_WORDS_PER_ITEM
    two = {"news":[{"topic":"a"}], "interesting":{"topic":"b"}}
    per, total, _ = plan_budget(two, 2900)
    assert per <= MAX_WORDS_PER_ITEM, f"{per} exceeds cap"
    assert total < 2900, "target must shrink with fewer items, not pad"
    four = {"news":[{"topic":"a"},{"topic":"b"}], "try":{"topic":"c"}, "interesting":{"topic":"d"}}
    per4, _, _ = plan_budget(four, 2900)
    assert per4 < per, "more items must mean fewer words each"
    return f"2 items -> {per}w each; 4 items -> {per4}w each"


@check("scriptwriter: segment-bleed detector still catches the real case")
def t_bleed():
    from engine.scriptwriter import strip_foreign_turns
    import glob, copy
    f = "data/logs/2026-08-05_llms-are-currently-undergoing-a-shift-from-centralized-expen_script.json"
    if not pathlib.Path(f).exists():
        raise AssertionError("fixture log missing")
    d = json.load(open(f))
    before = {s["segment"]: len(s["turns"]) for s in d["script"]}
    after = {s["segment"]: len(s["turns"]) for s in strip_foreign_turns(copy.deepcopy(d["script"]), d["basket"])}
    assert after["news"] < before["news"], "known bleed not detected"
    assert after["try"] == before["try"], "try segment wrongly trimmed"
    return f"news {before['news']}->{after['news']} turns, try untouched"


@check("scriptwriter: no false positives across every logged episode")
def t_bleed_fp():
    from engine.scriptwriter import strip_foreign_turns
    import glob, copy
    trimmed = 0
    total = 0
    for f in glob.glob("data/logs/*_script.json"):
        d = json.load(open(f))
        sc = d.get("script") or []
        if not sc or "segment" not in sc[0]:
            continue
        total += 1
        b = {s["segment"]: len(s["turns"]) for s in sc}
        a = {s["segment"]: len(s["turns"]) for s in strip_foreign_turns(copy.deepcopy(sc), d.get("basket", {}))}
        if a != b:
            trimmed += 1
    assert trimmed <= 5, f"{trimmed}/{total} episodes trimmed — too aggressive"
    return f"{trimmed}/{total} episodes flagged"


# ---------------------------------------------------------- factcheck ------
@check("llm: truncated JSON is repaired rather than regenerated")
def t_repair():
    from engine.llm import _repair_truncated_json as R
    got = R('{"segments": [{"segment": "news", "turns": [{"speaker": "A", "text": "done."}, {"speaker": "B", "text": "cut off mid')
    assert got and got["segments"][0]["turns"][0]["text"] == "done.", "did not salvage complete turns"
    assert R('{"a":1}') is None, "complete JSON must not be 'repaired'"
    assert R("no json here") is None, "garbage must not parse"
    return "salvages partial, ignores complete/garbage"


@check("factcheck: agency/court verb misuse detected")
def t_verbs():
    from engine.factcheck import verb_misuse, is_high_risk
    assert verb_misuse("the Copyright Office ruled that AI code cannot be copyrighted")
    assert not verb_misuse("the Ninth Circuit court ruled against the plaintiff")
    assert is_high_risk("the company raised $40M in funding")
    return "agency-ruled caught, real court allowed"


# ----------------------------------------------------------- shownotes -----
@check("shownotes: builds from a basket and renders")
def t_notes():
    from engine.shownotes import build_notes, to_markdown, to_html
    basket = {"news":[{"topic":"T","domain":"dev-tools","verdict":"supported",
                       "source_url":"https://example.com","source_title":"Ex",
                       "source_name":"ex","source_date":"2026-10-05","source_urls":["https://example.com"]}],
              "interesting":{"topic":"I","angle":"why it matters","domain":"local-ai",
                             "verdict":"supported","source_url":"https://example.org",
                             "source_urls":["https://example.org"]},
              "rationale":"r"}
    n = build_notes(basket, "Test", pathlib.Path("x.wav"))
    md, html = to_markdown(n), to_html(n)
    assert "https://example.com" in md and "https://example.com" in html
    anchor = [s for s in n["sections"] if "interesting" in s["section"].lower()][0]["anchor"]
    assert anchor == "why it matters", "interesting item should carry its angle"
    return f"{len(n['sections'])} sections, md {len(md)}B"


# -------------------------------------------------------------- publish ----
@check("publish: local round-trip, cap, and retention")
def t_publish():
    import importlib, os
    os.environ["PUBLISH_BUCKET"] = ""          # force local for this test
    import engine.config as C; importlib.reload(C)
    import engine.publish as P; importlib.reload(P)
    shutil.rmtree(C.LOCAL_PUBLISH_DIR, ignore_errors=True)
    b = P.get_backend()
    tmp = pathlib.Path("/tmp/ppp_pf"); tmp.mkdir(exist_ok=True)
    for d in ["2026-10-01","2026-10-02","2026-10-03","2026-10-04"]:
        f = tmp/f"{d}_x.mp3"; f.write_bytes(b"x"*1000)
        P.publish_episode(f, [], backend=b)
    P.prune_remote(keep=2, backend=b)
    kept = sorted(k.split("/")[-1][:10] for k in b.list(f"{P.feed_prefix()}/episodes/"))
    assert kept == ["2026-10-03","2026-10-04"], f"retention wrong: {kept}"
    try:
        P.check_cap(10**12, backend=b); raise AssertionError("cap did not fire")
    except P.StorageCapExceeded:
        pass
    shutil.rmtree(C.LOCAL_PUBLISH_DIR, ignore_errors=True); shutil.rmtree(tmp, ignore_errors=True)
    return "4 published, pruned to 2, cap enforced"


@check("feed: builds valid RSS with storage URLs and no leaks")
def t_feed():
    import re, importlib, os
    from engine.config import EPISODES_DIR
    stem = "2026-10-06_preflight"
    (EPISODES_DIR/f"{stem}.mp3").write_bytes(b"ID3"*400)
    (EPISODES_DIR/f"{stem}.notes.json").write_text(json.dumps(
        {"title":"Preflight","date":"2026-10-06","audio":f"{stem}.mp3","sections":[]}))
    try:
        import engine.feed as F; importlib.reload(F)
        xml = F.build_feed_xml(limit=5)
        assert "<rss" in xml and "<item>" in xml
        urls = re.findall(r'https?://[^"<\s]+', xml)
        bad = [u for u in urls if "localhost" in u or re.match(r'https?://(10|192\.168)\.', u)]
        assert not bad, f"private URLs leaked: {bad}"
        assert re.search(r'<enclosure url="[^"]+\.mp3"', xml), "no enclosure"
        return f"{len(re.findall(r'<item>', xml))} item(s)"
    finally:
        (EPISODES_DIR/f"{stem}.mp3").unlink(missing_ok=True)
        (EPISODES_DIR/f"{stem}.notes.json").unlink(missing_ok=True)


# ------------------------------------------------------------- interview ---
@check("interview: feedback log entry is stamped with its episode")
def t_interview():
    import engine.interview as I
    tmp = pathlib.Path("/tmp/ppp_fb.md"); tmp.write_text("")
    real = I.FEEDBACK_LOG; I.FEEDBACK_LOG = tmp
    try:
        I.append_feedback({"overall_rating":4,"what_resonated":"x"},
                          {"slug":"2026-10-06_ep","title":"An Episode","date":"2026-10-06"})
        txt = tmp.read_text()
        assert "An Episode" in txt and "2026-10-06_ep" in txt, "episode not recorded"
        return "title + slug recorded"
    finally:
        I.FEEDBACK_LOG = real; tmp.unlink(missing_ok=True)


# ------------------------------------------------------------ scheduling ---
@check("scheduled_run.sh: guards behave under stubbed conditions")
def t_guards():
    import subprocess, os, stat
    stub = pathlib.Path("/tmp/ppp_stub_pf"); shutil.rmtree(stub, ignore_errors=True); stub.mkdir()
    def mk(n, body):
        p = stub/n; p.write_text(f"#!/bin/bash\n{body}\n"); p.chmod(0o755)
    # Point the "already made it" guard at an empty directory. Against the real
    # data/episodes it short-circuits the moment an episode exists, and the
    # power and lid guards below become unreachable.
    empty = stub/"episodes"; empty.mkdir()
    env = dict(os.environ, PATH=f"{stub}:{os.environ['PATH']}",
               PPP_EPISODES_DIR=str(empty))
    mk("pmset", 'echo "Now drawing from \'AC Power\'"')
    mk("ioreg", 'echo "    \\"AppleClamshellState\\" = No"')
    r = subprocess.run(["./cli/scheduled_run.sh","--check"], capture_output=True, text=True, env=env)
    assert "would run" in r.stdout, f"AC+lid-open should run: {r.stdout.strip()}"
    # ...and the already-done guard must still fire when an episode is there.
    import re as _re
    ep_date = _re.search(r"episode date (\S+)\)", r.stdout).group(1)
    (empty/f"{ep_date}_probe.mp3").write_bytes(b"x")
    r0 = subprocess.run(["./cli/scheduled_run.sh","--check"], capture_output=True, text=True, env=env)
    assert "already done" in r0.stdout, f"existing episode should skip: {r0.stdout.strip()}"
    (empty/f"{ep_date}_probe.mp3").unlink()
    mk("ioreg", 'echo "    \\"AppleClamshellState\\" = Yes"')
    r = subprocess.run(["./cli/scheduled_run.sh","--check"], capture_output=True, text=True, env=env)
    assert "lid closed" in r.stdout, f"closed lid should defer: {r.stdout.strip()}"
    mk("pmset", 'echo "Now drawing from \'Battery Power\'"')
    r = subprocess.run(["./cli/scheduled_run.sh","--check"], capture_output=True, text=True, env=env)
    assert "battery" in r.stdout, f"battery should defer: {r.stdout.strip()}"
    shutil.rmtree(stub, ignore_errors=True)
    return "run / already-done / lid-closed / battery all correct"


@check("cli: read-only tools actually produce output, not just --help")
def t_cli_runs():
    """--help passing proved nothing: evaluate.py had a hardcoded 'logs/' path
    that survived the restructure and silently found zero episodes."""
    import subprocess
    r = subprocess.run([sys.executable, "cli/evaluate.py"], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"evaluate failed: {r.stderr[:150]}"
    assert "items" in r.stdout and "No episodes" not in r.stdout, \
        "evaluate found nothing — likely a path that did not survive the move"
    # sources.py exits non-zero when there are genuinely no episodes yet, which
    # is correct rather than a failure — only assert it doesn't crash.
    r2 = subprocess.run([sys.executable, "cli/sources.py", "--list"], capture_output=True, text=True, timeout=120)
    combined = r2.stdout + r2.stderr
    assert "Traceback" not in combined, f"sources crashed: {combined[:200]}"
    n = len([l for l in r2.stdout.splitlines() if l.strip()])
    return f"evaluate audits logs; sources lists {n} episode(s)"


@check("cli: every script parses its arguments")
def t_cli():
    import subprocess
    ok = []
    for s in sorted(pathlib.Path("cli").glob("*.py")):
        r = subprocess.run([sys.executable, str(s), "--help"], capture_output=True, text=True, timeout=90)
        assert r.returncode == 0, f"{s.name} --help failed: {r.stderr.strip()[:120]}"
        ok.append(s.name)
    return f"{len(ok)} scripts"


# ------------------------------------------------------------- optional ---
@check("network: feeds return candidates")
def t_feeds():
    from engine.feeds import gather_candidates
    c = gather_candidates()
    assert len(c) > 15, f"only {len(c)} candidates"
    assert all(x.get("url") and x.get("title") for x in c), "malformed candidate"
    return f"{len(c)} candidates"


@check("network: R2 reachable and writable")
def t_r2():
    import importlib, os
    from dotenv import load_dotenv; load_dotenv(".env", override=True)
    import engine.config as C; importlib.reload(C)
    import engine.publish as P; importlib.reload(P)
    assert C.PUBLISH_BUCKET, "no bucket configured"
    b = P.get_backend()
    k = f"{P.feed_prefix()}/_preflight.txt"
    b.put_bytes(k, b"ok", "text/plain")
    assert k in b.list(f"{P.feed_prefix()}/_pre"), "write not visible"
    b.delete(k)
    return f"{b.describe}, {P.published_bytes(b)/1e6:.1f} MB stored"


@check("models: LLM loads and generates")
def t_llm():
    from engine.llm import llm_chat
    out = llm_chat("You are terse.", "Reply with exactly: OK", max_tokens=12, temperature=0.0)
    assert out.strip(), "empty generation"
    return f"responded ({len(out)} chars)"


@check("models: TTS loads and renders a phrase in each host voice")
def t_tts():
    from engine.tts import _render_one, SAMPLE_RATE
    from engine.config import VOICE_REFS, HOST_IDS
    outs = []
    for h in HOST_IDS:
        a = _render_one("Testing one two three.", VOICE_REFS[h])
        assert a.size > SAMPLE_RATE * 0.3, f"{h}: produced almost no audio"
        outs.append(f"{h} {a.size/SAMPLE_RATE:.1f}s")
    return ", ".join(outs)


@check("llm: JSON extraction always returns a dict, never a bare list")
def t_json_shape():
    """A model answering with a top-level list used to be handed straight back.
    selector/research/interview all call .get() on the result and would raise
    AttributeError mid-episode."""
    from engine.llm import _extract_json
    got = _extract_json('[{"verdict": "supported", "reason": "ok"}]')
    assert isinstance(got, dict) and got["verdict"] == "supported", got
    got = _extract_json('```json\n[{"queries": ["a"]}]\n```')
    assert isinstance(got, dict) and got["queries"] == ["a"], got
    assert _extract_json('{"a": 1}') == {"a": 1}
    return "list-wrapped payloads unwrapped, dicts untouched"


@check("scriptwriter: expansion prompt names a real host, not a placeholder")
def t_expand_prompt():
    """The expansion prompt is an f-string, not the Template the system prompt
    uses, so a literal "$A" reached the model. Every turn it emitted with that
    speaker was dropped by the HOST_IDS filter and expansion silently failed."""
    import engine.scriptwriter as S
    from engine.config import HOST_IDS
    captured = {}
    real = S.llm_json

    def fake(system, user, **kw):
        captured["user"] = user
        return {"turns": [{"speaker": HOST_IDS[0], "text": "a rewritten line."}]}

    S.llm_json = fake
    try:
        turns = S._expand_segment(
            {"try": {"topic": "a tool", "brief": "research"}},
            {"segment": "try", "turns": [{"speaker": HOST_IDS[1], "text": "short."}]},
            400,
        )
    finally:
        S.llm_json = real
    assert "$A" not in captured["user"], "placeholder still leaking into the prompt"
    assert HOST_IDS[0] in captured["user"], "prompt does not name a configured host"
    assert turns, "expansion returned nothing"
    return f"prompt names {HOST_IDS[0]}"


@check("factcheck: flagged claims that match no turn are reported, not dropped")
def t_unmatched():
    """Corrections are applied by verbatim substring match. Extraction is asked
    to quote verbatim and routinely paraphrases, so a flagged claim could match
    nothing and stay on air while the report still said the script was checked."""
    from engine.factcheck import apply_corrections
    script = [{"segment": "news", "turns": [
        {"speaker": "A", "text": "The Copyright Office ruled that AI code cannot be copyrighted."},
        {"speaker": "B", "text": "Right."}]}]
    results = [
        {"quote": "The Copyright Office ruled that AI code cannot be copyrighted.",
         "verdict": "overstated", "reason": "agency verb",
         "fix": "The Copyright Office published a report on this.", "high_risk": True},
        {"quote": "a paraphrase appearing nowhere in the script",
         "verdict": "unsupported", "reason": "x", "fix": None, "high_risk": False},
    ]
    out, stats = apply_corrections(script, results)
    assert stats["fixed"] == 1, stats
    assert stats["unmatched"] == 1, f"unmatched claim not reported: {stats}"
    assert "published a report" in out[0]["turns"][0]["text"]
    return "1 rewritten, 1 unmatched surfaced"


@check("interview: the recording path survived the restructure")
def t_interview_path():
    """record_and_transcribe wrote to PROJECT_ROOT/logs, which the move to
    data/logs deleted. sox failed to open its output file."""
    import engine.interview as I
    from engine.config import LOGS_DIR, PROJECT_ROOT
    src = pathlib.Path(I.__file__).read_text()
    assert 'PROJECT_ROOT / "logs"' not in src, "still writing to the pre-move path"
    assert LOGS_DIR.exists() and LOGS_DIR.is_dir(), f"{LOGS_DIR} missing"
    probe = LOGS_DIR / ".preflight_write_probe"
    probe.write_text("x"); probe.unlink()
    return f"writable: {LOGS_DIR.relative_to(PROJECT_ROOT)}"


@check("publish: a feed entry with no object in the store is caught")
def t_feed_store_agree():
    """The feed is built from data/episodes/ but only .mp3 files are uploaded,
    so an ffmpeg failure leaves the feed advertising a wav that isn't there."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("_pub_cli", "cli/publish.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class Fake:
        def list(self, prefix):
            return [f"{prefix}/2026-10-06_there.mp3"]

    xml = ('<enclosure url="https://x/f/i/episodes/2026-10-06_there.mp3"/>'
           '<enclosure url="https://x/f/i/episodes/2026-10-07_gone.wav"/>')
    missing = mod._feed_entries_missing_from_store(xml, Fake())
    assert missing == ["2026-10-07_gone.wav"], missing
    return "missing enclosure detected"


@check("web: the app escapes episode text before rendering it")
def t_web_escaping():
    """index.json carries LLM-written topics and fetched page titles. Dropping
    those into innerHTML unescaped breaks the card on any < or &."""
    import re as _re
    src = pathlib.Path("web/index.html").read_text()
    assert "const esc =" in src, "no escaping helper in the app"
    # A bare ${ep.field} / ${s.field} drops the value straight into innerHTML.
    # Ternary guards (${ep.rationale ? ...}) and esc(...) wrappers are fine, so
    # match only the naked form.
    bad = _re.findall(r"\$\{\s*(?:ep|s)\.[A-Za-z_]+\s*\}", src)
    assert not bad, f"unescaped interpolation: {bad}"
    sw = pathlib.Path("web/sw.js").read_text()
    assert "isShellPage" in sw, "service worker is cache-first on the shell again"
    return "episode text escaped, shell is network-first"


@check("web: feedback capture wiring is intact")
def t_feedback_app():
    """Guards the pieces of the record-review-send flow that broke in testing:
    the pending-status fetch racing index.json (which left every recording
    looking deletable), and the hold gesture's pointer handlers."""
    app = pathlib.Path("web/index.html").read_text()
    worker = pathlib.Path("deploy/worker.js").read_text()

    # The status fetch must wait for cfg.upload_url or it bails on an empty
    # endpoint and pendingKeys stays null forever.
    assert "configReady" in app, "config gate missing"
    assert app.index("configReady") < app.index(".then(refreshPending)"), \
        "refreshPending must run after configReady"

    for needed in ("pointerdown", "pointerup", "pointercancel", "setPointerCapture"):
        assert needed in app, f"hold gesture missing {needed}"
    assert "try{ $(\"rec\").setPointerCapture" in app, \
        "setPointerCapture must be guarded; it throws on some browsers"
    assert "7 * 24 * 3600 * 1000" in app, "7-day retention constant missing"
    assert "indexedDB" in app, "local recording store missing"
    # Sending must be a separate step from stopping the recording.
    assert 'id="send"' in app and 'id="discard"' in app, "review step missing"

    for needed in ("OBJECT_RE", '"pending"', 'method === "DELETE"', "gone: true"):
        assert needed in worker, f"worker missing {needed}"
    assert "DELETE" in worker.split("Allow-Methods")[1][:60], \
        "DELETE not in the CORS allowed methods"
    return "hold/review/send, 7-day store, delete + pending routes"


@check("feedback: ingestion files a recording against the right episode")
def t_ingest():
    """The loop's last link. Attribution comes from the episode slug the Worker
    bakes into the filename, so feedback left on an older episode is not
    credited to whatever aired most recently."""
    import engine.interview as I
    assert I._worker_slug("Unlocking Lossless Speedups in LLMs via Discrete Diffusion") \
        == "unlocking-lossless-speedups-in-llms-via-discrete-diffusion", "slug mismatch"
    ep = I.episode_for_recording(pathlib.Path(
        "feedback-20260904T184512--unlocking-lossless-speedups-in-llms-via-discrete-diffusion.m4a"))
    assert ep and "Lossless" in ep["title"], f"wrong episode: {ep}"
    # A source stamp is what makes one entry removable later.
    tmp = pathlib.Path("/tmp/ppp_fb2.md"); tmp.write_text("")
    real = I.FEEDBACK_LOG; I.FEEDBACK_LOG = tmp
    try:
        I.append_feedback({"what_resonated": "x"}, ep, source="rec.m4a")
        assert "**Source**: rec.m4a" in tmp.read_text(), "source not stamped"
    finally:
        I.FEEDBACK_LOG = real; tmp.unlink(missing_ok=True)
    return f"attributed to {ep['title'][:40]}"


@check("scriptwriter: the writer sees listener feedback, not just the selector")
def t_writer_feedback():
    """Feedback only ever reached the selector, so notes about how episodes are
    written were logged and ignored. Also guards the two the listener asked for
    directly: no hardware specs, no year in school."""
    import engine.scriptwriter as S
    from engine.config import HOST_IDS
    cap = {}
    real = S.llm_json
    S.llm_json = lambda system, user, **kw: (
        cap.__setitem__("user", user),
        {"segments": [{"segment": "cold_open",
                       "turns": [{"speaker": HOST_IDS[0], "text": "a line here"}]}]})[1]
    try:
        S._write_once({"news": [{"topic": "T", "angle": "a", "brief": "b"}]}, 1100)
    finally:
        S.llm_json = real
    u = cap["user"]
    assert "WHAT THEY SAID ABOUT RECENT EPISODES" in u, "feedback block missing"
    # Assert the behaviour, not one phrasing: the writer must be told not to
    # discuss hardware, and no concrete spec may appear anywhere the model can
    # read it. A ban that quotes the forbidden strings still supplies them.
    from engine.config import LISTENER_FACTS, PROFILE_PATH
    sysp = S.scriptwriter_system()
    assert "HARDWARE" in sysp.upper(), "hardware prohibition missing"
    assert "YEAR IN SCHOOL" in sysp.upper(), "school-year prohibition missing"
    assert "SAY UNFAMILIAR NAMES" in sysp, "pronunciation rule missing"
    visible = sysp + LISTENER_FACTS + PROFILE_PATH.read_text()
    leaked = [p for p in ("18 GB", "M3 Pro", "MacBook", "unified memory",
                          "64 GB", "32 GB") if p.lower() in visible.lower()]
    assert not leaked, f"specs still reachable by the model: {leaked}"
    return "feedback in prompt; no spec string anywhere in it"


@check("scriptwriter: host names survive the model's capitalisation")
def t_speaker_case():
    """An exact match on HOST_IDS meant a model writing "Louis" instead of
    "LOUIS" had every turn dropped, producing zero segments and an error that
    named nothing. A real full run died this way."""
    import engine.scriptwriter as S
    from engine.config import HOST_IDS
    a, b = HOST_IDS
    real = S.llm_json
    try:
        S.llm_json = lambda sy, u, **k: {"segments": [{"segment": "cold_open", "turns": [
            {"speaker": a.lower(), "text": "one two three"},
            {"speaker": b.title(), "text": "four five six"}]}]}
        out = S._write_once({"news": [{"topic": "T", "angle": "a", "brief": "b"}]}, 1100)
        assert [t["speaker"] for t in out[0]["turns"]] == [a, b], "speakers not normalised"

        # An unknown speaker must still be refused, and must say what it saw.
        S.llm_json = lambda sy, u, **k: {"segments": [{"segment": "cold_open", "turns": [
            {"speaker": "NARRATOR", "text": "hello"}]}]}
        try:
            S._write_once({"news": [{"topic": "T", "angle": "a", "brief": "b"}]}, 1100)
            raise AssertionError("unknown speaker was accepted")
        except RuntimeError as e:
            assert "NARRATOR" in str(e), f"failure did not name what it saw: {e}"
    finally:
        S.llm_json = real
    for f in pathlib.Path("data/logs").glob("failed_script_*.json"):
        f.unlink(missing_ok=True)
    return "case-insensitive match, unknown speaker still refused"


@check("scriptwriter: an item the writer dropped is not silently advertised")
def t_missing_items():
    """Show notes are built from the basket, not the script, so an item the
    writer never covered still appears in the notes with its sources. Caught on
    a real run: the expansion pass rewrote a two-item news segment around one
    item and the episode was titled after the one it never mentioned."""
    import json as _json, glob as _glob
    from engine.scriptwriter import items_missing_from_script

    def load(pattern):
        hits = _glob.glob(f"data/logs/{pattern}")
        assert hits, f"fixture missing: {pattern}"
        return _json.load(open(hits[0]))

    # Two known-missing items must be caught.
    d = load("2026-09-05_gpt-6-astra*_script.json")
    got = [l for l, _ in items_missing_from_script(d["script"], d["basket"])]
    assert "news 1" in got, f"GPT-6 Astra drop not detected: {got}"

    d = load("2026-08-02_kernelscript*_script.json")
    got = [l for l, _ in items_missing_from_script(d["script"], d["basket"])]
    assert "news 2" in got, f"stacked-PRs drop not detected: {got}"

    # And it must stay quiet almost everywhere else. Measured at 6/77 items when
    # written, with one known false positive; this only guards the ceiling.
    flagged = total = 0
    for f in _glob.glob("data/logs/*_script.json"):
        dd = _json.load(open(f))
        sc = dd.get("script") or []
        if not sc or "segment" not in sc[0]:
            continue
        b = dd.get("basket", {})
        total += len(b.get("news") or []) + bool(b.get("try")) + bool(b.get("interesting"))
        flagged += len(items_missing_from_script(sc, b))
    assert flagged <= total * 0.15, f"too aggressive: {flagged}/{total} items flagged"
    return f"2 known drops caught, {flagged}/{total} items flagged overall"


@check("digest: guards refuse the edits that would damage the brief")
def t_digest_guards():
    """Measured across four runs on identical feedback, the model proposed 8,
    1, 5 and 0 edits. One of them deleted "Never mention my hardware on air"
    while claiming to address the school-year request. Prose instructions did
    not hold; these guards are what actually stops it."""
    from engine.digest import _apply_edits, _numbered

    brief = ("# Head\n"
             "**Never mention my hardware on air.** Not the chip, not the memory.\n"
             "Aim for about 3 news items an episode.\n"
             "A plain line with no directive in it.\n")

    # deleting a bolded directive is refused
    _, applied, rejected = _apply_edits(brief, [
        {"kind": "edit", "line": 2, "replace": "Don't use my year in school."}])
    assert not applied and rejected, "directive deletion was allowed"
    assert "would delete the directive" in rejected[0]["why_rejected"]

    # retuning a number the code owns is refused
    _, applied, rejected = _apply_edits(brief, [
        {"kind": "edit", "line": 3, "replace": "Aim for about 5 news items an episode."}])
    assert not applied and rejected, "number-only edit was allowed"
    assert "set in code" in rejected[0]["why_rejected"], rejected[0]["why_rejected"]

    # a genuine rewrite still lands, and keeps the directive
    out, applied, rejected = _apply_edits(brief, [
        {"kind": "edit", "line": 2,
         "replace": "**Never mention my hardware on air.** Describe the constraint."}])
    assert len(applied) == 1 and not rejected, (applied, rejected)
    assert "Never mention my hardware on air." in out
    assert out.endswith("\n"), "trailing newline eaten"

    # out-of-range and duplicate lines are refused rather than silently dropped
    _, applied, rejected = _apply_edits(brief, [
        {"kind": "edit", "line": 99, "replace": "x"},
        {"kind": "edit", "line": 4, "replace": "first"},
        {"kind": "edit", "line": 4, "replace": "second"}])
    assert len(applied) == 1 and len(rejected) == 2, (applied, rejected)

    assert "  2| " in _numbered(brief), "line numbering missing"
    return "directive, number-only, range and duplicate edits all refused"


@check("digest: folded-in feedback stops reaching the prompts")
def t_digest_consumed():
    """Feedback used to be pasted into prompts forever, so a complaint argued
    with the profile line that caused it. And the window was the last 30 LINES,
    so the third entry silently evicted the first, cutting mid-block."""
    import engine.digest as D
    tmp = pathlib.Path("/tmp/ppp_fb3.md")
    entry = ('\n## {ts} — feedback on "Ep {n}"\n'
             '**Episode**: ep{n}\n**Source**: rec{n}.m4a\n'
             '- **corrections**: point {n}\n\n> transcript {n}\n')
    tmp.write_text("".join(entry.format(ts=f"2026-09-0{n}T00:00:00", n=n)
                           for n in range(1, 6)))
    real = D.FEEDBACK_LOG; D.FEEDBACK_LOG = tmp
    try:
        assert len(D.parse_entries()) == 5
        assert len(D.unconsumed_entries()) == 5
        # whole entries, never a half block
        txt = D.recent_feedback_text(max_entries=2)
        assert txt.count("## ") == 2 and "transcript 5" in txt, txt
        n = D.mark_consumed(["rec4.m4a", "rec5.m4a"])
        assert n == 2, n
        assert len(D.unconsumed_entries()) == 3, "consumed entries still pending"
        txt = D.recent_feedback_text()
        assert "point 5" not in txt and "point 3" in txt, "folded feedback still injected"
        assert len(D.parse_entries()) == 5, "history was destroyed, not marked"
    finally:
        D.FEEDBACK_LOG = real; tmp.unlink(missing_ok=True)
    return "entry-aware window; folded entries kept as history but not re-injected"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slow", action="store_true", help="also load the models")
    ap.add_argument("--net", action="store_true", help="also hit the network")
    ap.add_argument("-v", action="store_true")
    args = ap.parse_args()

    section("configuration")
    t_paths(); t_secrets(); t_hosts(); t_limits(); t_imports()
    section("dating")
    t_date()
    section("repeat suppression")
    t_urlnorm(); t_dedup()
    section("scriptwriter")
    t_prompt(); t_budget(); t_bleed(); t_bleed_fp(); t_expand_prompt(); t_writer_feedback(); t_speaker_case(); t_missing_items()
    section("verification")
    t_repair(); t_verbs(); t_json_shape(); t_unmatched()
    section("output")
    t_notes(); t_feed(); t_web_escaping(); t_feedback_app()
    section("publishing")
    t_publish(); t_feed_store_agree()
    section("feedback")
    t_interview(); t_interview_path(); t_ingest()
    t_digest_guards(); t_digest_consumed()
    section("scheduling")
    t_guards(); t_cli(); t_cli_runs()

    if args.net:
        section("network")
        t_feeds(); t_r2()
    else:
        SKIP.append("network (--net)")
    if args.slow:
        section("models")
        t_llm(); t_tts()
    else:
        SKIP.append("models (--slow)")

    print(f"\n\033[1m{len(PASS)} passed, {len(FAIL)} failed"
          + (f", skipped: {', '.join(SKIP)}" if SKIP else "") + "\033[0m")
    for n, why in FAIL:
        print(f"  \033[31m{n}\033[0m: {why}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
