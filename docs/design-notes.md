# Morning Brief — project handoff

A personalised daily podcast, generated and served entirely on-device. A local LLM
picks what's worth knowing from real feeds, researches and fact-checks it, writes a
two-host script, renders it in two cloned voices, and publishes it to a private
podcast feed the owner subscribes to in Apple Podcasts.

Everything runs locally on an Apple Silicon Mac with enough unified memory to hold
the models below. No cloud
inference. The only external calls are web search and source fetching.

---

## 1. Pipeline

```
feeds.py      fetch real dated items: Hacker News, arXiv, GitHub, Brave news
                 |
selector.py   two-stage pick:
                 stage 1 shortlist ~8 by headline
                 stage 2 fetch their real page text, then choose from those
                 -> basket: N news + 1 "worth trying" (today's feeds)
                    + 1 "interesting thing" (separate HN-archive pool, CS but lighter)
                 |
research.py   per item: generate queries -> Brave -> fetch -> extract
              -> VERIFY the item against sources (supported / partial / unsupported)
              -> unsupported items are DROPPED, partial ones get reframed
                 |
scriptwriter.py  segmented 2-host script from the verified briefs
                 |
factcheck.py  extract every checkable assertion from the finished script,
              check each against the briefs, and independently re-research
              high-risk claims. Rewrite or cut what fails.
                 |
tts.py        Chatterbox-Turbo, two cloned voices, music, pauses -> wav + mp3
                 |
shownotes.py  write .md + .notes.json listing every source used
feed.py       RSS feed (only episodes with source notes are published)
```

Orchestrated by `run_episode.py`.

---

## 2. Models

| Role | Model | Notes |
|---|---|---|
| LLM | `mlx-community/Qwen3.5-9B-4bit` | ~5 GB. Used for every reasoning step. |
| TTS | `mlx-community/Chatterbox-Turbo-TTS-4bit` | 350M. Voice cloning via `--ref_audio`. No emotion knob. |
| STT | `mlx-community/parakeet-tdt-0.6b-v3` | For the post-episode voice interview only. |

Weights live in `~/dev/models/mlx/hub` (`HF_HOME` is set in both `.bash_profile`
and `.zshrc`).

**Qwen 3.5 is a reasoning model.** `src/llm.py` passes `enable_thinking=False`;
without it the model burns the whole token budget on a `<think>` preamble and never
emits JSON.

---

## 3. Layout

```
morning-show/
├── run_episode.py       generate an episode           (--short | --profile)
├── sync.py              serve + hold Mac awake        (--generate, --for N, --lan)
├── serve_feed.py        serve the feed (Tailscale > LAN)
├── validate_feed.py     check the feed like a podcast client would
├── sources.py           print an episode's sources
├── evaluate.py          deterministic audit of past episodes
├── make_cover.py        regenerate cover art
├── run_interview.py     record voice feedback (UNTESTED — never run)
│
├── src/
│   ├── config.py        paths, models, voices, episode profiles, LISTENER_FACTS
│   ├── llm.py           mlx_lm wrapper, JSON extraction w/ balanced-brace scanner
│   ├── feeds.py         real source fetching + candidate enrichment
│   ├── selector.py      two-stage editorial pick, domain rotation, coherence check
│   ├── research.py      search/fetch/verify, source tiering
│   ├── scriptwriter.py  script generation, depth rules, length retry
│   ├── factcheck.py     claim-level verification + independent re-check
│   ├── tts.py           rendering, music, loudness matching, mp3
│   ├── shownotes.py     source sidecars
│   ├── feed.py          RSS + Flask
│   ├── net.py           Tailscale / LAN address detection
│   └── interview.py     STT feedback capture (UNTESTED)
│
├── profile.md           WHO THE SHOW IS FOR — highest-leverage file in the repo
├── coverage_log.md      what aired, tagged <domain>, drives rotation
├── feedback_log.md      voice feedback (EMPTY — loop not yet exercised)
├── episodes/            wav + mp3 + .md + .notes.json   (archive/ = pre-fix, unserved)
├── logs/                per-episode script JSON incl. factcheck report
├── voices/              your two host reference clips (gitignored)
├── music/               intro.wav (16s)
└── art/                 cover.png (2000x2000)
```

---

## 4. Hard-won lessons — do not undo these

Each of these was a real failure that shipped before being caught.

**Ground the selector in real feeds.** Asking an LLM to "pick today's news" from a
profile alone produces confident fabrications: *"humidity ruins Apple Silicon NPUs"*,
*"MetalFX v2.2"*, *"Llama-3.3 70B runs on a consumer laptop"*. It must choose from
fetched, dated, linkable candidates by index.

**Show the selector real page content, not just headlines.** Given only the headline
"Elevators" (a post about disk scheduling), it wrote a topic about distributed
locking. Stage 2 of selection exists for this.

**Never fake a brief on research failure.** An earlier version substituted
`"(research failed — ...)"` as the brief; the scriptwriter narrated it as fact.
Items that fail verification are dropped.

**Enforce the segment list in code, not just the prompt.** When an item was dropped,
the scriptwriter still wrote its segment — 14 turns of unverified content — because
the system prompt hardcoded the structure. `write_script` now discards any segment
that wasn't requested.

**Checking a claim against a bad brief launders the error.** The Copyright Office
"ruled" mischaracterisation passed brief-level checking because the brief said it
too. High-risk claims are now re-researched from scratch, deliberately ignoring the
brief.

**A safety check that fails silently is worse than one that crashes.** Fact-checking
once extracted 25 claims, checked 0 (token overflow → parse failure → empty list),
and the episode shipped unverified with no error. It now batches, and shouts
`UNVERIFIED` if claims were extracted but none verified.

**LLMs rubber-stamp their own pipeline.** Verification returned `partial` for 19/19
items — a dead rubric. A separate LLM evaluator scored known fabrications 5/5 on
every axis. `evaluate.py` was rewritten to use only measurable signals (does the URL
resolve, source tier, topic/source keyword overlap). Never trust an LLM to grade
this system's output.

**Tune thresholds on real data.** A topic/source coherence check tuned on synthetic
examples rejected every real pick and killed the pipeline.

**`tailscale serve` hangs forever** if the tailnet has no HTTPS certs — it does not
error. `src/net.py` checks `CertDomains` before calling it.

**A feed advertising `localhost` resolves to the phone.** `serve_feed.py` refuses to
start without a reachable address.

---

## 5. Current state

**Working:** real-feed grounding · item verification with reframing · claim-level
fact checking incl. independent re-check of high-risk claims · source tiering ·
show notes with clickable sources in Apple Podcasts · Tailscale delivery · music,
loudness matching, mp3 · deterministic audit.

**Delivery:** subscribed in Apple Podcasts at
a private feed URL served from object storage.
HTTPS certs are **not** enabled on the tailnet — enabling them at
`login.tailscale.com/admin/dns` upgrades the feed to `https://` automatically.

### Open problems, roughly by priority

1. **Depth still short of target.** ~22 words/turn, ~73% of the 2900-word target.
   The "4–7 sentence explanatory turns" rule isn't being followed. Latest full
   episode: 14.2 min (target 15–19).
2. **Scriptwriter sometimes collapses.** One attempt returned 124 words / 7 turns.
   The retry in `write_script` catches it, but the cause is unknown.
3. **Verdict calibration drifts.** Fixed from 19/19 `partial`, then returned
   `supported` correctly, then a later run was 4/4 `partial` again.
4. **Relevance is the weakest axis.** It once picked a verified, well-sourced paper
   on quantum T-count optimisation — true and useless. Fixes are in
   (`RELEVANCE TEST`, coherence check) but under-validated.
5. **Feedback loop never run.** `run_interview.py` has never been executed. Mic
   permission, Ctrl+C handling, Parakeet quality on casual speech, and the LLM parse
   are all unverified. `feedback_log.md` is empty. No weekly digest exists yet —
   design was: structured surgical edits to `profile.md`, shown as a diff for
   approval, then mark feedback consumed.
6. **"Interesting" slot's lateral pool is new and lightly validated.** It used to be
   model-originated, which made it unverifiable — research searched for sources
   backing a connection the model had just invented, found none, and dropped it in
   10 of 17 runs. It now binds to a separate archive pool (older high-signal HN
   posts) exactly like the other slots, kept strictly apart from today's candidates
   so stale material can never reach a news pick. Pool filters — newsy domains,
   unreadable hosts, event-shaped titles — are tuned on real data but young.
   The slot stays **inside CS**: a cool project, a piece of history, an unfamiliar
   corner of the field. Lighter than the news items, not a jump to another discipline.

---

## 6. Commands

```bash
cd ~/dev/projects/morning-show && source .venv/bin/activate

python run_episode.py              # full episode (~22 min wall clock)
python run_episode.py --short      # 1 news + 1 tool, faster

python sync.py                     # serve existing episodes, hold Mac awake
python sync.py --generate          # generate then serve
python sync.py --for 10            # serve 10 min then stop

python sources.py                  # sources for the newest episode
python evaluate.py                 # audit all episodes
python validate_feed.py            # check the feed before subscribing
```

Watch stderr for `verdict:`, `DROPPING`, `[factcheck] CUT/OVERSTATED`, and
`[selector] dropping pick`. Those lines are where the system shows its work.

### Tuning knobs (`src/config.py`)

- `EPISODE_PROFILES` — item counts and word targets
- `MIN_WORD_RATIO` (0.75) — regenerate below this fraction of target
- `LISTENER_FACTS` — hardware ground truth; the writer invented "64 GB" without it
- `DOMAINS` — rotation vocabulary
- `VOICE_PERSONAS`, `VOICE_REFS`

In `src/selector.py`: `MIN_TOPIC_OVERLAP` (0.25), `WEAK_TOPIC_OVERLAP` (0.40).

---

## 7. Editorial intent

From `profile.md` — read it before changing prompts.

The listener is an undergraduate computer science student who can build things but
lacks a **map of the field**. The show's job is orientation: what exists, who's
doing what, what the tradeoffs are.

- **Not** a technical lecture. Audio is the wrong medium for derivations; they'd
  rather watch a video.
- AI should be roughly a third of the show, not all of it. Systems, theory,
  industry, and dev tools matter equally.
- **Every technical term explained on first use** — they can't pause and look it up.
- Examples should come from the listener's own work (running models locally,
  this podcast itself) — but the **hosts must never claim that experience as
  their own**; that produced fabricated biography.
- No laughter, no scripted jokes — the TTS can't do it and it lands badly.
- High-risk claims (legal, medical, financial, conduct) must be attributed inline
  and use correct institutional verbs: a court *rules*, an agency *publishes a
  report*, a committee *adopts a policy*, a company *announces*.

---

## 8. Suggested next steps

1. Regenerate an episode and listen — depth fixes are new and unvalidated by ear.
2. Chase the depth shortfall (issue 1) — likely needs per-segment enforcement rather
   than a whole-script retry.
3. Run `run_interview.py` for the first time and fix what breaks; then build the
   weekly digest.
4. Enable tailnet HTTPS.
5. Consider OmniVoice (k2-fsa, Apache 2.0, ~0.6B, 40x realtime) as a TTS A/B against
   Chatterbox-Turbo.
