# Personal Profile Podcast

A daily podcast that writes and records itself, generated entirely on your own machine.

A local language model reads real feeds, picks what is worth knowing, researches and
fact-checks it, writes a two-host script, renders it in two cloned voices, and
publishes it to a private podcast feed you subscribe to in any podcast app.

No cloud inference. The only network calls are web search, fetching the sources it
cites, and uploading the finished audio.

## Why it exists

Most recommendation feeds optimise for what holds attention. This one is pointed at a
written editorial brief you control. You say what you want a map of, and the show is
built against that, with every technical term explained on first use.

## How it works

```
feedback     transcribe recordings left since the last run, fold durable
   |         preferences into the brief, file the rest as open requests
   |
feeds        fetch real dated items from Hacker News, GitHub, and news search
   |
selector     two-stage pick: shortlist by headline, then read the real page text
   |         and choose from what it actually read
   |
research     generate queries, search, fetch, extract, then verify each item
   |         against its sources (supported / partial / unsupported)
   |
scriptwriter write a two-host conversation against a word budget
   |
factcheck    cut or soften claims the sources do not support
   |
tts          render each turn in the matching cloned voice, concatenate
   |
publish      upload audio, rebuild the RSS feed, collect pending feedback
```

Every stage runs locally. Each installation generates its own unguessable feed id on
first run, so the feed URL is the only thing protecting it. Anyone you send the link
to can subscribe. Nobody else can find it.

## Requirements

- An Apple Silicon Mac. The model stack is MLX, which is Apple Silicon only.
- Enough unified memory to hold the models. The default language model needs about
  5 GB of weights and peaks near 7.4 GB on a long prompt, with text to speech adding
  about 3 GB on top.
- Python 3.10 or newer.
- A free [Brave Search API](https://brave.com/search/api/) key for the research stage.
- Optional: an S3 compatible bucket for publishing. Without one it publishes to a
  local directory, which is enough to test the whole pipeline.

Default models, all set in `engine/config.py`:

| stage | model |
|---|---|
| text | `mlx-community/Qwen3.5-9B-4bit` |
| speech | `mlx-community/Chatterbox-Turbo-TTS-4bit` |
| transcription | `mlx-community/parakeet-tdt-0.6b-v3` |

## Setup

```bash
git clone <your fork> personal-profile-podcast
cd personal-profile-podcast

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env                       # add your Brave key
cp config/hosts.example.json config/hosts.json
```

Then write two files that are yours and are never committed:

- `config/profile.md` is the editorial brief. It is the highest leverage file in the
  repo. Say what you already know, what you want a map of, and how you want to be
  talked to.
- `config/voices/` holds one reference clip per host, 8 to 30 seconds of clean mono
  speech. Record yourself, or use audio you have the right to use. `config/hosts.json`
  points at them and describes how each host talks.

Optionally drop a short `config/music/intro.wav` in for a theme that plays after the
cold open. No audio ships with this repo, so that you are never publishing a track
somebody else owns. Without the file the renderer skips the music cleanly.

Check the setup before generating anything:

```bash
python tests/preflight.py                  # fast checks
python tests/preflight.py --net --slow     # adds network and model loading
python cli/setup_hosts.py --check          # validate host config and audio
```

## Running it

```bash
python cli/run_episode.py                  # full episode
python cli/run_episode.py --short          # fewer items, faster
python cli/publish.py                      # upload, refresh the feed, collect feedback
python cli/publish.py --dry-run            # show what would upload
python cli/feedback.py --list              # what listener feedback has been filed
python cli/feedback.py --digest --dry-run  # show brief edits without applying them
python cli/sources.py                      # sources cited in the newest episode
python cli/evaluate.py                     # deterministic audit of past selections
```

A full run takes roughly half an hour on the reference machine, most of it in
research, scriptwriting, and speech.

Watch stderr. The pipeline narrates its own decisions there: `verdict:`, `DROPPING`,
`[factcheck] CUT`, `[selector] skipping covered`, and budget capping all print as
they happen.

### Unattended runs

`deploy/install_schedule.sh` installs a launchd job that fires once in the evening and
catches up on the next wake if the machine was closed. The job refuses to run on
battery, because macOS suspends long GPU work when unplugged.

## Feedback loop

After listening you can record a spoken reaction. A Cloudflare Worker
(`deploy/worker.js`) accepts the upload and writes it to the bucket, so nothing ever
connects back to your machine. `cli/publish.py` collects pending recordings on its
next run.

`cli/feedback.py` transcribes each recording, parses it, and files it against the
episode it was about. That runs automatically as the first step of a generation, so a
reaction recorded after breakfast shapes that evening's episode rather than the next
one.

A digest pass then folds durable preferences into your brief and marks the feedback as
handled, so a settled complaint stops being re-injected into every prompt. Requests the
brief cannot express, anything about which sources are fetched or how old material may
be, are written to `data/open_requests.md` instead of being quietly dissolved into
prose where they would do nothing.

Guards bound what that pass may do: it cannot delete a directive or a section, cannot
grow the brief beyond a set budget, and every prior version is kept.

## Configuration

Most tuning lives in two files.

`engine/config.py` holds episode profiles, the word budget floor and per item ceiling,
how many episodes to keep, a hard storage cap, and the domain list.

`engine/selector.py` holds the topic overlap threshold and the repeat cooldown, which
stops the same story reappearing for a set number of days.

## Layout

```
engine/    pipeline stages, importable
cli/       entry points you actually run
config/    your brief, hosts, voices, cover art  (personal parts gitignored)
data/      generated episodes, logs, feedback    (gitignored)
web/       progressive web app for recording feedback
deploy/    Cloudflare Worker, launchd job
docs/      design notes, including why several things are the way they are
tests/     preflight suite
```

## Status

Working: the full generation pipeline, publishing to object storage, private
per-installation feeds, configurable hosts, storage caps and retention, the feedback
upload endpoint and web app, spoken-feedback transcription and filing, the pass that
folds preferences into the brief, and a preflight suite of 34 checks.

Rough edges, honestly: topic selection is the weakest stage, and the quality of an
episode is bounded by what the feeds happen to contain that day rather than by the
model choosing badly. The slot meant for tools worth trying leans heavily on whatever
is trending on GitHub. `tests/digest_eval.py` measures the brief-editing pass against
fixed cases if you want to see how that was tuned.

## Privacy

Your brief, your host configuration, your voice clips, everything under `data/`, and
your `.env` are all gitignored. With nothing configured the pipeline publishes to a
local directory rather than anyone else's bucket.

If you fork this, generate your own feed id and your own storage credentials. The feed
id is the only secret protecting a published feed.

## Notes on the defaults

`docs/design-notes.md` explains the decisions that are not obvious, including why the
selector reads real page text before choosing, why per item word budgets are capped,
and why several apparently reasonable approaches were removed after they failed on
real runs.
