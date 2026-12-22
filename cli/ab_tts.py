#!/usr/bin/env python3
"""Render the same script excerpt through several TTS engines, for A/B listening.

Comparing engines on different text tells you nothing, and regenerating a whole
episode per engine costs ~20 minutes. This replays a slice of an already-logged
script through each engine with the same voice references and the same pause
structure, so the only variable is the model.

Sample rate is read from each model's own output rather than assumed. src/tts.py
hardcodes 24000, which is correct for Chatterbox and silently pitch-shifts
anything else — that bug would make any comparison meaningless.

Usage:
    python ab_tts.py                          # newest script, default turn range
    python ab_tts.py --turns 14 26            # pick the excerpt
    python ab_tts.py --script logs/foo.json --segment news
    python ab_tts.py --engines chatterbox_turbo omnivoice
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import argparse
import glob
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np
import soundfile as sf

from engine.config import VOICE_REFS, LOGS_DIR, DATA_DIR

# Engine id -> HuggingFace repo. All three clone from reference audio, so the
# existing VOICE_REFS work unchanged across them.
ENGINES = {
    "chatterbox_turbo": "mlx-community/Chatterbox-Turbo-TTS-4bit",  # current
    "chatterbox":       "mlx-community/chatterbox-4bit",
    # bf16, not a quantized build: mlx-community/OmniVoice-8bit ships 199
    # `.scales` tensors that mlx_audio's OmniVoice class rejects outright
    # ("Received 199 parameters not in model"). At 0.6B the unquantized weights
    # are only ~1.2 GB, so there is little to gain from the quant anyway.
    "omnivoice":        "mlx-community/OmniVoice-bf16",
}

PAUSE_BETWEEN_SPEAKERS_MS = 350
PAUSE_WITHIN_SPEAKER_MS = 150

OUT_DIR = DATA_DIR / "ab_clips"


def load_turns(script_path: str | None, segment: str, lo: int, hi: int) -> list[dict]:
    if script_path is None:
        cands = sorted(glob.glob(str(LOGS_DIR / "*_script.json")), key=os.path.getmtime)
        if not cands:
            sys.exit("No logs/*_script.json found — generate an episode first.")
        script_path = cands[-1]
    data = json.loads(pathlib.Path(script_path).read_text())
    segs = [s for s in data.get("script", []) if s.get("segment") == segment]
    if not segs:
        avail = sorted({s.get("segment") for s in data.get("script", [])})
        sys.exit(f"No '{segment}' segment in {script_path}. Available: {avail}")
    turns = segs[0]["turns"][lo:hi]
    words = sum(len(t["text"].split()) for t in turns)
    print(f"[ab] {os.path.basename(script_path)} · {segment}[{lo}:{hi}] · "
          f"{len(turns)} turns · {words} words (~{words/149:.1f} min)", file=sys.stderr)
    return turns


def render(engine: str, repo: str, turns: list[dict]) -> tuple[np.ndarray, int, float]:
    """Render the turns with one engine. Returns (audio, sample_rate, seconds taken)."""
    from mlx_audio.tts.utils import load_model

    print(f"\n[ab] loading {engine} ({repo})...", file=sys.stderr)
    model = load_model(repo)

    pieces: list[np.ndarray] = []
    sr = None
    prev_speaker = None
    t0 = time.time()

    for i, turn in enumerate(turns, 1):
        text = turn["text"].strip()
        if not text:
            continue
        ref = VOICE_REFS[turn["speaker"]]

        chunks = []
        for res in model.generate(text=text, ref_audio=ref):
            if sr is None:
                sr = int(getattr(res, "sample_rate", 0) or 24000)
            a = np.asarray(res.audio, dtype=np.float32)
            if a.ndim > 1:
                a = a.squeeze()
            chunks.append(a)
        if not chunks:
            print(f"[ab]   turn {i} produced no audio", file=sys.stderr)
            continue

        if pieces:
            gap = (PAUSE_BETWEEN_SPEAKERS_MS if turn["speaker"] != prev_speaker
                   else PAUSE_WITHIN_SPEAKER_MS)
            pieces.append(np.zeros(int(sr * gap / 1000), dtype=np.float32))
        pieces.append(np.concatenate(chunks))
        prev_speaker = turn["speaker"]
        print(f"[ab]   {i}/{len(turns)} {turn['speaker']}", end="\r", file=sys.stderr)

    if not pieces:
        raise RuntimeError(f"{engine} produced no audio at all")
    return np.concatenate(pieces), sr or 24000, time.time() - t0


def normalise(audio: np.ndarray, target_rms: float = 0.06) -> np.ndarray:
    """Match loudness across engines so volume differences don't bias the listen."""
    rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
    if rms < 1e-6:
        return audio
    out = audio * (target_rms / rms)
    peak = float(np.abs(out).max())
    if peak > 0.99:
        out *= 0.99 / peak
    return out.astype(np.float32)


def to_mp3(wav_path: pathlib.Path) -> pathlib.Path | None:
    mp3 = wav_path.with_suffix(".mp3")
    try:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav_path),
                        "-codec:a", "libmp3lame", "-b:a", "128k", "-ac", "1", str(mp3)],
                       check=True)
        return mp3
    except Exception as e:
        print(f"[ab] mp3 encode failed ({e})", file=sys.stderr)
        return None


def main():
    ap = argparse.ArgumentParser(description="A/B TTS engines on the same script excerpt.")
    ap.add_argument("--script", default=None, help="path to a logs/*_script.json")
    ap.add_argument("--segment", default="news")
    ap.add_argument("--turns", nargs=2, type=int, default=[14, 26], metavar=("LO", "HI"))
    ap.add_argument("--engines", nargs="+", default=list(ENGINES),
                    choices=list(ENGINES))
    args = ap.parse_args()

    turns = load_turns(args.script, args.segment, *args.turns)
    OUT_DIR.mkdir(exist_ok=True)

    results = []
    for engine in args.engines:
        try:
            audio, sr, secs = render(engine, ENGINES[engine], turns)
        except Exception as e:
            print(f"\n[ab] {engine} FAILED: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        dur = len(audio) / sr
        wav = OUT_DIR / f"{engine}.wav"
        sf.write(str(wav), normalise(audio), sr)
        mp3 = to_mp3(wav)
        results.append((engine, sr, dur, secs, mp3 or wav))
        print(f"\n[ab] {engine}: {dur:.1f}s audio · {sr} Hz · "
              f"rendered in {secs:.1f}s ({secs/dur:.2f}x realtime)", file=sys.stderr)

    print("\n" + "=" * 66)
    print(f"{'engine':20}{'rate':>8}{'audio':>9}{'render':>9}{'xRT':>8}")
    for engine, sr, dur, secs, path in results:
        print(f"{engine:20}{sr:8}{dur:8.1f}s{secs:8.1f}s{secs/dur:8.2f}")
    print("=" * 66)
    for engine, sr, dur, secs, path in results:
        print(f"  {path}")


if __name__ == "__main__":
    main()
