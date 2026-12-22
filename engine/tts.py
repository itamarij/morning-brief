"""TTS renderer: segmented script → single wav file, with 2 cloned voices.

Accepts either:
  - a flat list of turns [{speaker, text}, ...]  (legacy v1)
  - a list of segments   [{segment, turns:[...]}, ...] (v2)
"""
import pathlib
import subprocess
import sys
from functools import lru_cache

import numpy as np
import soundfile as sf

from mlx_audio.tts.utils import load_model

from .config import (
    TTS_MODEL, VOICE_REFS, INTRO_MUSIC, MUSIC_GAP_BEFORE_MS, MUSIC_GAP_AFTER_MS,
)


SAMPLE_RATE = 24000
PAUSE_BETWEEN_SPEAKERS_MS = 350
PAUSE_WITHIN_SPEAKER_MS = 150
PAUSE_BETWEEN_SEGMENTS_MS = 2800  # long enough to clearly signal "next section" without music
PAUSE_BEFORE_SIGNOFF_MS = 1200    # a short closer doesn't need the full section break

# Music is mixed to sit slightly below speech so the transition isn't jarring.
MUSIC_RELATIVE_LEVEL = 0.85


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0


def _match_level(audio: np.ndarray, target_rms: float) -> np.ndarray:
    """Scale audio to a target RMS, with headroom protection against clipping."""
    cur = _rms(audio)
    if cur <= 1e-6 or target_rms <= 1e-6:
        return audio
    scaled = audio * (target_rms / cur)
    peak = float(np.abs(scaled).max()) if scaled.size else 0.0
    if peak > 0.99:
        scaled = scaled * (0.99 / peak)
    return scaled.astype(np.float32)


@lru_cache(maxsize=1)
def _get_tts():
    print(f"[tts] loading {TTS_MODEL}...", file=sys.stderr)
    model = load_model(TTS_MODEL)
    print("[tts] loaded.", file=sys.stderr)
    return model


def _silence(ms: int) -> np.ndarray:
    return np.zeros(int(SAMPLE_RATE * ms / 1000), dtype=np.float32)


def _load_intro_music() -> np.ndarray | None:
    """Load the intro music bed, resampled/mono-ed to match the speech track."""
    if not INTRO_MUSIC.exists():
        print(f"[tts] no intro music at {INTRO_MUSIC}, skipping", file=sys.stderr)
        return None
    audio, sr = sf.read(str(INTRO_MUSIC), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        # linear resample — fine for a music bed
        n = int(len(audio) * SAMPLE_RATE / sr)
        audio = np.interp(
            np.linspace(0, len(audio) - 1, n),
            np.arange(len(audio)),
            audio,
        ).astype(np.float32)
    print(f"[tts] intro music: {len(audio)/SAMPLE_RATE:.1f}s", file=sys.stderr)
    return audio


def _render_one(text: str, ref_audio_path: str) -> np.ndarray:
    model = _get_tts()
    chunks = []
    for result in model.generate(text=text, ref_audio=ref_audio_path):
        audio = np.asarray(result.audio).astype(np.float32)
        if audio.ndim > 1:
            audio = audio.squeeze()
        chunks.append(audio)
    if not chunks:
        return np.array([], dtype=np.float32)
    return np.concatenate(chunks)


def _render_turns(turns: list[dict], prev_speaker: str | None) -> tuple[np.ndarray, str | None]:
    """Render a sequence of turns to concatenated audio."""
    pieces = []
    for j, turn in enumerate(turns):
        speaker = turn["speaker"]
        text = turn["text"].strip()
        if not text:
            continue
        ref = VOICE_REFS[speaker]

        if pieces or prev_speaker is not None:
            pause_ms = PAUSE_BETWEEN_SPEAKERS_MS if speaker != prev_speaker else PAUSE_WITHIN_SPEAKER_MS
            pieces.append(_silence(pause_ms))

        try:
            audio = _render_one(text, ref)
            if audio.size > 0:
                pieces.append(audio)
        except Exception as e:
            print(f"[tts]   turn skipped: {e}", file=sys.stderr)
            continue

        prev_speaker = speaker

    if not pieces:
        return np.array([], dtype=np.float32), prev_speaker
    return np.concatenate(pieces), prev_speaker


def render_script(script, output_path: str):
    """Render either a flat turn list OR a segmented script."""
    # Detect format
    if script and isinstance(script[0], dict) and "turns" in script[0]:
        segments = script
    else:
        # Wrap flat turn list into a single segment
        segments = [{"segment": "body", "turns": script}]

    total_segments = len(segments)
    all_pieces = []
    speech_pieces = []          # speech only, for loudness reference
    music_slot = None           # index in all_pieces where music goes
    prev_speaker = None
    music = _load_intro_music()

    just_played_music = False

    for i, seg in enumerate(segments, 1):
        seg_name = seg.get("segment", f"seg{i}")
        seg_turns = seg.get("turns", [])
        print(f"[tts] {i}/{total_segments} segment={seg_name} ({len(seg_turns)} turns)", file=sys.stderr)

        # The music already supplies its own trailing gap; adding a full segment
        # break on top of it leaves a dead 3+ seconds before the intro.
        if all_pieces and not just_played_music:
            gap = PAUSE_BEFORE_SIGNOFF_MS if seg_name == "sign_off" else PAUSE_BETWEEN_SEGMENTS_MS
            all_pieces.append(_silence(gap))
            prev_speaker = None
        just_played_music = False

        seg_audio, prev_speaker = _render_turns(seg_turns, prev_speaker)
        if seg_audio.size > 0:
            all_pieces.append(seg_audio)
            speech_pieces.append(seg_audio)

        # Theme music lands right after the cold open. Reserve the slot now and
        # fill it after we know the speech loudness to match against.
        if music is not None and music_slot is None and seg_name == "cold_open":
            all_pieces.append(_silence(MUSIC_GAP_BEFORE_MS))
            music_slot = len(all_pieces)
            all_pieces.append(None)  # placeholder
            all_pieces.append(_silence(MUSIC_GAP_AFTER_MS))
            prev_speaker = None
            just_played_music = True

    if not speech_pieces:
        raise RuntimeError("TTS produced no audio")

    # Level-match the music to the speech so the cut isn't jarring.
    if music_slot is not None:
        speech_rms = _rms(np.concatenate(speech_pieces))
        leveled = _match_level(music, speech_rms * MUSIC_RELATIVE_LEVEL)
        all_pieces[music_slot] = leveled
        print(f"[tts] music matched to speech "
              f"(speech rms {speech_rms:.4f} -> music rms {_rms(leveled):.4f})", file=sys.stderr)
    else:
        all_pieces = [p for p in all_pieces if p is not None]

    full = np.concatenate([p for p in all_pieces if p is not None])
    sf.write(output_path, full, SAMPLE_RATE)
    duration = len(full) / SAMPLE_RATE
    print(f"[tts] wrote {output_path} ({duration:.1f}s)", file=sys.stderr)

    mp3_path = _encode_mp3(output_path)
    if mp3_path:
        print(f"[tts] wrote {mp3_path}", file=sys.stderr)
    return duration


def _encode_mp3(wav_path: str) -> str | None:
    """Encode an MP3 next to the wav. Podcast apps sync it far faster."""
    mp3_path = str(pathlib.Path(wav_path).with_suffix(".mp3"))
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", wav_path,
             "-codec:a", "libmp3lame", "-b:a", "96k", "-ac", "1", mp3_path],
            check=True,
        )
        return mp3_path
    except Exception as e:
        print(f"[tts] mp3 encode failed ({e}); wav is still available", file=sys.stderr)
        return None
