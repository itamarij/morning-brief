#!/usr/bin/env python3
"""Configure the show's two hosts: their names, voices and personas.

Voice cloning fails quietly on bad input — a three-second phone recording with
room echo produces a voice that is subtly wrong and gives no error — so this
checks the audio before writing anything.

    python cli/setup_hosts.py            # walk through it
    python cli/setup_hosts.py --check    # validate what's already configured
    python cli/setup_hosts.py --record   # record the clips from your mic
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import argparse
import json
import shutil
import subprocess

import soundfile as sf

from engine.config import VOICES_DIR, HOSTS_FILE, N_HOSTS

# Calibrated against clips that are known to clone well in this pipeline.
IDEAL_MIN_S, IDEAL_MAX_S = 8, 30
HARD_MIN_S, HARD_MAX_S = 3, 120


def inspect(path: pathlib.Path) -> tuple[list[str], list[str]]:
    """Return (errors, warnings) for a candidate reference clip."""
    errors, warnings = [], []
    if not path.exists():
        return [f"no such file: {path}"], []
    try:
        info = sf.info(str(path))
    except Exception as e:
        return [f"not readable as audio ({type(e).__name__}: {e})"], []

    d = info.duration
    if d < HARD_MIN_S:
        errors.append(f"only {d:.1f}s — too short to clone a voice from")
    elif d > HARD_MAX_S:
        errors.append(f"{d:.1f}s — far longer than needed, trim it")
    elif d < IDEAL_MIN_S:
        warnings.append(f"{d:.1f}s is on the short side; {IDEAL_MIN_S}-{IDEAL_MAX_S}s clones best")
    elif d > IDEAL_MAX_S:
        warnings.append(f"{d:.1f}s is longer than needed; {IDEAL_MIN_S}-{IDEAL_MAX_S}s is plenty")

    if info.channels > 1:
        warnings.append(f"{info.channels} channels — will be mixed to mono")
    if info.samplerate < 16000:
        warnings.append(f"{info.samplerate} Hz is low; 22-24 kHz gives a cleaner clone")
    return errors, warnings


def describe(path: pathlib.Path) -> str:
    try:
        i = sf.info(str(path))
        return f"{i.duration:.1f}s · {i.samplerate} Hz · {i.channels}ch"
    except Exception:
        return "unreadable"


def record(dest: pathlib.Path, seconds: int = 20) -> bool:
    """Record a reference clip from the default mic via sox."""
    if not shutil.which("sox"):
        print("  sox is not installed (brew install sox) — point at a file instead")
        return False
    # config/voices/ holds only gitignored files, so a fresh clone does not have
    # the directory at all and sox fails to open its output.
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  Recording {seconds}s. Read naturally, as if explaining something.")
    input("  Press Enter to start...")
    r = subprocess.run(["sox", "-d", "-r", "24000", "-c", "1", str(dest),
                        "trim", "0", str(seconds)])
    return r.returncode == 0 and dest.exists()


def check_only() -> int:
    if not HOSTS_FILE.exists():
        print(f"No {HOSTS_FILE.name}. Run without --check to create one.")
        return 1
    data = json.loads(HOSTS_FILE.read_text())
    hosts = data.get("hosts", [])
    print(f"{HOSTS_FILE.name}: {len(hosts)} host(s)\n")
    bad = 0
    if len(hosts) != N_HOSTS:
        print(f"  ERROR: needs exactly {N_HOSTS} hosts, found {len(hosts)}")
        bad += 1
    for h in hosts:
        ref = VOICES_DIR / h.get("voice", "")
        errs, warns = inspect(ref)
        status = "ERROR" if errs else ("ok" if not warns else "ok*")
        print(f"  [{status:5}] {h.get('id','?'):8} {h.get('voice','?'):26} {describe(ref)}")
        for e in errs:
            print(f"            ! {e}"); bad += 1
        for w in warns:
            print(f"            - {w}")
        persona = h.get("persona", "")
        if len(persona) < 30:
            print("            - persona is very short; the writer has little to work from")
    return 1 if bad else 0


def prompt_host(n: int, use_mic: bool) -> dict:
    print(f"\n--- Host {n} of {N_HOSTS} ---")
    host_id = ""
    while not host_id:
        host_id = input("  Name (a short first name reads best): ").strip().upper()

    dest = VOICES_DIR / f"{host_id.lower()}_ref.wav"
    while True:
        if use_mic:
            if record(dest):
                src = dest
            else:
                use_mic = False
                continue
        else:
            raw = input("  Path to a voice clip (8-30s, mono): ").strip().strip("'\"")
            src = pathlib.Path(raw).expanduser()

        errs, warns = inspect(src)
        for w in warns:
            print(f"    note: {w}")
        if errs:
            for e in errs:
                print(f"    problem: {e}")
            print("    Try another clip.")
            use_mic = False
            continue
        if src != dest:
            VOICES_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
        print(f"    accepted -> config/voices/{dest.name}  ({describe(dest)})")
        break

    print("  How does this host talk? Register, pacing, what they push back on.")
    persona = input("  Persona: ").strip()
    while len(persona) < 30:
        persona = input("  A bit more detail — the writer uses this verbatim: ").strip()

    return {"id": host_id, "voice": dest.name, "persona": persona}


def main():
    ap = argparse.ArgumentParser(description="Configure the show's two hosts.")
    ap.add_argument("--check", action="store_true", help="validate the current config")
    ap.add_argument("--record", action="store_true", help="record clips from the mic")
    args = ap.parse_args()

    if args.check:
        return check_only()

    if HOSTS_FILE.exists():
        print(f"{HOSTS_FILE.name} already exists. This will overwrite it.")
        if input("Continue? [y/N] ").strip().lower() not in ("y", "yes"):
            return 0

    hosts = [prompt_host(i, args.record) for i in range(1, N_HOSTS + 1)]
    HOSTS_FILE.write_text(json.dumps({"hosts": hosts}, indent=2) + "\n")
    print(f"\nWrote {HOSTS_FILE}")
    print("Verify any time with: python cli/setup_hosts.py --check")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
