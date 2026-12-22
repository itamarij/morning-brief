"""Thin mlx_lm wrapper with a JSON-mode helper.

Loads the LLM once and reuses it. Provides:
  llm_chat(system, user, max_tokens) -> str
  llm_json(system, user, max_tokens) -> dict (with retry on parse failure)
"""
import json
import re
import sys
from functools import lru_cache

from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

from .config import LLM_MODEL


@lru_cache(maxsize=1)
def _get_model():
    print(f"[llm] loading {LLM_MODEL}...", file=sys.stderr)
    model, tokenizer = load(LLM_MODEL)
    print("[llm] loaded.", file=sys.stderr)
    return model, tokenizer


def _apply_chat_template(system: str, user: str) -> str:
    _, tokenizer = _get_model()
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    # Qwen 3.x is a reasoning model. Disable "thinking" mode so it emits the
    # JSON directly instead of a long <think>...</think> preamble that eats
    # max_tokens before any useful output appears.
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
    except TypeError:
        # Older tokenizer without enable_thinking kwarg — fall back to /no_think suffix
        messages[-1]["content"] = messages[-1]["content"] + "\n\n/no_think"
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )


def llm_chat(system: str, user: str, max_tokens: int = 1024, temperature: float = 0.7) -> str:
    """One-shot chat call. Returns raw string response."""
    model, tokenizer = _get_model()
    prompt = _apply_chat_template(system, user)
    sampler = make_sampler(temp=temperature)
    text = generate(
        model, tokenizer,
        prompt=prompt,
        max_tokens=max_tokens,
        sampler=sampler,
        verbose=False,
    )
    return text.strip()


def _balanced_spans(text: str):
    """Yield substrings that are brace/bracket-balanced, outermost first.

    A greedy regex fails on output with trailing prose or multiple objects;
    scanning for real balance (while respecting strings and escapes) does not.
    """
    opens = {"{": "}", "[": "]"}
    for i, ch in enumerate(text):
        if ch not in opens:
            continue
        want = opens[ch]
        depth = 0
        in_str = False
        esc = False
        for j in range(i, len(text)):
            c = text[j]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c in opens:
                depth += 1
            elif c in ("}", "]"):
                depth -= 1
                if depth == 0:
                    if c == want:
                        yield text[i:j + 1]
                    break


def _extract_json(text: str) -> dict:
    """Best-effort JSON extraction: raw, fenced, or embedded in prose.

    Always returns a dict. The raw and fenced paths used to return whatever
    json.loads produced, so a model answering with a top-level list handed a
    list back to callers annotated for a dict — selector, research and interview
    all do result.get(...) and would raise AttributeError mid-episode. When the
    top level is not an object, fall through to the span scanner, which picks
    the largest embedded object and finds the payload inside the wrapper.
    """
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    fence = re.search(r"```(?:json)?\s*(.+?)\s*```", text, re.DOTALL)
    if fence:
        try:
            parsed = json.loads(fence.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    best = None
    for span in _balanced_spans(text):
        try:
            parsed = json.loads(span)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            # Prefer the largest valid object found
            if best is None or len(span) > best[0]:
                best = (len(span), parsed)
    if best:
        return best[1]

    raise ValueError(f"Could not extract JSON from LLM response:\n{text[:500]}")


def _closers_for(frag: str) -> str | None:
    """The bracket sequence that would close `frag`, or None if it can't be closed."""
    depth: list[str] = []
    in_str = esc = False
    for c in frag:
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth.append("}")
        elif c == "[":
            depth.append("]")
        elif c in "}]":
            if not depth or depth[-1] != c:
                return None
            depth.pop()
    if in_str or not depth:
        return None
    return "".join(reversed(depth))


def _repair_truncated_json(text: str) -> dict | None:
    """Salvage a JSON object that was cut off mid-generation.

    Hitting max_tokens part-way through a large object is the dominant cause of
    parse failure here, and re-rolling the whole call is the most expensive
    possible response — a truncated script costs ~4600 tokens (2.7 min) to
    regenerate. Almost all of that output is valid; only the tail is broken.
    Cut back to the last complete element, close the open brackets, and keep it.
    """
    start = text.find("{")
    if start < 0:
        return None
    buf = text[start:]

    # Candidate cut points, latest first: end of buffer, then each structural
    # boundary that isn't inside a string.
    cuts, in_str, esc = [len(buf)], False, False
    for i, c in enumerate(buf):
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c in ",}]":
            cuts.append(i if c == "," else i + 1)

    for cut in sorted(set(cuts), reverse=True):
        frag = buf[:cut].rstrip().rstrip(",")
        closers = _closers_for(frag)
        if closers is None:
            continue
        try:
            parsed = json.loads(frag + closers)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and parsed:
            return parsed
    return None


def llm_json(system: str, user: str, max_tokens: int = 2048, temperature: float = 0.7, retries: int = 2) -> dict:
    """Chat call that expects JSON back.

    Recovery order matters for wall-clock time: parse, then repair a truncated
    object, and only then regenerate. A retry at the same token budget tends to
    truncate at the same place, so each retry also raises the ceiling and lowers
    the temperature rather than re-rolling identical settings.
    """
    system_with_json = system + "\n\nRespond ONLY with valid JSON. No prose before or after."
    last_err = None
    budget, temp = max_tokens, temperature
    for attempt in range(retries + 1):
        raw = llm_chat(system_with_json, user, max_tokens=budget, temperature=temp)
        try:
            return _extract_json(raw)
        except ValueError as e:
            last_err = e

        repaired = _repair_truncated_json(raw)
        if repaired is not None:
            print(f"[llm] recovered truncated JSON ({len(raw)} chars, "
                  f"{len(repaired)} top-level keys) — no regeneration needed",
                  file=sys.stderr)
            return repaired

        if attempt < retries:
            budget = int(budget * 1.5)
            temp = max(0.1, temp * 0.6)
            print(f"[llm] JSON parse failed (attempt {attempt+1}/{retries+1}); "
                  f"retrying at max_tokens={budget}, temp={temp:.2f}", file=sys.stderr)
    raise RuntimeError(f"LLM never returned valid JSON after {retries+1} attempts: {last_err}")
