"""Show notes: make every source used in an episode visible and checkable.

Writes two sidecars next to the audio:
  <stem>.notes.json  — structured, read by the RSS feed
  <stem>.md          — human-readable, for reading on the laptop

The RSS description is built from the JSON so sources are clickable in
Apple Podcasts.
"""
import html
import json
import pathlib

from .config import episode_date


def _items(basket: dict) -> list[tuple[str, dict]]:
    """Flatten a basket into (section_label, item) pairs."""
    out = []
    for i, n in enumerate(basket.get("news", []), 1):
        out.append((f"News {i}", n))
    if basket.get("try"):
        out.append(("Worth trying", basket["try"]))
    if basket.get("interesting"):
        out.append(("One interesting thing", basket["interesting"]))
    return out


VERDICT_NOTE = {
    "supported": "Sources confirmed this as described.",
    "partial": "Sources confirmed the underlying thing but the framing was corrected before scripting.",
}


def build_notes(basket: dict, episode_title: str, audio_name: str) -> dict:
    """Structured show-notes payload."""
    sections = []
    for label, item in _items(basket):
        sections.append({
            "section": label,
            "topic": item.get("topic", ""),
            "domain": item.get("domain", ""),
            "verdict": item.get("verdict", ""),
            "primary_source": item.get("source_url", ""),
            "primary_source_title": item.get("source_title", ""),
            "primary_source_name": item.get("source_name", ""),
            "primary_source_date": item.get("source_date", ""),
            # The interesting item used to be model-originated and carried a
            # "verifiable_anchor" instead of a source. It now binds to a real
            # archive document like every other item, so the editorial connection
            # the hosts draw is what's worth recording here.
            "anchor": item.get("angle", "") if "interesting" in label.lower() else "",
            "research_sources": item.get("source_urls", []) or [],
        })
    return {
        "title": episode_title,
        "date": episode_date().isoformat(),
        "audio": audio_name,
        "rationale": basket.get("rationale", ""),
        "sections": sections,
    }


def to_markdown(notes: dict) -> str:
    lines = [f"# {notes['title']}", "", f"*{notes['date']}*", ""]
    if notes.get("rationale"):
        lines += [f"**Why these items:** {notes['rationale']}", ""]
    lines += ["---", ""]

    for s in notes["sections"]:
        lines.append(f"## {s['section']}: {s['topic']}")
        meta = [x for x in [s.get("domain"), s.get("primary_source_date")] if x]
        if meta:
            lines.append(f"*{' · '.join(meta)}*")
        lines.append("")
        if s.get("primary_source"):
            title = s.get("primary_source_title") or s["primary_source"]
            src = s.get("primary_source_name", "")
            lines.append(f"**Primary source:** [{title}]({s['primary_source']}){f' — {src}' if src else ''}")
            lines.append("")
        if s.get("anchor"):
            lines.append(f"**Anchor:** {s['anchor']}")
            lines.append("")
        extra = [u for u in s.get("research_sources", []) if u != s.get("primary_source")]
        if extra:
            lines.append(f"**Also consulted ({len(extra)}):**")
            lines += [f"- <{u}>" for u in extra]
            lines.append("")
        note = VERDICT_NOTE.get(s.get("verdict", ""))
        if note:
            lines.append(f"> {note}")
            lines.append("")

    lines += ["---", "",
              "*Every claim in this episode traces to the sources above. "
              "Items that could not be verified were dropped before scripting.*"]
    return "\n".join(lines)


def to_html(notes: dict) -> str:
    """HTML for the RSS description — renders as clickable notes in podcast apps."""
    e = html.escape
    parts = []
    if notes.get("rationale"):
        parts.append(f"<p><em>{e(notes['rationale'])}</em></p>")

    for s in notes["sections"]:
        parts.append(f"<h3>{e(s['section'])}: {e(s['topic'])}</h3>")
        if s.get("primary_source"):
            title = e(s.get("primary_source_title") or s["primary_source"])
            parts.append(f'<p><strong>Source:</strong> <a href="{e(s["primary_source"])}">{title}</a></p>')
        if s.get("anchor"):
            parts.append(f"<p><strong>Anchor:</strong> {e(s['anchor'])}</p>")
        extra = [u for u in s.get("research_sources", []) if u != s.get("primary_source")]
        if extra:
            links = "".join(f'<li><a href="{e(u)}">{e(u)}</a></li>' for u in extra)
            parts.append(f"<p><strong>Also consulted:</strong></p><ul>{links}</ul>")

    parts.append("<p><small>Every claim traces to the sources above. "
                 "Unverifiable items were dropped before scripting.</small></p>")
    return "\n".join(parts)


def write_notes(basket: dict, episode_title: str, audio_path: pathlib.Path) -> pathlib.Path:
    """Write both sidecars next to the audio. Returns the markdown path."""
    notes = build_notes(basket, episode_title, audio_path.name)
    stem_path = audio_path.with_suffix("")
    json_path = stem_path.with_suffix(".notes.json")
    md_path = stem_path.with_suffix(".md")
    json_path.write_text(json.dumps(notes, indent=2))
    md_path.write_text(to_markdown(notes))
    return md_path


def load_notes(audio_path: pathlib.Path) -> dict | None:
    """Load the notes sidecar for an episode, if present."""
    p = audio_path.with_suffix("").with_suffix(".notes.json")
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            return None
    return None
