"""Pure HTML helpers for the Streamlit UI (kept separate so they are unit-testable).

All contract text is HTML-escaped. "$" is escaped too because Streamlit's
Markdown renderer would otherwise treat dollar amounts as LaTeX.
"""

from __future__ import annotations

import html
from dataclasses import dataclass

# Translucent backgrounds read well on both the light and the dark theme.
SEVERITY_BG = {
    "high": "rgba(220, 38, 38, 0.28)",
    "medium": "rgba(234, 179, 8, 0.32)",
    "low": "rgba(34, 197, 94, 0.22)",
    "clause": "rgba(59, 130, 246, 0.20)",
    "cite": "rgba(168, 85, 247, 0.30)",
}


def esc(text: str) -> str:
    return html.escape(text).replace("$", "&#36;").replace("\n", "<br>")


@dataclass(frozen=True)
class Highlight:
    start: int
    end: int
    kind: str  # key of SEVERITY_BG
    label: str = ""


def highlight(text: str, spans: list[Highlight], start: int = 0, end: int | None = None) -> str:
    """Render text[start:end] as HTML with non-overlapping highlights.

    Earlier spans in ``spans`` win when two overlap, so pass the most important first.
    """
    end = len(text) if end is None else end
    chosen: list[Highlight] = []
    for h in spans:
        s, e = max(h.start, start), min(h.end, end)
        if s >= e or any(s < c.end and c.start < e for c in chosen):
            continue
        chosen.append(Highlight(s, e, h.kind, h.label))
    chosen.sort(key=lambda h: h.start)

    out, pos = [], start
    for h in chosen:
        out.append(esc(text[pos : h.start]))
        title = f' title="{html.escape(h.label)}"' if h.label else ""
        out.append(
            f'<mark style="background:{SEVERITY_BG[h.kind]};color:inherit;'
            f'border-radius:3px;padding:0 1px"{title}>{esc(text[h.start : h.end])}</mark>'
        )
        pos = h.end
    out.append(esc(text[pos:end]))
    return "".join(out)


def context_window(text: str, start: int, end: int, pad: int = 300) -> tuple[int, int]:
    """Expand [start, end) to roughly ``pad`` chars each side, snapping to whitespace."""
    s, e = max(0, start - pad), min(len(text), end + pad)
    if s > 0:
        sp = text.find(" ", s, start)
        s = sp + 1 if sp != -1 else s
    if e < len(text):
        sp = text.rfind(" ", end, e)
        e = sp if sp != -1 else e
    return s, e


def scroll_box(inner_html: str, height_px: int = 520) -> str:
    return (
        f'<div style="max-height:{height_px}px;overflow-y:auto;padding:12px 14px;'
        "border:1px solid rgba(128,128,128,0.35);border-radius:8px;"
        'font-size:0.9rem;line-height:1.55">'
        f"{inner_html}</div>"
    )


def quote_block(text: str) -> str:
    return (
        '<div style="border-left:3px solid rgba(128,128,128,0.5);padding:4px 12px;'
        f'margin:4px 0 8px 0;opacity:0.92">{esc(text)}</div>'
    )
