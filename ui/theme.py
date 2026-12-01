"""Visual design for the Streamlit app: global CSS plus animated HTML components.

Everything here returns HTML strings rendered with ``st.html``. All contract text
goes through ``esc`` (from ui.render). Animations are pure CSS and are switched
off for users who ask their OS for reduced motion.
"""

from __future__ import annotations

import html

from ui.render import esc

ACCENT = "#818CF8"
SEVERITY = {
    "high": ("#F87171", "rgba(248,113,113,0.14)"),
    "medium": ("#FBBF24", "rgba(251,191,36,0.14)"),
    "low": ("#34D399", "rgba(52,211,153,0.12)"),
}
STATUS = {
    "needs_review": ("Needs review", "#F87171"),
    "processed": ("Processed", "#34D399"),
    "failed": ("Failed", "#94A3B8"),
}

GLOBAL_CSS = """
<style>
:root {
  --cs-bg: #0A0F1E; --cs-surface: #111833; --cs-surface-2: #161F42;
  --cs-border: rgba(148,163,184,0.14); --cs-text: #E6E9F2; --cs-muted: #94A3B8;
  --cs-accent: #818CF8; --cs-accent-2: #C084FC; --cs-teal: #2DD4BF;
  --cs-ease: cubic-bezier(.2,.8,.2,1);
}

/* Page background: soft aurora glows behind the content. */
[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(900px 500px at 12% -10%, rgba(129,140,248,0.16), transparent 60%),
    radial-gradient(700px 420px at 95% 0%, rgba(192,132,252,0.12), transparent 60%),
    radial-gradient(800px 600px at 50% 120%, rgba(45,212,191,0.08), transparent 60%),
    var(--cs-bg);
}
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; max-width: 1180px; }

/* Sidebar */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, rgba(17,24,51,0.96), rgba(10,15,30,0.98));
  border-right: 1px solid var(--cs-border);
}
[data-testid="stSidebar"] [data-testid="stRadio"] label {
  border-radius: 10px; padding: 6px 8px; transition: background .2s var(--cs-ease);
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background: rgba(129,140,248,0.10); }

/* Buttons */
.stButton > button, .stDownloadButton > button {
  border-radius: 12px; border: 1px solid var(--cs-border);
  transition: transform .18s var(--cs-ease), box-shadow .18s var(--cs-ease), border-color .18s;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  transform: translateY(-1px); border-color: rgba(129,140,248,0.55);
  box-shadow: 0 8px 24px -10px rgba(129,140,248,0.55);
}
.stButton > button[kind="primary"] {
  background: linear-gradient(135deg, #6366F1, #A855F7); border: 0;
  background-size: 160% 160%; animation: cs-shift 6s ease infinite;
}

/* Expanders and bordered containers become soft cards */
[data-testid="stExpander"] details {
  border: 1px solid var(--cs-border) !important; border-radius: 14px !important;
  background: rgba(17,24,51,0.55); transition: border-color .2s, background .2s;
}
[data-testid="stExpander"] details:hover { border-color: rgba(129,140,248,0.45) !important; }

/* Chat */
[data-testid="stChatMessage"] {
  background: rgba(17,24,51,0.55); border: 1px solid var(--cs-border);
  border-radius: 16px; padding: 14px 16px; animation: cs-rise .45s var(--cs-ease) both;
}
[data-testid="stChatInput"] textarea { font-size: 0.98rem; }

/* Segmented control as a pill navigation bar */
[data-testid="stButtonGroup"] button { border-radius: 999px !important; }

mark { color: inherit; }

/* Logo badge */
.cs-logo { width: 38px; height: 38px; border-radius: 12px; display: grid; place-items: center;
  font-size: 1.25rem; color: #0A0F1E; background: linear-gradient(135deg, #818CF8, #C084FC);
  background-size: 180% 180%; animation: cs-shift 6s ease infinite;
  box-shadow: 0 6px 22px -8px rgba(192,132,252,.8); }

/* Risk gauge */
/* "\\3C number\\3E" is the CSS escape for the number type: st.html's sanitizer
   drops a whole style block if it contains a less-than sign followed by a letter. */
@property --cs-p { syntax: '\\3C number\\3E'; inherits: false; initial-value: 0; }
.cs-gauge { width: 132px; height: 132px; border-radius: 50%; flex: none; display: grid; place-items: center;
  background: conic-gradient(var(--cs-c) calc(var(--cs-p) * 1%), rgba(148,163,184,.14) 0);
  box-shadow: 0 0 34px -10px var(--cs-c); }
.cs-gauge-inner { width: 106px; height: 106px; border-radius: 50%; background: #0E1430;
  display: grid; place-items: center; text-align: center; align-content: center; }

.cs-check { color: #0A0F1E; font-weight: 800; font-size: .95rem; animation: cs-pop .35s var(--cs-ease) both; }
@keyframes cs-pop { from { transform: scale(.2); opacity: 0; } to { transform: scale(1); opacity: 1; } }

/* Disabled buttons: clearly inactive */
.stButton > button:disabled { opacity: .42; animation: none; transform: none; box-shadow: none; }

/* ---------- keyframes ---------- */
@keyframes cs-rise { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
@keyframes cs-fade { from { opacity: 0; } to { opacity: 1; } }
@keyframes cs-shift { 0%,100% { background-position: 0% 50%; } 50% { background-position: 100% 50%; } }
@keyframes cs-float { 0%,100% { transform: translate(0,0) scale(1); } 50% { transform: translate(18px,-14px) scale(1.06); } }
@keyframes cs-pulse { 0% { box-shadow: 0 0 0 0 var(--pulse); } 70% { box-shadow: 0 0 0 9px transparent; } 100% { box-shadow: 0 0 0 0 transparent; } }
@keyframes cs-dash { to { stroke-dashoffset: 0; } }
@keyframes cs-flow { to { background-position: 200% 0; } }
@keyframes cs-spin { to { transform: rotate(360deg); } }
@keyframes cs-blink { 0%,80%,100% { opacity: .25; transform: translateY(0); } 40% { opacity: 1; transform: translateY(-3px); } }
@keyframes cs-shimmer { from { background-position: -400px 0; } to { background-position: 400px 0; } }

/* ---------- shared component styles ---------- */
.cs-rise { animation: cs-rise .6s var(--cs-ease) both; }
.cs-card {
  background: linear-gradient(180deg, rgba(22,31,66,0.75), rgba(17,24,51,0.6));
  border: 1px solid var(--cs-border); border-radius: 16px; padding: 16px 18px;
  transition: transform .25s var(--cs-ease), border-color .25s, box-shadow .25s;
}
.cs-card:hover { transform: translateY(-3px); border-color: rgba(129,140,248,0.4);
  box-shadow: 0 18px 40px -24px rgba(129,140,248,0.6); }
.cs-label { color: var(--cs-muted); font-size: .78rem; letter-spacing: .08em; text-transform: uppercase; }
.cs-value { font-size: 1.6rem; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }
.cs-sub { color: var(--cs-muted); font-size: .82rem; margin-top: 2px; }
.cs-chip { display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px; border-radius: 999px;
  font-size: .78rem; font-weight: 600; border: 1px solid var(--cs-border); background: rgba(148,163,184,0.08); }
.cs-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; animation: cs-pulse 2s infinite; }
.cs-quote { border-left: 3px solid rgba(148,163,184,0.35); padding: 6px 12px; margin-top: 10px;
  color: #CBD5E1; font-size: .9rem; line-height: 1.55; background: rgba(10,15,30,0.35); border-radius: 0 10px 10px 0; }
.cs-grad { background: linear-gradient(120deg, #A5B4FC, #C084FC 45%, #5EEAD4); background-size: 200% auto;
  -webkit-background-clip: text; background-clip: text; color: transparent; animation: cs-shift 8s ease infinite; }

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
}
</style>
"""


# ----------------------------------------------------------------------------- brand


def brand() -> str:
    return """
<div style="display:flex;align-items:center;gap:11px;margin:2px 0 6px 0" class="cs-rise">
  <div class="cs-logo">⚖</div>
  <div>
    <div style="font-family:Fraunces,serif;font-weight:700;font-size:1.25rem;line-height:1">ContractSentinel</div>
    <div style="color:#94A3B8;font-size:.78rem;margin-top:3px">AI contract review · cited answers</div>
  </div>
</div>"""


# ----------------------------------------------------------------------------- welcome


def hero() -> str:
    features = [
        (
            "🧭",
            "Smart routing",
            "Each contract goes to the cheapest Gemini model that can handle it, with automatic fallback.",
        ),
        (
            "🔍",
            "41 clause types",
            "Extracts CUAD clause types as verbatim quotes, each verified against the source.",
        ),
        (
            "⚠️",
            "Explainable risk",
            "Rates every clause and flags contracts that need a lawyer, with a reason for each.",
        ),
        (
            "💬",
            "Cited copilot",
            "Ask anything. Every claim links to the exact clause it came from.",
        ),
    ]
    cards = "".join(
        f"""<div class="cs-card cs-rise" style="animation-delay:{0.35 + i * 0.09:.2f}s">
              <div style="font-size:1.5rem">{icon}</div>
              <div style="font-weight:650;margin-top:8px">{title}</div>
              <div class="cs-sub" style="margin-top:6px;line-height:1.5">{body}</div>
            </div>"""
        for i, (icon, title, body) in enumerate(features)
    )
    steps = ["Classify", "Extract", "Score risk", "Index", "Ask"]
    flow = "".join(
        f'<div class="cs-chip cs-rise" style="animation-delay:{0.8 + i * 0.12:.2f}s">'
        f'<span style="color:#A5B4FC">{i + 1}</span>{s}</div>'
        + (
            '<div style="flex:1;min-width:18px;height:2px;border-radius:2px;'
            "background:linear-gradient(90deg,transparent,#818CF8,#C084FC,transparent);"
            'background-size:200% 100%;animation:cs-flow 2.4s linear infinite"></div>'
            if i < len(steps) - 1
            else ""
        )
        for i, s in enumerate(steps)
    )
    return f"""
<div style="position:relative;overflow:hidden;border-radius:24px;padding:46px 40px 36px;
  border:1px solid rgba(148,163,184,0.14);
  background:linear-gradient(160deg, rgba(22,31,66,0.85), rgba(10,15,30,0.6))">
  <div style="position:absolute;width:380px;height:380px;border-radius:50%;left:-90px;top:-140px;
    background:radial-gradient(circle, rgba(129,140,248,0.45), transparent 65%);filter:blur(10px);
    animation:cs-float 9s ease-in-out infinite"></div>
  <div style="position:absolute;width:320px;height:320px;border-radius:50%;right:-80px;top:-60px;
    background:radial-gradient(circle, rgba(192,132,252,0.35), transparent 65%);filter:blur(10px);
    animation:cs-float 11s ease-in-out infinite reverse"></div>
  <div style="position:relative">
    <div class="cs-chip cs-rise" style="animation-delay:.05s">
      <span class="cs-dot" style="background:#2DD4BF;--pulse:rgba(45,212,191,.6)"></span>
      LangGraph · Gemini · Qdrant
    </div>
    <h1 class="cs-rise" style="font-family:Fraunces,serif;font-size:3.1rem;line-height:1.08;
      margin:18px 0 10px;animation-delay:.12s">
      Review contracts in seconds,<br><span class="cs-grad">with every answer cited.</span></h1>
    <p class="cs-rise" style="color:#A8B3CF;font-size:1.08rem;max-width:640px;line-height:1.6;
      animation-delay:.22s">Upload a contract or pick a sample in the sidebar. AI agents extract the
      clauses, flag the risky ones and answer your questions, quoting the exact text they rely on.</p>
    <div style="display:flex;align-items:center;gap:8px;margin-top:22px;flex-wrap:wrap">{flow}</div>
  </div>
</div>
<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px;margin-top:16px">
  {cards}
</div>
<p class="cs-rise" style="color:#64748B;font-size:.8rem;margin-top:18px;animation-delay:1.2s">
  Samples are public contracts from the CUAD dataset (CC BY 4.0). Not legal advice.</p>"""


# ----------------------------------------------------------------------------- progress


PIPELINE_STEPS = [
    ("classify", "Classify", "Contract type and complexity"),
    ("extract", "Extract", "41 CUAD clause types, grounded"),
    ("assess_risk", "Score risk", "Severity and reason per clause"),
    ("index", "Index", "Embed passages for the copilot"),
]


def stepper(done: set[str], title: str) -> str:
    """Pipeline progress: finished steps get a check, the next one pulses."""
    keys = [k for k, _, _ in PIPELINE_STEPS]
    active = next((k for k in keys if k not in done), None)
    items = []
    for i, (key, name, desc) in enumerate(PIPELINE_STEPS):
        if key in done:
            icon = '<span class="cs-check">✓</span>'
            ring = "background:linear-gradient(135deg,#34D399,#2DD4BF);"
            color = "#E6E9F2"
        elif key == active:
            icon = (
                '<div style="width:14px;height:14px;border-radius:50%;border:2px solid #A5B4FC;'
                'border-top-color:transparent;animation:cs-spin .8s linear infinite"></div>'
            )
            ring = "background:rgba(129,140,248,.18);--pulse:rgba(129,140,248,.55);animation:cs-pulse 1.6s infinite;"
            color = "#E6E9F2"
        else:
            icon = f'<span style="color:#64748B;font-size:.8rem">{i + 1}</span>'
            ring = "background:rgba(148,163,184,.10);"
            color = "#64748B"
        bar = ""
        if i < len(PIPELINE_STEPS) - 1:
            fill = "100%" if key in done else "0%"
            bar = (
                '<div style="flex:1;height:3px;border-radius:3px;background:rgba(148,163,184,.15);'
                f'margin:0 10px;position:relative;top:-14px"><div style="height:100%;width:{fill};'
                "border-radius:3px;background:linear-gradient(90deg,#34D399,#818CF8);"
                'transition:width .6s var(--cs-ease)"></div></div>'
            )
        items.append(
            f"""<div style="display:flex;flex-direction:column;align-items:center;min-width:92px">
                  <div style="width:32px;height:32px;border-radius:50%;display:grid;place-items:center;{ring}">{icon}</div>
                  <div style="font-weight:600;font-size:.86rem;margin-top:8px;color:{color}">{name}</div>
                  <div style="font-size:.72rem;color:#64748B;text-align:center;margin-top:2px">{desc}</div>
                </div>{bar}"""
        )
    return f"""
<div class="cs-card" style="padding:22px 24px">
  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:18px">
    <div style="font-weight:650">{html.escape(title)}</div>
    <div class="cs-chip"><span class="cs-dot" style="background:#818CF8;--pulse:rgba(129,140,248,.6)"></span>Working</div>
  </div>
  <div style="display:flex;align-items:flex-start">{"".join(items)}</div>
  <div style="height:10px;border-radius:6px;margin-top:20px;
    background:linear-gradient(90deg,rgba(148,163,184,.06) 0,rgba(148,163,184,.16) 40%,rgba(148,163,184,.06) 80%);
    background-size:800px 100%;animation:cs-shimmer 1.4s linear infinite"></div>
</div>"""


def typing_indicator(text: str = "Searching the contract and drafting a cited answer") -> str:
    dots = "".join(
        f'<span style="display:inline-block;width:6px;height:6px;border-radius:50%;'
        f'background:#A5B4FC;margin-left:4px;animation:cs-blink 1.2s {i * 0.15:.2f}s infinite"></span>'
        for i in range(3)
    )
    return f'<div class="cs-chip cs-rise" style="padding:8px 14px">{html.escape(text)}{dots}</div>'


# ----------------------------------------------------------------------------- contract header


def risk_gauge(score: int) -> str:
    """Circular gauge that fills from 0 to ``score`` (CSS conic-gradient)."""
    score = max(0, min(score, 100))
    color = "#F87171" if score >= 60 else "#FBBF24" if score >= 25 else "#34D399"
    return f"""
<style>@keyframes cs-fill-{score} {{ from {{ --cs-p: 0; }} to {{ --cs-p: {score}; }} }}</style>
<div class="cs-gauge" style="--cs-c:{color};animation:cs-fill-{score} 1.4s .2s var(--cs-ease) both">
  <div class="cs-gauge-inner">
    <div style="font-size:2.1rem;font-weight:700;line-height:1;color:{color}">{score}</div>
    <div style="color:#94A3B8;font-size:.68rem;letter-spacing:.1em;margin-top:4px">RISK / 100</div>
  </div>
</div>"""


def contract_header(
    name: str,
    contract_type: str | None,
    status: str,
    score: int,
    stats: list[tuple[str, str, str]],
) -> str:
    label, color = STATUS[status]
    chips = f'<span class="cs-chip"><span class="cs-dot" style="background:{color};--pulse:{color}99"></span>{label}</span>'
    if contract_type:
        chips += f' <span class="cs-chip">📄 {html.escape(contract_type)}</span>'
    cards = "".join(
        f"""<div class="cs-card cs-rise" style="animation-delay:{0.15 + i * 0.07:.2f}s">
              <div class="cs-label">{html.escape(lbl)}</div>
              <div class="cs-value">{html.escape(val)}</div>
              <div class="cs-sub">{html.escape(sub)}</div></div>"""
        for i, (lbl, val, sub) in enumerate(stats)
    )
    return f"""
<div class="cs-card cs-rise" style="display:flex;gap:28px;align-items:center;padding:22px 26px;flex-wrap:wrap">
  {risk_gauge(score)}
  <div style="flex:1;min-width:260px">
    <div style="font-family:Fraunces,serif;font-size:1.9rem;font-weight:700;line-height:1.15;
      word-break:break-word">{html.escape(name)}</div>
    <div style="margin-top:10px;display:flex;gap:8px;flex-wrap:wrap">{chips}</div>
  </div>
</div>
<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:14px 0 6px">
  {cards}
</div>"""


# ----------------------------------------------------------------------------- risks & clauses


def risk_summary(counts: dict[str, int]) -> str:
    total = sum(counts.values()) or 1
    segs = "".join(
        f'<div style="width:{100 * counts[s] / total:.1f}%;background:{SEVERITY[s][0]};'
        f'transform-origin:left;animation:cs-grow .9s {0.1 + i * 0.12:.2f}s var(--cs-ease) both"></div>'
        for i, s in enumerate(("high", "medium", "low"))
        if counts[s]
    )
    legend = "".join(
        f'<span class="cs-chip"><span style="width:8px;height:8px;border-radius:50%;'
        f'background:{SEVERITY[s][0]}"></span>{counts[s]} {s}</span>'
        for s in ("high", "medium", "low")
    )
    return f"""
<style>@keyframes cs-grow {{ from {{ transform: scaleX(0); }} to {{ transform: scaleX(1); }} }}</style>
<div class="cs-rise" style="margin:4px 0 14px">
  <div style="display:flex;height:10px;border-radius:999px;overflow:hidden;background:rgba(148,163,184,.12)">{segs}</div>
  <div style="display:flex;gap:8px;margin-top:10px;flex-wrap:wrap">{legend}</div>
</div>"""


def risk_cards(flags) -> str:
    out = []
    for i, f in enumerate(flags):
        fg, bg = SEVERITY[f.severity.value]
        out.append(
            f"""<div class="cs-card cs-rise" style="animation-delay:{min(i, 12) * 0.06:.2f}s;
                  border-left:4px solid {fg};background:linear-gradient(90deg,{bg},rgba(17,24,51,.55) 45%);
                  margin-bottom:12px">
                  <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
                    <span class="cs-chip" style="color:{fg};border-color:{fg}55;background:{bg}">{f.severity.value.upper()}</span>
                    <span style="font-weight:650">{html.escape(f.clause_type)}</span>
                  </div>
                  <div style="margin-top:8px;color:#CBD5E1;line-height:1.55">{esc(f.reason)}</div>
                  <div class="cs-quote">{esc(f.quote)}</div>
                </div>"""
        )
    return "".join(out)


def coverage_grid(found: dict[str, int], names: list[str], descriptions: dict[str, str]) -> str:
    """One tile per CUAD clause type; found types glow, missing ones are dim."""
    tiles = []
    for i, n in enumerate(names):
        k = found.get(n, 0)
        style = (
            "border-color:rgba(129,140,248,.55);background:linear-gradient(135deg,rgba(129,140,248,.22),rgba(192,132,252,.12));color:#E6E9F2"
            if k
            else "color:#64748B;background:rgba(148,163,184,.04)"
        )
        badge = (
            f'<span style="color:#A5B4FC;font-weight:700;margin-left:6px">{k}</span>' if k else ""
        )
        tiles.append(
            f'<div title="{html.escape(descriptions[n])}" class="cs-rise" '
            f'style="animation-delay:{i * 0.015:.3f}s;border:1px solid rgba(148,163,184,.14);'
            f'border-radius:10px;padding:7px 10px;font-size:.78rem;{style}">{html.escape(n)}{badge}</div>'
        )
    return (
        '<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:8px;'
        f'margin:6px 0 18px">{"".join(tiles)}</div>'
    )


def section_title(title: str, sub: str = "") -> str:
    sub_html = f'<div class="cs-sub">{html.escape(sub)}</div>' if sub else ""
    return (
        f'<div class="cs-rise" style="margin:6px 0 10px"><div style="font-family:Fraunces,serif;'
        f'font-size:1.35rem;font-weight:700">{html.escape(title)}</div>{sub_html}</div>'
    )
