"""HTML pieces for the web app. Everything from users or models is escaped here."""

from html import escape

from auditor.report import LABELS

COLOURS = {
    "prohibited": ("#a11212", "#fdeeee"),
    "high_risk": ("#9a4a00", "#fff4e5"),
    "transparency": ("#1f4fd8", "#edf2ff"),
    "minimal": ("#17703a", "#ebf8f0"),
    "insufficient_evidence": ("#4a5465", "#f1f3f6"),
}
NEXT = {
    "prohibited": "Do not use this system as described. Ask legal counsel to confirm.",
    "high_risk": "Not banned, but strict duties apply. Work through the gaps below.",
    "transparency": "Not banned, but people must be clearly told that AI is involved.",
    "minimal": "None of the special categories matched. Basic duties still apply.",
    "insufficient_evidence": "There is not enough evidence for an answer. Nothing was guessed.",
}
STATUS = {"met": ("#17703a", "Shown"), "partial": ("#9a4a00", "Partly shown"), "missing": ("#a11212", "Not shown")}

CSS = """<style>
.block-container{max-width:1080px;padding-top:3.2rem}
.hero h1{font-size:2.1rem;margin:0 0 .3rem;letter-spacing:-.02em;padding:0}
.hero p{color:#4a5465;font-size:1.05rem;margin:0 0 .6rem;max-width:46rem}
.verdict{border-radius:12px;padding:1.2rem 1.4rem;border:1px solid}
.verdict .risk{font-size:1.6rem;font-weight:700;line-height:1.25;margin-bottom:.3rem}
.verdict p{margin:.25rem 0;color:#17202e}
.facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:.8rem;margin:.9rem 0}
.card{border:1px solid #dde2ea;border-radius:10px;padding:.9rem 1.1rem;background:#fff}
.card b{display:block;margin-bottom:.2rem}
.card .src{color:#1f4fd8;font-weight:600;font-size:.88rem}
.card blockquote{margin:.5rem 0 0;padding:.1rem 0 .1rem .8rem;border-left:3px solid #c5cedd;color:#4a5465}
.stack{display:grid;gap:.7rem}
.gap{display:grid;grid-template-columns:7.2rem 1fr;gap:.9rem;padding:.8rem 0;border-top:1px solid #e6eaf0}
.gap:first-child{border-top:0}
.pill{font-weight:600;font-size:.9rem}
.muted{color:#4a5465;font-size:.92rem}
@media(max-width:640px){.gap{grid-template-columns:1fr;gap:.2rem}.hero h1{font-size:1.6rem}}
</style>"""


def hero() -> str:
    return (
        '<div class="hero"><h1>Bank AI Act Auditor</h1><p>Describe an AI system your bank uses. Get its risk class '
        "under the EU AI Act, the deadlines, and what is missing. Every quote is checked against the law.</p></div>"
    )


def verdict(classification: dict) -> str:
    risk = classification["risk"]
    colour, background = COLOURS[risk]
    return (
        f'<div class="verdict" style="background:{background};border-color:{colour}40">'
        f'<div class="risk" style="color:{colour}">{LABELS[risk]}</div>'
        f"<p>{escape(classification['reasoning'])}</p><p><strong>{NEXT[risk]}</strong></p></div>"
    )


def answer(text: str) -> str:
    return (
        '<div class="verdict" style="background:#edf2ff;border-color:#1f4fd840">'
        f'<div class="risk" style="color:#1f4fd8">Answer</div><p>{escape(text)}</p></div>'
    )


def data_protection_note() -> str:
    return (
        '<div class="verdict" style="background:#fff4e5;border-color:#9a4a0040"><p><strong>Personal data: the AI Act '
        "is only half of the answer.</strong></p><p>Data protection law (GDPR) also applies, and this tool does not "
        "cover it (Art. 2(7) of the AI Act). Before you use client data, ask your data protection officer about the "
        "legal basis, what clients were told, how little data you need, and how to delete it later.</p></div>"
    )


def facts(items: list[dict]) -> str:
    cards = "".join(
        f'<div class="card"><b>{escape(f["label"])}</b>{escape(f["text"])}'
        f'<div class="src" title="{escape(f["quote"])}">{escape(f["provision_id"])}</div></div>'
        for f in items
    )
    return f'<div class="facts">{cards}</div>'


def claims(items: list[dict]) -> str:
    cards = "".join(
        f'<div class="card"><b>{escape(c["statement"])}</b><span class="src">{escape(c["provision_id"])}</span>'
        f"<blockquote>{escape(c['quote'])}</blockquote></div>"
        for c in items
    )
    return f'<div class="stack">{cards}</div>'


def gaps(items: list[dict]) -> str:
    rows = ""
    for g in sorted(items, key=lambda g: ["missing", "partial", "met"].index(g["status"])):
        colour, label = STATUS[g["status"]]
        seen = f'<div class="muted">You wrote: “{escape(g["system_evidence"])}”</div>' if g["system_evidence"] else ""
        rows += (
            f'<div class="gap"><div class="pill" style="color:{colour}">{label}</div><div>'
            f"<strong>{escape(g['obligation']['statement'])}</strong> "
            f'<span class="muted" title="{escape(g["obligation"]["quote"])}">{escape(g["obligation"]["provision_id"])}'
            f"</span><div>{escape(g['action'])}</div>{seen}</div></div>"
        )
    return f"<div>{rows}</div>"


def provision(p) -> str:
    return (
        f'<div class="card"><b>{escape(p.title)}</b><span class="src">{escape(p.id)}</span>'
        f'<div style="margin-top:.4rem">{escape(p.text)}</div></div>'
    )


def printable(markdown_text: str) -> str:
    """A self-contained page that opens in any browser and prints to PDF."""
    from markdown_it import MarkdownIt

    body = MarkdownIt("commonmark", {"html": False}).enable("table").render(markdown_text)
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>EU AI Act audit</title><style>'
        "body{font:16px/1.55 system-ui,sans-serif;max-width:46rem;margin:2.5rem auto;padding:0 1rem;color:#17202e}"
        "table{border-collapse:collapse;width:100%}th,td{border:1px solid #cfd6e1;padding:.45rem;text-align:left;"
        "vertical-align:top}th{background:#f4f6fa}h1,h2{line-height:1.25}</style>" + body + "</html>"
    )
