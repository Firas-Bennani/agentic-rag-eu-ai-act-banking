"""Turn the consolidated AI Act PDF into citable provisions.

python -m auditor.corpus data/ai_act.pdf   (or a .txt copy of the EUR-Lex page)
"""

import json
import re
import sys
from pathlib import Path

from auditor.config import settings
from auditor.schemas import Provision

SPLIT_ABOVE = 1800  # longer paragraphs are split into their lettered points

ARTICLE = re.compile(r"^Article (\d+)([a-z]?)$")
ANNEX = re.compile(r"^ANNEX ([IVXL]+)$")
PARAGRAPH = re.compile(r"^(\d+)([a-z]?)\.(?:\s+(.*))?$")
NUMBERED_POINT = re.compile(r"^\((\d+)([a-z]?)\)\s*(.*)$")
LETTER_POINT = re.compile(r"^\(([a-z])([a-z]?)\)\s*(.*)$")
STRUCTURE = re.compile(r"^(CHAPTER [IVXL]+|SECTION \d+)$")
FOOTNOTES = re.compile(r"^\( ?\*? ?1 ?\) ")
NOISE = re.compile(r"^(0?2024R1689\b.*|▼\s*\w+|\d{1,3}|_{3,})$")


def clean(text: str) -> list[str]:
    text = re.sub(r"[►◄]\s*(?:[BMC]\d*\b)?", "", text.replace("\u00a0", " "))
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    out = []
    for line in lines:
        if FOOTNOTES.match(line) and out and any(x.startswith("ANNEX XIV") for x in out):
            break  # the footnotes of the whole Act follow its last annex
        if line and not NOISE.match(line):
            out.append(line)
    return out


def _join(lines: list[str]) -> str:
    return " ".join(line for line in lines if line).strip()


def _num(match: re.Match) -> tuple[int, str]:
    return int(match[1]), match[2]


def _split_numbered(lines: list[str], pattern: re.Pattern) -> tuple[list[str], list[tuple[str, list[str]]]]:
    """Split on '1.' / '(1)' markers, ignoring any that go backwards or jump (they are references)."""
    intro: list[str] = []
    parts: list[tuple[str, list[str]]] = []
    last = (0, "")
    for line in lines:
        m = pattern.match(line)
        if m and _num(m) > last and int(m[1]) <= last[0] + 1:
            last = _num(m)
            parts.append((m[1] + m[2], [m[3] or ""]))
        elif parts:
            parts[-1][1].append(line)
        else:
            intro.append(line)
    return intro, parts


def _split_letters(lines: list[str]) -> tuple[list[str], list[tuple[str, list[str]]]]:
    """Split on (a), (b)... Roman numerals such as (i) stay inside their point."""
    intro: list[str] = []
    parts: list[tuple[str, list[str]]] = []
    current = ""
    for line in lines:
        m = LETTER_POINT.match(line)
        token = m[1] + m[2] if m else ""
        expected = chr(ord(current[0]) + 1) if current else "a"
        inserted = bool(current) and len(token) == 2 and token[0] == current[0] and token > current
        if m and (token == expected or inserted):
            current = token
            parts.append((token, [m[3]]))
        elif parts:
            parts[-1][1].append(line)
        else:
            intro.append(line)
    return intro, parts


def _emit(out: list[Provision], pid: str, parent: str, title: str, lines: list[str], force_split: bool = False) -> None:
    text = _join(lines)
    intro, points = _split_letters(lines)
    if len(points) >= 2 and (force_split or len(text) > SPLIT_ABOVE):
        if intro:
            out.append(Provision(id=pid, parent=parent, title=title, text=_join(intro)))
        for letter, body in points:
            out.append(Provision(id=f"{pid}({letter})", parent=parent, title=title, text=_join(body)))
    elif text:
        out.append(Provision(id=pid, parent=parent, title=title, text=text))


def parse(text: str) -> list[Provision]:
    lines = clean(text)
    sections: list[tuple[str, str, list[str]]] = []  # kind, number, body
    last_article = (0, "")
    in_annexes = False
    for line in lines:
        article, annex = ARTICLE.match(line), ANNEX.match(line)
        if annex:
            in_annexes = True
            sections.append(("annex", annex[1], []))
        elif article and not in_annexes and _num(article) > last_article and int(article[1]) <= last_article[0] + 1:
            last_article = _num(article)
            sections.append(("article", article[1] + article[2], []))
        elif STRUCTURE.match(line):
            sections.append(("skip", line, []))
        elif sections:
            sections[-1][2].append(line)

    out: list[Provision] = []
    for kind, number, body in sections:
        if kind == "skip" or not body:
            continue
        title, rest = body[0], body[1:]
        if kind == "article":
            parent = f"Art. {number}"
            pattern = NUMBERED_POINT if number == "3" else PARAGRAPH
        else:
            parent = f"Annex {number}"
            pattern = PARAGRAPH
        intro, parts = _split_numbered(rest, pattern)
        if parts:
            if intro:
                _emit(out, parent, parent, title, intro)
            for label, lines_ in parts:
                _emit(out, f"{parent}({label})", parent, title, lines_, force_split=number == "III" and kind == "annex")
        else:
            _emit(out, parent, parent, title, rest or [title])

    unique: dict[str, Provision] = {}
    for p in out:
        if p.id in unique:  # e.g. annexes whose sections restart numbering
            unique[p.id].text += " " + p.text
        else:
            unique[p.id] = p
    return list(unique.values())


# Without these the auditor would silently miss the core banking rules.
REQUIRED = ["Art. 5(1)", "Art. 6(2)", "Art. 26(1)", "Art. 27(1)", "Art. 50(1)", "Annex III(5)(b)", "Annex III(4)(a)"]


def validate(provisions: list[Provision]) -> None:
    ids = {p.id for p in provisions}
    missing = [r for r in REQUIRED if r not in ids]
    if missing:
        raise ValueError(f"Parsed {len(ids)} provisions but these are missing: {missing}. Is this the full AI Act?")


def load(path: Path | None = None) -> list[Provision]:
    path = path or settings.corpus_path
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m auditor.corpus data/ai_act.pdf")
    return [Provision(**p) for p in json.loads(path.read_text(encoding="utf-8"))]


def read(path: str) -> str:
    if path.lower().endswith(".txt"):
        return Path(path).read_text(encoding="utf-8")
    from pypdf import PdfReader

    return "\n".join(page.extract_text() for page in PdfReader(path).pages)


def main(source: str) -> None:
    provisions = parse(read(source))
    validate(provisions)
    settings.corpus_path.write_text(
        json.dumps([p.model_dump() for p in provisions], ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"{len(provisions)} provisions written to {settings.corpus_path}")


if __name__ == "__main__":
    main(sys.argv[1])
