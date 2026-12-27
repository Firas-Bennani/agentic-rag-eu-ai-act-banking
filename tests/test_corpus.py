import json

import pytest
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen import canvas

from auditor import corpus
from auditor.graph import LegalGraph
from tests.conftest import mini_act_text


def ids(provisions):
    return {p.id for p in provisions}


def test_core_banking_provisions_are_found(provisions):
    corpus.validate(provisions)
    by_id = {p.id: p for p in provisions}
    assert "creditworthiness" in by_id["Annex III(5)(b)"].text
    assert "exception" in by_id["Annex III(5)(b)"].text
    assert "life and health" not in by_id["Annex III(5)(b)"].text


def test_long_article_splits_into_points_but_keeps_roman_numerals(provisions):
    by_id = {p.id: p for p in provisions}
    assert "workplace" in by_id["Art. 5(1)(f)"].text
    assert "unrelated social contexts" in by_id["Art. 5(1)(c)"].text
    assert "Art. 5(1)(i)" not in by_id


def test_profiling_rule_is_not_attached_to_one_exception(provisions):
    by_id = {p.id: p for p in provisions}
    assert "profiling" in by_id["Art. 6(3)"].text
    assert "Art. 6(3)(b)" not in by_id


def test_amended_articles_and_definitions_are_kept(provisions):
    assert {"Art. 4a(1)", "Art. 3(2a)"} <= ids(provisions)


def test_page_headers_and_amendment_marks_are_removed(provisions):
    assert not any("02024R1689" in p.text or "▼" in p.text for p in provisions)


def test_validate_rejects_the_wrong_document():
    with pytest.raises(ValueError, match="missing"):
        corpus.validate(corpus.parse("Article 1\nTitle\n1.   Something else."))


def test_pdf_to_json(tmp_path, monkeypatch):
    pdf, out = tmp_path / "act.pdf", tmp_path / "act.json"
    c = canvas.Canvas(str(pdf), pagesize=A4)
    y = 800
    for line in mini_act_text().replace("▼", "").splitlines():
        while line:
            cut = len(line) if len(line) <= 105 else line.rindex(" ", 0, 105)
            c.setFont(pdfmetrics.getFont("Helvetica").fontName, 8)
            c.drawString(40, y, line[:cut])
            line, y = line[cut:].strip(), y - 11
            if y < 40:
                c.showPage()
                y = 800
    c.save()
    monkeypatch.setattr(corpus.settings, "corpus_path", out)
    corpus.main(str(pdf))
    assert "Annex III(5)(b)" in {p["id"] for p in json.loads(out.read_text(encoding="utf-8"))}


def test_graph_links_provisions_and_skips_other_laws(provisions):
    g = LegalGraph(provisions).g
    assert g.has_edge("Art. 27(1)", "Annex III")
    assert g.has_edge("Art. 27(1)", "Annex III(5)(b)")
    assert g.has_edge("Art. 5(2)", "Art. 6")
    assert not g.has_edge("Art. 5(2)", "Art. 9")
