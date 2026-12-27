"""Knowledge graph: cross-references found in the text, plus a small banking ontology.

The ontology only points agents to provisions worth reading. It never states a risk class.
"""

import re

import networkx as nx

from auditor.schemas import Provision, Risk, Role, UseCase

REFERENCE = re.compile(r"\bArticles? (\d+[a-z]?)((?:\(\w+\))*)|\bAnnex ([IVXL]+)\b")

ANNEX_POINT = re.compile(
    r"\bAnnex (?P<a1>[IVXL]+), points? (?P<p1>\d+) ?(?:\((?P<l1>[a-z])\))?"
    r"|\bpoints? (?P<p2>\d+) ?(?:\((?P<l2>[a-z])\))?(?: and \([a-z]\))? of Annex (?P<a2>[IVXL]+)"
)

USE_CASE_PROVISIONS: dict[UseCase, list[str]] = {
    UseCase.CREDIT: ["Annex III(5)", "Annex III(5)(b)", "Art. 6(2)", "Art. 6(3)"],
    UseCase.FRAUD: ["Annex III(5)", "Annex III(5)(b)", "Art. 6(3)"],
    UseCase.INSURANCE: ["Annex III(5)", "Annex III(5)(c)", "Art. 6(2)"],
    UseCase.HIRING: ["Annex III(4)", "Annex III(4)(a)", "Art. 6(2)", "Art. 6(3)"],
    UseCase.WORKFORCE: ["Annex III(4)", "Annex III(4)(b)", "Art. 6(2)", "Art. 6(3)"],
    UseCase.CHATBOT: ["Art. 50(1)"],
    UseCase.EMOTION: ["Art. 5(1)(f)", "Annex III(1)(c)", "Art. 50(3)", "Art. 3(39)"],
    UseCase.BIOMETRIC: ["Annex III(1)", "Annex III(1)(a)", "Annex III(1)(b)", "Art. 3(36)"],
    UseCase.SOCIAL_SCORING: ["Art. 5(1)(c)"],
    UseCase.MANIPULATION: ["Art. 5(1)(a)", "Art. 5(1)(b)"],
    UseCase.SYNTHETIC_MEDIA: ["Art. 50(2)", "Art. 50(4)", "Art. 3(60)"],
    UseCase.OTHER: ["Art. 6(1)", "Art. 6(2)", "Art. 6(3)", "Art. 50(1)"],
}

DEPLOYER_DUTIES = ["Art. 26(1)", "Art. 26(2)", "Art. 26(4)", "Art. 26(5)", "Art. 26(6)", "Art. 26(11)", "Art. 86(1)"]
PROVIDER_DUTIES = ["Art. 9(1)", "Art. 10(1)", "Art. 11(1)", "Art. 12(1)", "Art. 13(1)", "Art. 14(1)", "Art. 15(1)",
                   "Art. 17(1)", "Art. 17(4)", "Art. 49(1)"]  # fmt: skip
TRANSPARENCY_DUTIES: dict[UseCase, list[str]] = {
    UseCase.CHATBOT: ["Art. 50(1)"],
    UseCase.EMOTION: ["Art. 50(3)"],
    UseCase.SYNTHETIC_MEDIA: ["Art. 50(2)", "Art. 50(4)"],
}
CORE = ["Art. 6(2)", "Art. 6(3)"]  # how Annex III works: every classification needs them
LITERACY = "Art. 4(1)"


def obligations_for(risk: Risk, role: Role, use_cases: list[UseCase]) -> list[str]:
    """Which provisions to compare the system with. Some duties apply only to certain bank systems."""
    if risk in (Risk.PROHIBITED, Risk.INSUFFICIENT):
        return []
    transparency = [i for u in use_cases for i in TRANSPARENCY_DUTIES.get(u, [])]
    if transparency:
        transparency.append("Art. 50(5)")
    if risk != Risk.HIGH:
        return [*transparency, LITERACY]

    cases, duties = set(use_cases), []
    if role != Role.DEPLOYER:
        biometric = cases & {UseCase.EMOTION, UseCase.BIOMETRIC}
        duties += [*PROVIDER_DUTIES, "Art. 43(1)" if biometric else "Art. 43(2)"]
    if role != Role.PROVIDER:
        duties += DEPLOYER_DUTIES
        if cases & {UseCase.CREDIT, UseCase.INSURANCE}:  # Art. 27(1) names Annex III points 5(b) and (c)
            duties.append("Art. 27(1)")
        if UseCase.WORKFORCE in cases:
            duties.append("Art. 26(7)")
    return list(dict.fromkeys([*duties, *transparency, LITERACY]))


class LegalGraph:
    def __init__(self, provisions: list[Provision]):
        self.by_id = {p.id: p for p in provisions}
        self.g = nx.DiGraph()
        for p in provisions:
            self.g.add_node(p.id, kind="provision")
            if p.parent != p.id:
                self.g.add_edge(p.parent, p.id, kind="contains")
        for p in provisions:
            for target in self._references(p.text):
                if target != p.id:
                    self.g.add_edge(p.id, target, kind="refers_to")
        for use_case, targets in USE_CASE_PROVISIONS.items():
            for t in targets:
                if t in self.by_id:
                    self.g.add_edge(f"use:{use_case}", t, kind="relevant_to")

    def _references(self, text: str) -> set[str]:
        found = set()
        for m in ANNEX_POINT.finditer(text):
            annex, point, letter = (m["a1"], m["p1"], m["l1"]) if m["a1"] else (m["a2"], m["p2"], m["l2"])
            base = f"Annex {annex}({point})"
            found |= {t for t in (base, f"{base}({letter})") if t in self.g}
        for m in REFERENCE.finditer(text):
            # The Act also quotes other laws ("Article 9 of Regulation (EU) 2016/679").
            if re.match(
                r"(?:(?!Article)[^.;]){0,25}\bof (?:Regulation|Directive|Decision|the Charter|TEU|TFEU)",
                text[m.end() :],
            ):
                continue
            target = f"Annex {m[3]}" if m[3] else f"Art. {m[1]}{m[2]}"
            while target not in self.g and "(" in target:
                target = target[: target.rindex("(")]
            if target in self.g:
                found.add(target)
        return found

    def for_use_cases(self, use_cases: list[UseCase]) -> list[str]:
        ids = [t for u in use_cases if f"use:{u}" in self.g for t in self.g.successors(f"use:{u}")]
        return list(dict.fromkeys([*ids, *(i for i in CORE if i in self.by_id)]))

    def neighbours(self, provision_id: str, limit: int = 8) -> list[str]:
        """Provisions this one refers to, then those that refer to it."""
        if provision_id not in self.g:
            return []
        out = [t for _, t, d in self.g.out_edges(provision_id, data=True) if d["kind"] == "refers_to"]
        into = [s for s, _, d in self.g.in_edges(provision_id, data=True) if d["kind"] == "refers_to"]
        return [i for i in dict.fromkeys(out + into) if i in self.by_id][:limit]
