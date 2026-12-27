"""Plain rendering of verified state. No model call, so the report cannot add anything."""

LABELS = {
    "prohibited": "Prohibited",
    "high_risk": "High-risk",
    "transparency": "Transparency duties",
    "minimal": "No specific category matched",
    "insufficient_evidence": "Insufficient evidence",
}
DISCLAIMER = "Decision support only. This is not legal advice; a qualified person must confirm the result."


def _inline(text: str) -> str:
    """Model and user text stays text: no HTML, table breaks, links or images."""
    for a, b in {"\n": " ", "|": "\\|", "<": "&lt;", ">": "&gt;", "[": "\\[", "]": "\\]"}.items():
        text = text.replace(a, b)
    return text


def render(s: dict) -> str:
    c, profile = s["classification"], s.get("profile", {})
    out = ["# EU AI Act audit", "", f"**Result: {LABELS[c['risk']]}**", "", _inline(c["reasoning"]), ""]
    if profile:
        out += [f"**System:** {_inline(profile['purpose'])}  ", f"**Bank's role:** {profile['role']}", ""]
    if s.get("error"):
        out += [f"**The audit stopped early:** {_inline(s['error'])}", ""]
    if c["risk"] == "insufficient_evidence" and profile.get("missing_information"):
        out += ["## Information needed", *[f"- {_inline(m)}" for m in profile["missing_information"]], ""]
    if c["claims"]:
        out += ["## Legal basis"]
        out += [f"- {_inline(k['statement'])} — **{k['provision_id']}**: “{_inline(k['quote'])}”" for k in c["claims"]]
        out += [""]
    if s.get("facts"):
        out += ["## Dates and fines"]
        out += [f"- **{f['label']}:** {f['text']} ({f['provision_id']})" for f in s["facts"]]
        out += [""]
    if s.get("gaps"):
        out += ["## Gaps", "| Duty | Source | Status | Next step |", "|---|---|---|---|"]
        out += [
            f"| {_inline(g['obligation']['statement'])} | {g['obligation']['provision_id']} "
            f"| {g['status']} | {_inline(g['action'])} |"
            for g in s["gaps"]
        ]
        out += [""]
    if s.get("critique") and not s["critique"]["approved"]:
        out += ["## Open issues raised by the critic", *[f"- {_inline(i)}" for i in s["critique"]["issues"]], ""]
    if s.get("removed"):
        out += ["## Removed by the citation check", *[f"- {_inline(r)}" for r in s["removed"]], ""]
    if s.get("warnings"):
        out += [f"**Possible prompt injection in the description:** {', '.join(s['warnings'])}", ""]
    if s.get("decision", {}).get("approved"):
        d = s["decision"]
        out += [f"**Approved by** {_inline(d['reviewer'])} on {d['at']} (draft `{s['draft_hash']}`)"]
        out += [f"Note: {_inline(d['comment'])}"] if d["comment"] else []
        out += [""]
    if s.get("engine"):
        how = "fixed rules, no AI model" if s["engine"] == "rules" else f"AI model `{s['engine']}`"
        out += [f"Draft produced by {how}. Source: EU AI Act, consolidated version of 27 July 2026.", ""]
    return "\n".join([*out, f"*{DISCLAIMER}*"])
