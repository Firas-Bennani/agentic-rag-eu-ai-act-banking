import json
import os
from datetime import UTC, datetime
from hashlib import sha256

import streamlit as st

st.set_page_config(page_title="Bank AI Act Auditor", page_icon=":material/policy:", layout="wide")

# Streamlit Cloud keeps keys in "Secrets"; the auditor reads environment variables.
try:
    for name, value in st.secrets.items():
        if isinstance(value, str | int | float):
            os.environ.setdefault(name, str(value))
except FileNotFoundError:
    pass

from auditor import ui  # noqa: E402
from auditor.ask import ask, is_question  # noqa: E402
from auditor.config import ROOT, settings  # noqa: E402
from auditor.report import DISCLAIMER  # noqa: E402
from auditor.service import get_auditor  # noqa: E402

EXAMPLES = {
    "Loan scoring": "We use a machine learning model bought from a vendor to score individuals who apply for personal "
    "loans. It uses income and repayment history. A loan officer reviews every score and can override it. "
    "All scores are logged.",
    "Fraud detection": "Our model analyses card payments in real time and blocks those likely to be fraudulent. "
    "It is used only to detect financial fraud.",
    "Company credit": "We built a model that estimates default risk for limited companies applying for business loans. "
    "It uses company accounts only and does not assess any individual.",
    "CV screening": "Our HR team uses a supplier's AI tool that filters and ranks CVs for branch jobs before a "
    "recruiter reads them.",
    "Chatbot": "A chatbot on our website answers customers' questions about opening hours, cards and fees.",
    "Staff emotions": "Software analyses call-centre employees' voices to infer their emotions and reports "
    "their mood to managers.",
    "Too vague": "We have a new AI platform for our customers. Is it compliant?",
}
AI_STEPS = {
    "intake": "Read the description",
    "classify": "Searched the law and classified the system",
    "gaps": "Compared the system with its duties",
    "critic": "Challenged the draft",
    "verify": "Checked every quote against the law",
    "report": "Wrote the report",
}
RULE_STEPS = AI_STEPS | {"classify": "Matched the system with the law", "critic": "Prepared the draft"}


@st.cache_resource(show_spinner="Loading the EU AI Act. The first start can take a few minutes...")
def load_auditor(version: str):
    """The version changes with the code, so an update never leaves the old auditor in memory."""
    return get_auditor()


def code_version() -> str:
    files = sorted((ROOT / "auditor").glob("*.py"))
    return sha256(b"".join(f.read_bytes() for f in files)).hexdigest()


@st.cache_resource
def usage() -> dict:
    return {"day": None, "count": 0}


def allow_run() -> bool:
    """Cap AI audits across all visitors, so that a public demo cannot drain the key."""
    if auditor.llm.name == "rules":
        return True
    today, u = datetime.now(UTC).date(), usage()
    if u["day"] != today:
        u.update(day=today, count=0)
    if u["count"] >= settings.max_ai_audits_per_day:
        return False
    u["count"] += 1
    return True


try:
    auditor = load_auditor(code_version())
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

rules_mode = auditor.llm.name == "rules"
steps = RULE_STEPS if rules_mode else AI_STEPS
ss = st.session_state

st.html(ui.CSS)
st.html(ui.hero())
if rules_mode:
    st.caption(
        "**Rule-based mode:** no AI model is connected. It recognises common bank systems and asks for more detail "
        "when it is unsure."
    )
else:
    st.caption(f"**AI mode:** {auditor.llm.name}. Do not enter confidential or personal data.")
if auditor.retriever.keyword_only:
    st.caption("Search is using keywords only because the search models are not loaded.")

audit_tab, law_tab, about_tab = st.tabs(["Audit a system", "Search the law", "How it works"])


def show_audit(audit_id: str) -> None:
    state, waiting = auditor.state(audit_id), auditor.status(audit_id) == "awaiting_approval"
    c = state["classification"]
    st.html(ui.verdict(c))
    if state.get("error"):
        if "RateLimit" in state["error"] or " 429" in state["error"]:
            st.error("The free AI limit is used up for now. Try again in a minute, or tomorrow if it continues.")
        else:
            st.error("The AI model did not answer, so the audit stopped. Wait a minute and try again.")
    if state.get("warnings"):
        st.warning("The description contains text that looks like instructions to the auditor. It was not obeyed.")
    if state.get("facts"):
        st.html(ui.facts(state["facts"]))
    missing = state.get("profile", {}).get("missing_information", [])
    if c["risk"] == "insufficient_evidence" and missing:
        st.subheader("Answer these in your description")
        st.caption(
            "To audit a system, describe what it does and who it affects. You can also ask a question about the AI "
            "Act, such as: Can we train on client data?"
        )
        st.markdown("\n".join(f"- {m}" for m in missing) if rules_mode else "")
        if not rules_mode:
            for m in missing:
                st.text(f"• {m}")
    if c["claims"]:
        st.subheader("Why")
        st.html(ui.claims(c["claims"]))
    if state.get("gaps"):
        open_gaps = sum(g["status"] != "met" for g in state["gaps"])
        st.subheader(f"Gaps to close: {open_gaps} of {len(state['gaps'])}")
        st.caption("Based only on what the description says. A gap can mean that you did not mention it.")
        st.html(ui.gaps(state["gaps"]))
    critique = state.get("critique") or {}
    if critique and not critique["approved"]:
        with st.expander("Open issues raised by the critic", expanded=True):
            for issue in critique["issues"]:
                st.text(f"• {issue}")
    if state.get("removed"):
        with st.expander(f"Removed by the citation check ({len(state['removed'])})"):
            for r in state["removed"]:
                st.text(f"• {r}")

    st.divider()
    if waiting:
        decision_form(audit_id)
    else:
        report = state["report"]
        if state.get("decision", {}).get("approved"):
            st.success(f"Approved by {state['decision']['reviewer']}. The report is final.", icon=":material/check:")
        left, right, _ = st.columns([1, 1, 2])
        left.download_button("Download report", ui.printable(report), "ai-act-audit.html", "text/html", type="primary")
        right.download_button("Download as Markdown", report, "ai-act-audit.md", "text/markdown")
    with st.expander("What the auditor did"):
        st.dataframe(
            [
                {
                    "Step": "Waited for a human decision" if t["step"] == "approval" else steps[t["step"]],
                    "Time (ms)": t["ms"],
                    "Tokens": t["tokens"]["in"] + t["tokens"]["out"],
                    "Problem": t["error"],
                }
                for t in state["trace"]
            ],
            hide_index=True,
            width="stretch",
        )


def decision_form(audit_id: str) -> None:
    st.subheader("Your decision")
    st.write("This is a draft. A person must approve it before it becomes a report.")
    with st.form("decision", border=False):
        reviewer = st.text_input("Your name", max_chars=100)
        comment = st.text_input("Comment" if rules_mode else "Comment (needed to send it back)", max_chars=1000)
        left, right, _ = st.columns([1, 1, 2])
        approve = left.form_submit_button("Approve draft", type="primary")
        # Fixed rules would give the same answer again, so sending back only helps in AI mode.
        reject = False if rules_mode else right.form_submit_button("Send back")
    if not (approve or reject):
        return
    if not reviewer.strip() or (reject and not comment.strip()):
        st.error("Enter your name. To send it back, add a comment too.")
    elif reject and not allow_run():
        st.warning("The demo has reached today's limit for AI audits. Please come back tomorrow.")
    else:
        with st.spinner("Working..."):
            auditor.decide(audit_id, approve, reviewer, comment)
        st.rerun()


def pick_example() -> None:
    if ss.example:
        ss.description = EXAMPLES[ss.example]
        ss.pop("audit_id", None)
        ss.pop("answer", None)


def show_answer(result) -> None:
    if result.error:
        st.error("The AI model did not answer. Wait a minute and try again.")
    elif result.answer:
        st.html(ui.answer(result.answer))
    elif rules_mode:
        st.info("Direct answers need the AI mode. These are the closest rules.")
    else:
        st.info(
            "The AI Act rules found do not clearly answer this, so nothing was guessed. These are the closest rules."
        )
    if result.personal_data:
        st.html(ui.data_protection_note())
    if result.claims:
        st.subheader("Why")
        st.html(ui.claims([c.model_dump() for c in result.claims]))
    else:
        for p in auditor.retriever.get(result.related):
            st.html(ui.provision(p))
    st.caption("Want a full audit? Describe the AI system: what it does, who it affects and who built it.")


with audit_tab:
    st.pills("Try an example", list(EXAMPLES), key="example", on_change=pick_example)
    description = st.text_area(
        "Describe an AI system, or ask a question about the AI Act",
        key="description",
        height=130,
        max_chars=settings.max_description_chars,
        placeholder="What does it do? Who does it assess? Who built it? How do people check it?",
        help="Describe one system, for example: 'A supplier's model scores people who apply for loans.'",
    )
    if st.button("Run", type="primary"):
        ss.pop("audit_id", None)
        ss.pop("answer", None)
        if not description.strip():
            st.warning("Describe the AI system first, or pick an example.")
        elif not allow_run():
            st.warning("The demo has reached today's limit for AI audits. Please come back tomorrow.")
        elif is_question(description):
            with st.spinner("Searching the law..."):
                ss.answer = ask(auditor.retriever, auditor.llm, description)
        else:
            with st.status("Auditing...") as box:
                ss.audit_id = auditor.start(description, on_step=lambda n: box.write(steps[n]))
                box.update(label="Audit finished", state="complete")
    if "audit_id" in ss:
        show_audit(ss.audit_id)
    elif "answer" in ss:
        show_answer(ss.answer)

with law_tab:
    query = st.text_input("Search the EU AI Act", placeholder="For example: human oversight of credit scoring")
    if query.strip():
        for p in auditor.retriever.hybrid(query[:500], 6):
            st.html(ui.provision(p))
            related = auditor.retriever.graph.neighbours(p.id, 6)
            if related:
                st.caption("Linked rules: " + ", ".join(related))
    else:
        st.caption(f"{len(auditor.retriever.provisions)} rules, from the consolidated version of 27 July 2026.")

with about_tab:
    st.graphviz_chart(
        """digraph{rankdir=LR;bgcolor=transparent;node[shape=box,style="rounded,filled",fillcolor="#f4f6fa",
        color="#c5cedd",fontname="Helvetica",fontsize=12];edge[color="#7b879a",fontname="Helvetica",fontsize=10];
        A[label="Read the\\ndescription"];B[label="Classify\\nthe system"];C[label="Find gaps"];D[label="Challenge\\nthe draft"];
        E[label="Check every\\nquote"];F[label="Human\\napproval",fillcolor="#edf2ff",color="#1f4fd8"];G[label="Report"];
        A->B->C->D->E->F->G;D->B[label="revise"];F->B[label="send back"]}""",
        width="stretch",
    )
    st.markdown(
        """
- **Search** combines meaning and exact words, then follows links between legal rules.
- **The citation check is plain code.** If a quote is not in the law, the claim is removed. If none is left, the auditor gives no answer.
- **Deadlines and fines** come from code, not from a model.
- **A person decides.** A risk class is final only after approval, and the report matches the approved draft.
"""
    )
    results = ROOT / "evals" / "results" / "latest.json"
    if results.exists():
        data = json.loads(results.read_text(encoding="utf-8"))
        st.subheader("Measured results")
        st.markdown(data["table"])
        st.caption(data["note"])

st.divider()
st.caption(f"{DISCLAIMER} Legal text: © European Union, EUR-Lex. Only the Official Journal version is authentic.")
