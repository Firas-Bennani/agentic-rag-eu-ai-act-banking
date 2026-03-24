"""
ui/app.py
─────────
Streamlit Dashboard for ESG Agentic RAG Compliance System.

Run with:
    streamlit run ui/app.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st

# ─────────────────────────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ESG Compliance AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────
# Global CSS
# ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0a0f1e;
    color: #e2e8f0;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1b2a 0%, #0a1628 100%);
    border-right: 1px solid #1e3a5f;
}

/* Metric cards */
[data-testid="metric-container"] {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 16px;
}

/* Text area */
.stTextArea textarea {
    background: #1e293b !important;
    border: 1px solid #334155 !important;
    border-radius: 10px !important;
    color: #e2e8f0 !important;
    font-size: 0.95rem !important;
}

/* Button */
.stButton > button {
    background: linear-gradient(135deg, #2563eb, #7c3aed) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.6rem 2rem !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    transition: all 0.3s ease !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(37, 99, 235, 0.4) !important;
}

/* Expanders */
.streamlit-expanderHeader {
    background: #1e293b !important;
    border-radius: 8px !important;
    color: #e2e8f0 !important;
    font-weight: 600 !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: #1e293b;
    border: 2px dashed #334155;
    border-radius: 12px;
    padding: 20px;
}

/* Progress bar */
.stProgress > div > div {
    background: linear-gradient(90deg, #2563eb, #7c3aed) !important;
    border-radius: 4px !important;
}

.section-header {
    font-size: 1.1rem;
    font-weight: 700;
    color: #93c5fd;
    border-bottom: 1px solid #1e3a5f;
    padding-bottom: 8px;
    margin: 20px 0 14px 0;
    letter-spacing: 0.5px;
}

.hero-title {
    background: linear-gradient(135deg, #3b82f6, #8b5cf6, #06b6d4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-size: 2.5rem;
    font-weight: 800;
    line-height: 1.2;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# Session State Initialisation
# ─────────────────────────────────────────────────────────────────
defaults = {
    "final_state": None,
    "report": None,
    "hitl_pending": False,
    "analysis_running": False,
    "ingested_files": [],
    "demo_mode": True,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ─────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌿 ESG Compliance AI")
    st.markdown("*Agentic RAG · Multi-Agent · ReAct*")
    st.divider()

    # ── API / Mode settings ────────────────────────────────────────
    st.markdown("### ⚙️ Configuration")
    demo_mode = st.toggle("Demo Mode (no API key)", value=st.session_state.demo_mode, key="demo_toggle")
    st.session_state.demo_mode = demo_mode

    if not demo_mode:
        api_key = st.text_input("OpenAI API Key", type="password", placeholder="sk-...")
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key

        tavily_key = st.text_input("Tavily API Key (Web Search)", type="password", placeholder="tvly-...")
        if tavily_key:
            os.environ["TAVILY_API_KEY"] = tavily_key

    st.divider()

    # ── Document Ingestion ─────────────────────────────────────────
    st.markdown("### 📂 Document Ingestion")

    uploaded_regs = st.file_uploader(
        "📜 Regulation PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        key="regulation_files",
        help="Upload EU regulations, SEC rules, GRI standards etc.",
    )

    uploaded_reports = st.file_uploader(
        "🏢 Company ESG Reports",
        type=["pdf"],
        accept_multiple_files=True,
        key="report_files",
        help="Upload company sustainability reports, CSR audits, etc.",
    )

    if st.button("🔄 Ingest Documents", use_container_width=True):
        if not uploaded_regs and not uploaded_reports:
            st.warning("Please upload at least one PDF first")
        else:
            with st.spinner("Ingesting documents..."):
                try:
                    from agents.ingestion_agent import ingest_pdf
                    from config.settings import settings
                    settings.demo_mode = demo_mode

                    ingested = []
                    with tempfile.TemporaryDirectory() as tmpdir:
                        tmp = Path(tmpdir)

                        for uf in (uploaded_regs or []):
                            fpath = tmp / uf.name
                            fpath.write_bytes(uf.read())
                            count = ingest_pdf(fpath, "regulation")
                            ingested.append(f"📜 {uf.name}: {count} chunks")
                            st.session_state.ingested_files.append(uf.name)

                        for uf in (uploaded_reports or []):
                            fpath = tmp / uf.name
                            fpath.write_bytes(uf.read())
                            count = ingest_pdf(fpath, "company_report")
                            ingested.append(f"🏢 {uf.name}: {count} chunks")
                            st.session_state.ingested_files.append(uf.name)

                    st.success(f"✅ Ingested {len(ingested)} file(s)")
                    for item in ingested:
                        st.markdown(f"  {item}")
                except Exception as e:
                    st.error(f"Ingestion failed: {e}")

    if st.session_state.ingested_files:
        st.divider()
        st.markdown("**Indexed Files:**")
        for f in set(st.session_state.ingested_files):
            st.markdown(f"  ✓ {f}")

    st.divider()

    # ── Agent Pipeline Status ──────────────────────────────────────
    st.markdown("### 🤖 Agent Pipeline")
    nodes = [
        ("🧠 Router/Planner", "blue"),
        ("🔍 Research (ReAct)", "violet"),
        ("⚖️ Critique Agent", "red"),
        ("👤 HITL Gate", "orange"),
        ("📊 Report Generator", "green"),
    ]
    for label, color in nodes:
        st.markdown(
            f'<div style="padding:6px 10px; background:#1e293b; border-radius:6px; '
            f'margin:4px 0; font-size:0.85rem; border-left:3px solid {"#3b82f6" if color=="blue" else "#8b5cf6" if color=="violet" else "#ef4444" if color=="red" else "#f59e0b" if color=="orange" else "#10b981"};">'
            f'{label}</div>',
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────
# Main Panel
# ─────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">ESG Regulatory Compliance AI</div>', unsafe_allow_html=True)
st.markdown(
    "Agentic RAG system that **reasons** through ESG regulations, performs gap analysis, "
    "and generates evidence-backed compliance verdicts."
)
st.markdown("")

# ── Query Input ────────────────────────────────────────────────────
col1, col2 = st.columns([3, 1])
with col1:
    query = st.text_area(
        "💬 Compliance Question",
        height=100,
        placeholder='e.g. "Does this company meet the 2026 EU carbon disclosure requirements?"',
        key="query_input",
    )

with col2:
    st.markdown("")
    example_queries = [
        "Does this company meet EU 2026 carbon requirements?",
        "Does our supply chain audit meet EU Forced Labour rules?",
        "Is the company CSRD compliant for sustainability reporting?",
        "Does the company meet TCFD physical risk disclosure requirements?",
    ]
    selected_example = st.selectbox("📋 Example queries", ["— select —"] + example_queries)
    if selected_example != "— select —":
        st.session_state["query_input"] = selected_example
        st.rerun()

# ── Control Row ────────────────────────────────────────────────────
col_run, col_approve, col_spacer = st.columns([2, 2, 4])

with col_run:
    auto_approve = st.checkbox("⚡ Auto-approve HITL", value=False)
    run_clicked = st.button("🚀 Run Compliance Check", use_container_width=True, type="primary")

with col_approve:
    if st.session_state.hitl_pending:
        st.warning("⏸ **HITL Review Required**")
        hitl_comment = st.text_input("Compliance officer note (optional):", key="hitl_comment_input")
        col_a, col_r = st.columns(2)
        with col_a:
            if st.button("✅ Approve", use_container_width=True):
                st.session_state.hitl_pending = False
                # Re-run graph with approval
                from graph.state_machine import run_compliance_check
                from config.settings import settings
                settings.demo_mode = st.session_state.demo_mode
                with st.spinner("Generating final report..."):
                    final_state = run_compliance_check(
                        st.session_state.final_state["query"],
                        hitl_approved=True,
                    )
                    st.session_state.final_state = final_state
                    st.session_state.report = final_state.get("final_report")
                    if st.session_state.report:
                        st.session_state.report.hitl_comment = hitl_comment
                        st.session_state.report.hitl_approved = True
                st.rerun()
        with col_r:
            if st.button("❌ Reject", use_container_width=True):
                st.session_state.hitl_pending = False
                st.info("Research will continue with your feedback. Re-run the query.")
                st.rerun()

# ── Run Analysis ───────────────────────────────────────────────────
if run_clicked and query.strip():
    from config.settings import settings
    settings.demo_mode = st.session_state.demo_mode

    st.session_state.report = None
    st.session_state.hitl_pending = False

    progress_bar = st.progress(0, "Initializing...")
    status_placeholder = st.empty()

    steps_display = [
        (20, "🧠 Router analyzing query..."),
        (45, "🔍 Research agent gathering evidence..."),
        (65, "⚖️ Critique agent reviewing evidence..."),
        (80, "👤 HITL gate evaluation..."),
        (95, "📊 Generating compliance report..."),
    ]

    import threading

    result_container = {"state": None, "done": False}

    def run_graph():
        from graph.state_machine import run_compliance_check
        result_container["state"] = run_compliance_check(
            query, hitl_approved=(auto_approve or st.session_state.demo_mode)
        )
        result_container["done"] = True

    thread = threading.Thread(target=run_graph, daemon=True)
    thread.start()

    for pct, msg in steps_display:
        if result_container["done"]:
            break
        progress_bar.progress(pct, msg)
        status_placeholder.info(msg)
        time.sleep(1.2)

    thread.join(timeout=120)
    progress_bar.progress(100, "Complete!")
    status_placeholder.empty()

    if result_container["done"] and result_container["state"]:
        final_state = result_container["state"]
        st.session_state.final_state = final_state

        if final_state.get("hitl_pending"):
            st.session_state.hitl_pending = True
            st.warning("⏸ **HITL Gate: Compliance officer approval required.** Use the Approve/Reject buttons above.")
        else:
            st.session_state.report = final_state.get("final_report")
    else:
        st.error("Analysis timed out or failed. Please check your settings and try again.")

elif run_clicked:
    st.warning("Please enter a compliance question first.")

# ─────────────────────────────────────────────────────────────────
# Results Display
# ─────────────────────────────────────────────────────────────────
if st.session_state.report:
    from ui.components import (
        citation_card, gap_card, reasoning_step_card,
        recommendation_card, verdict_badge,
    )

    report = st.session_state.report
    st.divider()

    # ── Verdict ───────────────────────────────────────────────────
    st.markdown('<div class="section-header">📊 Compliance Verdict</div>', unsafe_allow_html=True)
    verdict_badge(
        status=report.verdict.status.value,
        confidence=report.verdict.confidence_percentage,
        key_gap=report.verdict.key_gap,
    )

    # ── Metadata Metrics ──────────────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("📎 Citations", len(report.citations))
    m2.metric("🔍 Research Steps", len(report.reasoning_trace))
    m3.metric("⚠️ Compliance Gaps", len(report.verdict.gaps))
    m4.metric("🔄 Critique Loops", report.critique_loops)

    # ── Four Tabs ─────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs(
        ["🔍 Reasoning Trace", "📎 Citations", "⚠️ Gap Analysis", "💡 Recommendations"]
    )

    with tab1:
        st.markdown('<div class="section-header">Multi-Step ReAct Reasoning</div>', unsafe_allow_html=True)
        if report.reasoning_trace:
            for step in report.reasoning_trace:
                reasoning_step_card(
                    step_num=step.step_number,
                    action=step.action.value,
                    thought=step.thought,
                    observation=step.observation,
                )
        else:
            st.info("No reasoning steps recorded.")

    with tab2:
        st.markdown('<div class="section-header">Evidence & Citations</div>', unsafe_allow_html=True)
        if report.citations:
            for c in report.citations:
                citation_card(
                    cid=c.id,
                    text=c.text,
                    source=c.source_file,
                    page=c.page_number,
                    table_ref=c.table_ref,
                    doc_type=c.document_type,
                    score=c.relevance_score,
                )
        else:
            st.info("No citations retrieved. Please ingest documents first.")

    with tab3:
        st.markdown('<div class="section-header">Compliance Gap Analysis</div>', unsafe_allow_html=True)
        if report.verdict.gaps:
            for gap in report.verdict.gaps:
                gap_card(
                    section=gap.regulation_section,
                    requirement=gap.requirement,
                    company_status=gap.company_status,
                    gap_desc=gap.gap_description,
                    severity=gap.severity,
                )
        else:
            st.success("✅ No compliance gaps identified.")

    with tab4:
        st.markdown('<div class="section-header">Actionable Recommendations</div>', unsafe_allow_html=True)
        if report.recommendations:
            for i, rec in enumerate(report.recommendations, 1):
                recommendation_card(i, rec)
        else:
            st.info("No recommendations generated.")

    st.divider()

    # ── JSON Export ───────────────────────────────────────────────
    col_export, col_meta = st.columns([2, 3])
    with col_export:
        json_str = json.dumps(report.to_json_output(), indent=2, ensure_ascii=False)
        st.download_button(
            label="⬇️ Download JSON Report",
            data=json_str,
            file_name=f"compliance_report_{report.report_id}.json",
            mime="application/json",
            use_container_width=True,
        )
    with col_meta:
        st.markdown(
            f"""
            <div style="color:#64748b; font-size:0.8rem; padding:8px 0;">
            📋 Report ID: <code>{report.report_id}</code> &nbsp;|&nbsp;
            🕐 {report.generated_at.strftime('%Y-%m-%d %H:%M UTC')} &nbsp;|&nbsp;
            {'✅ HITL Approved' if report.hitl_approved else '⚡ Auto-approved'} &nbsp;|&nbsp;
            📄 Docs: {', '.join(report.documents_analyzed) or 'Demo data'}
            </div>
            """,
            unsafe_allow_html=True,
        )

# ── Empty state ────────────────────────────────────────────────────
elif not st.session_state.hitl_pending:
    st.markdown("""
    <div style="
        text-align:center; padding:60px 20px;
        background: linear-gradient(135deg, #0d1b2a, #0a1628);
        border-radius:20px; border: 1px solid #1e3a5f;
        margin-top: 30px;
    ">
        <div style="font-size:4rem; margin-bottom:16px;">🌿</div>
        <div style="font-size:1.4rem; font-weight:700; color:#93c5fd; margin-bottom:10px;">
            Ready to Analyze ESG Compliance
        </div>
        <div style="color:#64748b; max-width:500px; margin:0 auto; line-height:1.6;">
            Upload your regulation PDFs and company ESG reports in the sidebar,
            then ask a compliance question above. The AI will reason through the
            documents and provide a structured, evidence-backed verdict.
        </div>
        <div style="margin-top:24px; display:flex; gap:16px; justify-content:center; flex-wrap:wrap;">
            <div style="background:#1e293b; border-radius:8px; padding:8px 16px; font-size:0.8rem; color:#93c5fd;">
                🧠 Multi-Agent ReAct Loop
            </div>
            <div style="background:#1e293b; border-radius:8px; padding:8px 16px; font-size:0.8rem; color:#93c5fd;">
                ⚖️ Devil's Advocate Critique
            </div>
            <div style="background:#1e293b; border-radius:8px; padding:8px 16px; font-size:0.8rem; color:#93c5fd;">
                👤 Human-in-the-Loop Gate
            </div>
            <div style="background:#1e293b; border-radius:8px; padding:8px 16px; font-size:0.8rem; color:#93c5fd;">
                📎 Evidence-Backed Citations
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
