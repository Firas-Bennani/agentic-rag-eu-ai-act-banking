"""
ui/components.py
────────────────
Reusable Streamlit UI components for the ESG dashboard.
"""
from __future__ import annotations

import streamlit as st


def verdict_badge(status: str, confidence: str, key_gap: str):
    """Render a color-coded compliance verdict card."""
    config = {
        "COMPLIANT": ("🟢", "#1a472a", "#2d6a4f", "#d4edda", "#155724"),
        "NON_COMPLIANT": ("🔴", "#7f1d1d", "#dc2626", "#f8d7da", "#721c24"),
        "INSUFFICIENT_DATA": ("🟡", "#713f12", "#d97706", "#fff3cd", "#856404"),
    }
    icon, bg_dark, accent, bg_light, text_color = config.get(
        status, ("⚪", "#374151", "#6b7280", "#f3f4f6", "#374151")
    )

    st.markdown(
        f"""
        <div style="
            background: linear-gradient(135deg, {bg_dark} 0%, {accent}22 100%);
            border: 2px solid {accent};
            border-radius: 16px;
            padding: 28px 32px;
            margin-bottom: 20px;
            box-shadow: 0 4px 20px {accent}33;
        ">
            <div style="display:flex; align-items:center; gap:16px; margin-bottom:16px;">
                <span style="font-size:2.5rem;">{icon}</span>
                <div>
                    <div style="font-size:2rem; font-weight:800; color:{accent}; letter-spacing:2px;">
                        {status.replace("_", " ")}
                    </div>
                    <div style="color:#9ca3af; font-size:0.85rem; margin-top:2px;">Compliance Status</div>
                </div>
                <div style="margin-left:auto; text-align:right;">
                    <div style="font-size:2.5rem; font-weight:800; color:{accent};">{confidence}</div>
                    <div style="color:#9ca3af; font-size:0.85rem;">Confidence Score</div>
                </div>
            </div>
            <div style="
                background: {accent}22;
                border-left: 4px solid {accent};
                border-radius: 8px;
                padding: 12px 16px;
                color: #e5e7eb;
                font-size:0.95rem;
            ">
                <strong>Key Gap:</strong> {key_gap or "None identified"}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def reasoning_step_card(step_num: int, action: str, thought: str, observation: str):
    """Render one step in the ReAct reasoning trace."""
    action_colors = {
        "search_regulations": "#3b82f6",
        "search_company_reports": "#8b5cf6",
        "search_web": "#06b6d4",
        "calculate_gap": "#f59e0b",
        "synthesize": "#10b981",
    }
    color = action_colors.get(action, "#6b7280")
    action_label = action.replace("_", " ").title()

    st.markdown(
        f"""
        <div style="
            border-left: 3px solid {color};
            padding: 12px 16px;
            margin: 8px 0;
            background: #1e293b;
            border-radius: 0 8px 8px 0;
        ">
            <div style="display:flex; align-items:center; gap:10px; margin-bottom:8px;">
                <span style="
                    background:{color}22; color:{color};
                    border:1px solid {color};
                    border-radius:20px; padding:2px 10px;
                    font-size:0.75rem; font-weight:600; white-space:nowrap;
                ">Step {step_num}</span>
                <span style="
                    background:{color}33; color:{color};
                    border-radius:6px; padding:2px 8px;
                    font-size:0.7rem;
                ">{action_label}</span>
            </div>
            <div style="color:#94a3b8; font-size:0.85rem; margin-bottom:6px;">
                💭 <em>{thought[:120]}...</em>
            </div>
            <div style="color:#e2e8f0; font-size:0.9rem;">
                📋 {observation[:200]}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def citation_card(cid: int, text: str, source: str, page: int | None, table_ref: str | None, doc_type: str, score: float):
    """Render a citation with source metadata."""
    type_colors = {"regulation": "#ef4444", "company_report": "#3b82f6", "audit": "#8b5cf6", "policy": "#f59e0b"}
    type_color = type_colors.get(doc_type, "#6b7280")
    page_info = f"p.{page}" if page else ""
    table_info = f" · {table_ref}" if table_ref else ""
    score_pct = f"{int(score * 100)}%"

    with st.expander(f"📎 [{cid}] {source} {page_info}{table_info} — Relevance: {score_pct}"):
        st.markdown(
            f"""
            <div style="
                background:#0f172a; border-radius:8px; padding:14px;
                border-left:3px solid {type_color};
            ">
                <div style="margin-bottom:8px;">
                    <span style="
                        background:{type_color}22; color:{type_color};
                        border:1px solid {type_color}; border-radius:20px;
                        padding:2px 8px; font-size:0.7rem; font-weight:600;
                    ">{doc_type.upper().replace("_"," ")}</span>
                </div>
                <div style="color:#e2e8f0; font-size:0.9rem; line-height:1.6; font-style:italic;">
                    "{text}"
                </div>
                <div style="color:#64748b; font-size:0.75rem; margin-top:10px;">
                    📄 {source} {page_info}{table_info}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def gap_card(section: str, requirement: str, company_status: str, gap_desc: str, severity: str):
    """Render a compliance gap item."""
    sev_config = {
        "critical": ("🚨", "#dc2626"),
        "high": ("⚠️", "#f59e0b"),
        "medium": ("⚡", "#3b82f6"),
        "low": ("ℹ️", "#10b981"),
    }
    icon, color = sev_config.get(severity, ("•", "#6b7280"))

    st.markdown(
        f"""
        <div style="
            background:#1e293b; border-radius:12px; padding:16px;
            border-top: 3px solid {color}; margin-bottom:10px;
        ">
            <div style="display:flex; align-items:center; gap:8px; margin-bottom:10px;">
                <span>{icon}</span>
                <strong style="color:{color};">{severity.upper()}</strong>
                <span style="color:#94a3b8; font-size:0.85rem;">· {section}</span>
            </div>
            <div style="display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-bottom:10px;">
                <div>
                    <div style="color:#64748b; font-size:0.7rem; margin-bottom:4px;">REQUIRED</div>
                    <div style="color:#e2e8f0; font-size:0.85rem;">{requirement}</div>
                </div>
                <div>
                    <div style="color:#64748b; font-size:0.7rem; margin-bottom:4px;">REPORTED</div>
                    <div style="color:#e2e8f0; font-size:0.85rem;">{company_status}</div>
                </div>
            </div>
            <div style="background:{color}15; border-radius:6px; padding:10px; color:{color}; font-size:0.85rem;">
                {gap_desc}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def recommendation_card(index: int, text: str):
    """Render one actionable recommendation."""
    st.markdown(
        f"""
        <div style="
            display:flex; gap:16px; align-items:flex-start;
            background:#0f172a; border-radius:10px; padding:14px;
            border:1px solid #334155; margin-bottom:8px;
        ">
            <div style="
                min-width:32px; height:32px;
                background: linear-gradient(135deg, #3b82f6, #8b5cf6);
                border-radius:50%; display:flex; align-items:center;
                justify-content:center; font-weight:700; color:white; font-size:0.85rem;
            ">{index}</div>
            <div style="color:#e2e8f0; font-size:0.9rem; line-height:1.6;">{text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
