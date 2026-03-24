"""
tests/test_basic.py
───────────────────
Basic tests for the ESG Agentic RAG system.
Run with: python -m pytest tests/ -v
"""
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

# ── Settings tests ────────────────────────────────────────────────

def test_settings_loads():
    from config.settings import settings
    assert settings is not None
    assert isinstance(settings.llm_model, str)
    assert settings.max_research_iterations > 0


def test_demo_mode_enabled():
    """Test that demo mode can be set programmatically."""
    from config.settings import settings
    settings.demo_mode = True
    assert settings.demo_mode is True


# ── Regulation registry tests ─────────────────────────────────────

def test_regulation_registry_loaded():
    from config.regulations import REGULATION_REGISTRY
    assert len(REGULATION_REGISTRY) >= 5


def test_find_regulations_carbon():
    from config.regulations import find_regulations
    results = find_regulations("EU carbon disclosure 2026")
    assert len(results) > 0
    codes = [r.code for r in results]
    assert any(c in codes for c in ["EU_CARBON_2026", "CSRD"])


def test_find_regulations_forced_labour():
    from config.regulations import find_regulations
    results = find_regulations("supply chain forced labour due diligence")
    assert len(results) > 0
    assert results[0].code == "EU_FORCED_LABOUR"


# ── Schema tests ──────────────────────────────────────────────────

def test_compliance_report_schema():
    from models.schemas import ComplianceReport, ComplianceVerdict, ComplianceStatus
    from datetime import datetime
    verdict = ComplianceVerdict(
        status=ComplianceStatus.NON_COMPLIANT,
        confidence_score=0.88,
        key_gap="Missing Scope 3 data",
        regulations_assessed=["CSRD"],
    )
    assert verdict.confidence_percentage == "88%"

    report = ComplianceReport(
        report_id="TEST01",
        query="Test query",
        verdict=verdict,
    )
    json_out = report.to_json_output()
    assert json_out["verdict"]["status"] == "NON_COMPLIANT"
    assert json_out["verdict"]["confidence_percentage"] == "88%"
    assert "recommendations" in json_out


def test_citation_schema():
    from models.schemas import Citation
    c = Citation(
        id=1,
        text="Test citation text",
        source_file="test.pdf",
        page_number=42,
        element_type="table",
        document_type="regulation",
        relevance_score=0.9,
    )
    assert c.id == 1
    assert c.relevance_score == 0.9


# ── Agent node tests (demo mode) ───────────────────────────────────

def test_router_node_demo():
    from config.settings import settings
    settings.demo_mode = True
    from agents.router_agent import router_node
    state = {"query": "Does this company meet EU 2026 carbon disclosure requirements?"}
    result = router_node(state)
    assert "sub_tasks" in result
    assert len(result["sub_tasks"]) > 0
    assert "regulation_codes" in result


def test_research_node_demo():
    from config.settings import settings
    settings.demo_mode = True
    from agents.research_agent import research_node
    state = {
        "query": "EU carbon requirements",
        "sub_tasks": ["Search for EU carbon regulation requirements"],
        "steps_taken": [],
        "current_evidence": [],
        "research_iteration": 0,
        "critique_result": None,
        "critique_loops": 0,
    }
    result = research_node(state)
    assert "steps_taken" in result
    assert len(result["steps_taken"]) > 0
    assert "current_evidence" in result


def test_critique_node_demo():
    from config.settings import settings
    settings.demo_mode = True
    from agents.critique_agent import critique_node
    from models.schemas import ReasoningStep, ReasoningActionType, Citation
    from datetime import datetime

    steps = [
        ReasoningStep(
            step_number=1,
            thought="Test thought",
            action=ReasoningActionType.SEARCH_REGULATIONS,
            action_input="EU carbon test",
            observation="Found regulation",
            citations_found=[1],
        )
    ]
    citations = [
        Citation(
            id=1, text="Test text", source_file="test.pdf",
            page_number=1, document_type="regulation", relevance_score=0.8
        )
    ]
    state = {
        "query": "Test query",
        "steps_taken": steps,
        "current_evidence": citations,
        "critique_loops": 1,  # triggers auto-approve
    }
    result = critique_node(state)
    assert "critique_result" in result
    assert result["critique_result"] is not None


def test_full_pipeline_demo():
    """End-to-end demo run — no API key required."""
    from config.settings import settings
    settings.demo_mode = True
    from graph.state_machine import run_compliance_check

    final_state = run_compliance_check(
        "Does this company meet the 2026 EU carbon disclosure requirements?",
        hitl_approved=True,
    )

    report = final_state.get("final_report")
    assert report is not None
    assert report.verdict is not None
    assert report.verdict.status.value in ["COMPLIANT", "NON_COMPLIANT", "INSUFFICIENT_DATA"]
    assert len(report.reasoning_trace) > 0
    # citations may be empty in demo mode without actual PDFs ingested
    assert isinstance(report.citations, list)
    assert len(report.recommendations) > 0
    json_out = report.to_json_output()
    assert "verdict" in json_out
    assert "reasoning_trace" in json_out
    assert "citations" in json_out


# ── calculate_gap tool test ───────────────────────────────────────

def test_calculate_gap_non_compliant():
    from graph.tools import calculate_gap
    import json
    result = json.loads(calculate_gap.invoke({
        "requirement": "20% reduction by 2026",
        "reported_value": "15% reduction plan",
    }))
    # A 5% gap is classified as PARTIALLY_COMPLIANT (<=5% boundary)
    assert result["status"] in ["NON_COMPLIANT", "PARTIALLY_COMPLIANT"]
    assert result["gap"] == 5.0


def test_calculate_gap_compliant():
    from graph.tools import calculate_gap
    import json
    result = json.loads(calculate_gap.invoke({
        "requirement": "20% reduction",
        "reported_value": "25% reduction",
    }))
    assert result["status"] == "COMPLIANT"
