# ESG Agentic RAG — Regulatory Compliance System

> Multi-agent, evidence-backed ESG compliance analysis powered by LangGraph, Unstructured.io, and ChromaDB.

---

## Architecture Overview

```
User Query
    │
    ▼
┌─────────────┐    ┌─────────────────┐    ┌──────────────────┐
│   Router/   │───▶│  Research Agent │◀──▶│  Critique Agent  │
│   Planner   │    │  (ReAct Loop)   │    │  (Devil's Adv.)  │
└─────────────┘    └─────────────────┘    └──────────────────┘
                           │                        │
                           │ APPROVED               │ REJECTED
                           ▼                        │ (loop back)
                   ┌─────────────┐                  │
                   │ HITL Gate   │◀─────────────────┘
                   │ (Human Rev.)│
                   └─────────────┘
                           │
                           ▼
                   ┌─────────────────────────────────────┐
                   │        Compliance Report            │
                   │  • Status (COMPLIANT/NON_COMPLIANT) │
                   │  • Confidence Score                 │
                   │  • ReAct Reasoning Trace            │
                   │  • Hyperlinked Citations            │
                   │  • Gap Analysis                     │
                   │  • Actionable Recommendations       │
                   └─────────────────────────────────────┘
```

## Project Structure

```
esg_rag/
├── main.py                    # CLI entry point
├── requirements.txt
├── .env.example               # Environment variable template
├── config/
│   ├── settings.py            # Pydantic-settings config
│   └── regulations.py         # ESG regulation registry (10 regulations)
├── models/
│   ├── state.py               # LangGraph AgentState TypedDict
│   └── schemas.py             # Pydantic v2 models (ComplianceReport, Citation, etc.)
├── agents/
│   ├── ingestion_agent.py     # Unstructured.io PDF parser
│   ├── router_agent.py        # Query decomposer / planner
│   ├── research_agent.py      # ReAct loop (Reason + Act)
│   ├── critique_agent.py      # Devil's Advocate reviewer
│   ├── hitl_gate.py           # Human-in-the-Loop checkpoint
│   └── report_agent.py        # Final report generator
├── graph/
│   ├── state_machine.py       # LangGraph state machine
│   └── tools.py               # LangChain tools (search, gap calc)
├── utils/
│   ├── vector_store.py        # ChromaDB manager
│   ├── embeddings.py          # Embedding model factory
│   └── document_loader.py     # Batch ingestion orchestrator
├── evaluation/
│   ├── golden_dataset.json    # 10 Q&A pairs for evaluation
│   └── ragas_eval.py          # Ragas evaluation runner
├── ui/
│   ├── app.py                 # Streamlit dashboard
│   └── components.py          # Reusable UI components
├── sample_docs/
│   ├── regulations/           # Place regulation PDFs here
│   └── company_reports/       # Place company ESG report PDFs here
└── tests/
    └── test_basic.py          # Pytest test suite
```

## Tech Stack

| Layer | Technology |
|---|---|
| Orchestration | LangGraph (state machine) |
| LLM | GPT-4o / Gemini (configurable) |
| PDF Parsing | Unstructured.io + pdfplumber fallback |
| Vector Store | ChromaDB (local persistent) |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` |
| Web Search | Tavily (free tier) |
| Evaluation | Ragas |
| Dashboard | Streamlit |
| Data Models | Pydantic v2 |

---

## Quick Start

### 1. Install Dependencies

```bash
cd esg_rag
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
copy .env.example .env
# Edit .env with your API keys
```

### 3. Run in Demo Mode (No API Key Required)

```bash
# CLI demo — runs full pipeline with mock LLM responses
python main.py --query "Does this company meet the 2026 EU carbon disclosure requirements?" --demo --auto-approve

# Streamlit UI (demo mode toggleable in sidebar)
streamlit run ui/app.py
```

### 4. Run with Real LLM

Set `OPENAI_API_KEY` in `.env`, then:

```bash
python main.py --query "Does this company meet the 2026 EU carbon requirements?"
```

---

## Ingesting Your Documents

### Option A: CLI
```bash
# Place PDFs in sample_docs/ directories, then:
python -m utils.document_loader
```

### Option B: Streamlit Sidebar
Upload PDFs directly in the UI — the system auto-classifies as `regulation` or `company_report`.

---

## Output Format (JSON)

```json
{
  "verdict": {
    "status": "NON_COMPLIANT",
    "confidence_score": 0.88,
    "confidence_percentage": "88%",
    "key_gap": "Missing Scope 3 downstream emissions data for 2025",
    "regulations_assessed": ["CSRD", "EU_CARBON_2026"],
    "gaps": [
      {
        "regulation_section": "CSRD ESRS E1 — Art. 4 §2",
        "requirement": "20% GHG reduction by 2026 vs 2020 baseline",
        "company_status": "15% reduction target stated",
        "gap_description": "5% shortfall in carbon reduction plan",
        "severity": "high"
      }
    ]
  },
  "reasoning_trace": [
    {
      "step": 1,
      "thought": "I need to find the specific carbon emission limits for EU 2026",
      "action": "search_regulations",
      "action_input": "EU CSRD carbon reduction target 2026 Scope 3",
      "observation": "Found CSRD ESRS E1 requiring 20% reduction...",
      "citations_found": [1]
    }
  ],
  "citations": [
    {
      "id": 1,
      "text": "Companies must disclose Scope 1, 2, 3 GHG emissions...",
      "source_file": "EU_CSRD_Final.pdf",
      "page_number": 42,
      "table_ref": "Table 3.1",
      "document_type": "regulation",
      "relevance_score": 0.92
    }
  ],
  "recommendations": [
    "Commission a Scope 3 downstream audit for FY2025 before June 2026 CSRD filing."
  ]
}
```

---

## Running Tests

```bash
python -m pytest tests/ -v
```

---

## Evaluation (Ragas)

```bash
# Quick evaluation (3 questions)
python -m evaluation.ragas_eval --sample 3

# Full 10-question evaluation
python -m evaluation.ragas_eval
```

Metrics computed:
- **Status Accuracy**: Predicted vs expected compliance status
- **Context Precision**: Right section of the document found? (requires OpenAI key)
- **Faithfulness**: Answer grounded in retrieved documents?
- **Answer Relevancy**: Response answers the question?

---

## Supported Regulations

| Code | Regulation | Jurisdiction | Year |
|---|---|---|---|
| CSRD | Corporate Sustainability Reporting Directive | EU | 2024 |
| EU_CARBON_2026 | EU Carbon Disclosure Requirements 2026 (ESRS E1) | EU | 2026 |
| EU_TAXONOMY | EU Taxonomy Regulation | EU | 2020 |
| SFDR | Sustainable Finance Disclosure Regulation | EU | 2021 |
| CBAM | Carbon Border Adjustment Mechanism | EU | 2026 |
| EU_FORCED_LABOUR | EU Forced Labour Regulation | EU | 2025 |
| SEC_CLIMATE | SEC Climate-Related Disclosures Rule | US | 2024 |
| TCFD | Task Force on Climate-related Financial Disclosures | Global | 2017 |
| GRI | Global Reporting Initiative Standards | Global | 2021 |
| UNGP | UN Guiding Principles on Business & Human Rights | Global | 2011 |
