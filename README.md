# Bank AI Act Auditor
**[Try the live demo](https://agentic-rag-eu-ai-act-banking.streamlit.app/)**
Describe a bank's AI system for a full audit, or ask a question such as "Can we train on client data?"


[![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

Describe an AI system used by a bank. The auditor gives its risk class under the EU AI Act, the deadline, the possible
fine and what is missing. **Every quote is checked against the law**, and when the evidence is weak it says so
instead of guessing.

![Audit of a loan scoring system](docs/audit.png)

> Decision support only. This is not legal advice.

## Results

<!-- results:start -->
| | Basic RAG | This auditor (AI) | Rule-based mode |
|---|---|---|---|
| Correct risk class | 16/20 | 20/20 | 20/20 |
| Cited the expected provision | 11/16 | 16/16 | 16/16 |
| Citations that are genuine | 18/21 | 27/27 | 26/26 |
| Failed runs | 0 | 0 | 0 |
| Median time | 7.3 s | 29.9 s | 0.6 s |
| Tokens per audit | 1,194 | 7,006 | 0 |
| Cost per audit | not configured | not configured | not configured |

20 cases, `google_genai:gemini-3.5-flash-lite`, 2026-12-27. The rules were written with these cases in view.
<!-- results:end -->

**Search**, on the real law:

<!-- retrieval:start -->
| Search | Expected rule found in the top 8 |
|---|---|
| Vector only | 81% |
| Hybrid | 81% |
| Hybrid + reranking | 88% |
<!-- retrieval:end -->

**Rule-based mode on new wording.** The dangerous mistake is being too lenient, such as calling a high-risk system
minimal:

<!-- wording:start -->
| Test set | Correct | Asked for more detail | Too lenient |
|---|---|---|---|
| Wording 1: used to write the rules | 16/16 | 0 | 0 |
| Wording 2: used to improve the rules | 21/22 | 0 | 0 |
| Wording 3: blind | 16/18 | 2 | 0 |
<!-- wording:end -->

**How to read these**

- The cases are few, written for this project, and not reviewed by a lawyer.
- The rules first got only 7 of 22 on Wording 2, with one lenient mistake. They were then improved using it, so only
  Wording 3 is a blind result. That weakness is why the AI mode exists.
- The knowledge graph was designed around the same banking topics, which favours this auditor over basic RAG.
- A citation check proves that a quote is real, not that it is the right quote.

## Why it is hard

Similar systems get different answers:

| System | Expected |
|---|---|
| Scores individuals for loans | High-risk |
| Detects payment fraud | Excluded from the credit-scoring category |
| Scores companies, not people | Outside the credit-scoring category |
| Infers employees' emotions | Prohibited, with narrow exceptions |

## How it works

```mermaid
flowchart LR
  A[Intake] --> B[Classifier]
  B --> C[Gap analyst]
  C --> D[Critic]
  D -- revise --> B
  D --> E[Citation check]
  E --> F{{Human approval}}
  F -- send back --> B
  F -- approve --> G[Report]
  E -- no evidence --> G
  A -- too vague --> G
```

| Part | Choice | Why |
|---|---|---|
| Data | The full consolidated Act, split into 884 citable rules | A citation must point to one exact rule |
| Search | Dense + sparse vectors in Qdrant, fused and reranked | Legal text needs exact terms and meaning |
| Knowledge graph | Cross-references from the text + a small banking ontology | One rule often depends on another |
| Citation check | Plain code, no LLM | A model should not grade its own quotes |
| Deadlines and fines | Plain code with checked quotes | They follow from the risk class, so a model should not guess them |
| No AI key | A separate rule-based mode | The demo always works, and it is never a silent fallback |
| Failure | Abstain | An invented legal answer is worse than none |
| Approval | LangGraph `interrupt` with saved state | The approved draft is the one that is published |
| Report | Rendered from checked data, no LLM | Nothing new can appear after approval |
| MCP server | Search and draft only | An AI assistant cannot approve its own audit |
| Prompt injection | Input is fenced and flagged; outputs are typed and checked | Descriptions are untrusted |

## Run it

Python 3.12+. The law is already included.

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

This starts the rule-based mode. For the AI mode, copy `.env.example` to `.env` and add a key. Google offers a free one.

| Interface | Command |
|---|---|
| Web app | `streamlit run streamlit_app.py` |
| HTTP API | `uvicorn auditor.api:app` (set `API_KEY` before exposing it) |
| MCP server | `python -m auditor.mcp_server` |
| Docker | `docker build -t auditor . && docker run -p 8501:8501 auditor` |
| Tests, no key needed | `pip install -r requirements-dev.txt && pytest` |
| Evaluation | `python -m evals.run`, or the **Evaluate** workflow |
| Reload the law | `python -m auditor.corpus ai_act.pdf` |

## From v1 to v2

This repo began in March 2026 as an ESG compliance assistant, kept at the tag
[`v1-esg`](../../tree/v1-esg). Reviewing it exposed real weaknesses, so v2 is a rebuild for banking:

| | v1: ESG | v2: Banking |
|---|---|---|
| Search | Vector only | Hybrid, reranked, with a knowledge graph |
| Model failure | Fell back to mock data | Abstains |
| Human approval | Report was written first | Real pause before the report |
| Evaluation | Ran on mock answers | Runs on the real system, against a baseline |

## Limits

- It covers the AI Act only: not GDPR, DORA or national law.
- The consolidated text has no recitals, which sometimes matter for interpretation.
- Pattern-based injection detection can be bypassed. The typed outputs, citation check and human approval still apply.
- The rule-based mode knows common bank systems and English wording only.
- On a free AI plan, the provider may use what you type. Do not enter confidential data.
- The API key protects the whole service; there are no user accounts, and reviewer names are not verified.

Legal text: © European Union, [EUR-Lex](https://eur-lex.europa.eu/eli/reg/2024/1689/2026-07-27/eng), version of 27 July 2026, split into rules for this
project. Only the Official Journal version is authentic.
