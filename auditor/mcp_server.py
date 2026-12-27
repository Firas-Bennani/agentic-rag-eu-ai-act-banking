"""MCP server, so other AI assistants can use the auditor.   python -m auditor.mcp_server

Approval is deliberately not a tool: an AI assistant must not sign off its own audit.
"""

from mcp.server import MCPServer

from auditor.service import get_auditor

server = MCPServer(
    "bank-ai-act-auditor",
    instructions="Search the EU AI Act and draft audits of bank AI systems. Drafts need human approval in the app.",
)


@server.tool()
def search_ai_act(query: str) -> list[dict]:
    """Find AI Act provisions with hybrid search. Returns ids, titles and exact text."""
    return [p.model_dump() for p in get_auditor().retriever.hybrid(query[:500])]


@server.tool()
def get_provision(provision_id: str) -> dict:
    """Get one provision, such as "Art. 6(2)" or "Annex III(5)(b)", and the provisions linked to it."""
    retriever = get_auditor().retriever
    found = retriever.get([provision_id])
    if not found:
        return {"error": f"Unknown provision: {provision_id}"}
    return found[0].model_dump() | {"related": retriever.graph.neighbours(provision_id)}


@server.tool()
def draft_audit(system_description: str) -> dict:
    """Draft an audit of a bank AI system. The result is not approved until a human signs it off."""
    auditor = get_auditor()
    audit_id = auditor.start(system_description)
    s = auditor.state(audit_id)
    return {
        "audit_id": audit_id,
        "status": auditor.status(audit_id),
        "classification": s["classification"],
        "gaps": s.get("gaps", []),
        "removed_by_citation_check": s.get("removed", []),
        "warnings": s.get("warnings", []),
    }


if __name__ == "__main__":
    server.run()
