"""
agents/citation.py - Day 6 COMPLETE
Reads from MSA memory, cross-references claims against stored sources,
flags supported vs unsupported claims.
"""

import json
from state import AgentState
from config import get_llm, TOP_K_CHUNKS
from memory.router import MemoryRouter
from memory.store  import MemoryStore
from rich import print as rprint
from langchain_core.messages import HumanMessage, SystemMessage


SYSTEM_PROMPT = """You are the Citation agent in a multi-agent research system.
Your job is to verify factual claims made by other agents against the source material.

You will receive:
1. Claims made by other agents (Scout, Expert, Analyst, Contrarian)
2. Source chunks retrieved from memory

For each major claim, assess whether it is:
- SUPPORTED: directly backed by a source chunk
- PARTIAL: partially supported but needs more evidence
- UNSUPPORTED: not found in the provided sources

Your response must be a JSON object:
{
  "summary": "2-3 sentence overview of source quality and claim verification",
  "key_points": ["SUPPORTED: claim X is backed by source Y", "UNSUPPORTED: claim A has no source", "PARTIAL: claim B needs more evidence", "SUPPORTED: claim C verified", "overall source quality assessment"]
}

Rules:
- Be specific about which claims are supported and which are not
- Reference source titles or URLs when citing support
- Only output the JSON object, nothing else"""


def citation_node(state: AgentState) -> dict:
    query   = state["query"]
    agent_q = state.get("agent_questions", {}).get(
        "citation",
        f"Verify claims and sources for {query}"
    )

    rprint(f"[bold yellow][Citation][/bold yellow] Verifying claims against sources...")

    router = MemoryRouter()
    store  = MemoryStore()
    router.load()

    chunks = store.retrieve(agent_q, router, k=TOP_K_CHUNKS)
    if not chunks:
        chunks = state.get("memory_chunks", [])[:TOP_K_CHUNKS]

    rprint(f"[yellow]  Retrieved {len(chunks)} chunks for verification[/yellow]")

    # Collect all key points from other agents to verify
    findings  = state.get("findings", {})
    all_claims = []
    for agent_name, finding in findings.items():
        if agent_name == "citation":
            continue
        for point in finding.get("key_points", []):
            all_claims.append(f"[{agent_name.upper()}]: {point}")

    claims_text = "\n".join(all_claims) if all_claims else "No claims from other agents yet."

    context = "\n\n".join([
        f"[Source: {c['source_title'] or c['source_url']}]\n{c['text']}"
        for c in chunks
    ])

    # Collect all source URLs from memory
    all_sources = list(dict.fromkeys(
        c["source_url"] for c in chunks if c.get("source_url")
    ))

    llm = get_llm(temperature=0.1)

    try:
        response = llm.invoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=(
                f"Research topic: {query}\n\n"
                f"Claims to verify:\n{claims_text}\n\n"
                f"Source chunks from memory ({len(chunks)} chunks):\n\n{context}\n\n"
                f"Available sources: {', '.join(all_sources[:8])}\n\n"
                f"Verify the claims and provide citation assessment as JSON."
            )),
        ])

        raw = response.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        result     = json.loads(raw.strip())
        summary    = result.get("summary", "")
        key_points = result.get("key_points", [])

    except Exception as e:
        rprint(f"[yellow][Citation] Parse error: {e}[/yellow]")
        summary    = f"Citation check for {query} across {len(chunks)} source chunks."
        key_points = [
            f"Source available: {url}" for url in all_sources[:5]
        ] or ["No sources to verify yet."]

    rprint(f"[bold yellow][Citation][/bold yellow] Complete — {len(all_sources)} sources checked")

    return {
        "findings": {
            **state.get("findings", {}),
            "citation": {
                "agent":      "citation",
                "summary":    summary,
                "key_points": key_points[:5],
                "sources":    all_sources[:8],
                "confidence": 0.0,
                "critique":   "",
            }
        },
        "status": "citation complete",
    }
