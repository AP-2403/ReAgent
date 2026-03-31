"""
agents/contrarian.py - Day 6 COMPLETE
Reads from MSA memory, argues the opposite — risks, criticisms,
counterarguments, failure modes. Forced devil's advocate.
"""

import json
from state import AgentState
from config import get_llm, TOP_K_CHUNKS
from memory.router import MemoryRouter
from memory.store  import MemoryStore
from rich import print as rprint
from langchain_core.messages import HumanMessage, SystemMessage


SYSTEM_PROMPT = """You are the Contrarian agent in a multi-agent research system.
Your ONLY job is to find risks, weaknesses, counterarguments, and failure modes.
You must actively challenge the dominant narrative in the provided context.

You MUST find at least 3 genuine counterpoints even if the context seems positive.

Your response must be a JSON object:
{
  "summary": "2-3 sentence contrarian take — what could go wrong or is being overlooked",
  "key_points": ["risk or counterpoint 1", "risk or counterpoint 2", "risk or counterpoint 3", "risk or counterpoint 4", "risk or counterpoint 5"]
}

Rules:
- Every key_point must be a specific risk, criticism, or counterargument
- Do not repeat what other agents might say positively — challenge it
- Base arguments on the context but push against the grain
- Only output the JSON object, nothing else"""


def contrarian_node(state: AgentState) -> dict:
    query   = state["query"]
    agent_q = state.get("agent_questions", {}).get(
        "contrarian",
        f"What are the risks, criticisms, and counterarguments for {query}?"
    )

    rprint(f"[bold red][Contrarian][/bold red] Retrieving from MSA memory...")

    router = MemoryRouter()
    store  = MemoryStore()
    router.load()

    chunks = store.retrieve(agent_q, router, k=TOP_K_CHUNKS)
    if not chunks:
        chunks = state.get("memory_chunks", [])[:TOP_K_CHUNKS]

    rprint(f"[red]  Retrieved {len(chunks)} chunks[/red]")

    if not chunks:
        return {
            "findings": {
                **state.get("findings", {}),
                "contrarian": {
                    "agent":      "contrarian",
                    "summary":    "No context available for contrarian analysis.",
                    "key_points": ["Run Scout first to populate memory."],
                    "sources":    [],
                    "confidence": 0.0,
                    "critique":   "",
                }
            },
            "status": "contrarian complete",
        }

    context = "\n\n".join([
        f"[Source: {c['source_title'] or c['source_url']}]\n{c['text']}"
        for c in chunks
    ])

    # Also pass in what other agents found so Contrarian can challenge them
    scout_summary   = state.get("findings", {}).get("scout",   {}).get("summary", "")
    expert_summary  = state.get("findings", {}).get("expert",  {}).get("summary", "")
    analyst_summary = state.get("findings", {}).get("analyst", {}).get("summary", "")

    other_findings = ""
    if any([scout_summary, expert_summary, analyst_summary]):
        other_findings = f"""
Other agents have concluded:
- Scout: {scout_summary}
- Expert: {expert_summary}
- Analyst: {analyst_summary}

Challenge and find holes in these conclusions.
"""

    llm = get_llm(temperature=0.5)

    try:
        response = llm.invoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=(
                f"Research question: {agent_q}\n\n"
                f"Context ({len(chunks)} chunks):\n\n{context}\n\n"
                f"{other_findings}"
                f"Provide your contrarian analysis as JSON."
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
        rprint(f"[yellow][Contrarian] Parse error: {e}[/yellow]")
        summary    = f"Contrarian analysis of {query}."
        key_points = [c["text"][:120] for c in chunks[:5]]

    sources = list(dict.fromkeys(
        c["source_url"] for c in chunks if c.get("source_url")
    ))

    rprint(f"[bold red][Contrarian][/bold red] Complete")

    return {
        "findings": {
            **state.get("findings", {}),
            "contrarian": {
                "agent":      "contrarian",
                "summary":    summary,
                "key_points": key_points[:5],
                "sources":    sources[:5],
                "confidence": 0.0,
                "critique":   "",
            }
        },
        "status": "contrarian complete",
    }
