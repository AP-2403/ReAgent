"""
agents/expert.py - Day 5 COMPLETE
Reads Scout chunks from MSA two-tier memory via sparse router,
synthesises deep knowledge using retrieved context.
"""

from state import AgentState
from config import get_llm, TOP_K_CHUNKS
from memory.router import MemoryRouter
from memory.store  import MemoryStore
from rich import print as rprint
from langchain_core.messages import HumanMessage, SystemMessage


SYSTEM_PROMPT = """You are the Domain Expert agent in a multi-agent research system.
You receive retrieved context chunks from memory and synthesise deep, insightful analysis.

Your response must be a JSON object with this exact structure:
{
  "summary": "3-4 sentence expert synthesis of the topic based on the provided context",
  "key_points": ["insight 1", "insight 2", "insight 3", "insight 4", "insight 5"]
}

Rules:
- Base your analysis strictly on the provided context chunks
- key_points must be 5 specific, non-obvious expert insights
- Do not invent facts not present in the context
- Only output the JSON object"""


def expert_node(state: AgentState) -> dict:
    query   = state["query"]
    agent_q = state.get("agent_questions", {}).get(
        "expert", f"Provide expert analysis of {query}"
    )

    rprint(f"[bold cyan][Domain Expert][/bold cyan] Retrieving from MSA memory...")

    # MSA two-tier retrieval
    router = MemoryRouter()
    store  = MemoryStore()
    router.load()

    chunks = store.retrieve(agent_q, router, k=TOP_K_CHUNKS)

    if not chunks:
        # Fallback: use state memory_chunks directly
        chunks = state.get("memory_chunks", [])[:TOP_K_CHUNKS]

    rprint(f"[cyan]  Retrieved {len(chunks)} chunks from memory[/cyan]")

    if not chunks:
        return {
            "findings": {
                **state.get("findings", {}),
                "expert": {
                    "agent":      "expert",
                    "summary":    "No memory chunks available yet for expert analysis.",
                    "key_points": ["Run Scout first to populate memory."],
                    "sources":    [],
                    "confidence": 0.0,
                    "critique":   "",
                }
            },
            "status": "expert complete",
        }

    context = "\n\n".join([
        f"[Source: {c['source_title'] or c['source_url']}]\n{c['text']}"
        for c in chunks
    ])

    llm = get_llm(temperature=0.3)
    import json

    try:
        response = llm.invoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=(
                f"Research question: {agent_q}\n\n"
                f"Context from memory ({len(chunks)} chunks):\n\n{context}\n\n"
                f"Provide your expert analysis as JSON."
            )),
        ])

        raw = response.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip()
        result = json.loads(raw)
        summary    = result.get("summary", "")
        key_points = result.get("key_points", [])

    except Exception as e:
        rprint(f"[yellow][Expert] Parse error: {e}[/yellow]")
        summary    = f"Expert analysis of {query} based on {len(chunks)} retrieved chunks."
        key_points = [c["text"][:100] for c in chunks[:5]]

    sources = list(dict.fromkeys(
        c["source_url"] for c in chunks if c.get("source_url")
    ))

    rprint(f"[bold cyan][Domain Expert][/bold cyan] Complete")

    return {
        "findings": {
            **state.get("findings", {}),
            "expert": {
                "agent":      "expert",
                "summary":    summary,
                "key_points": key_points[:5],
                "sources":    sources[:5],
                "confidence": 0.0,
                "critique":   "",
            }
        },
        "status": "expert complete",
    }
