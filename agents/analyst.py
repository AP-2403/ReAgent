"""
agents/analyst.py - Day 6 COMPLETE
Reads from MSA memory, focuses on quantitative data, numbers, trends.
"""

import json
from state import AgentState
from config import get_llm, TOP_K_CHUNKS
from memory.router import MemoryRouter
from memory.store  import MemoryStore
from rich import print as rprint
from langchain_core.messages import HumanMessage, SystemMessage


SYSTEM_PROMPT = """You are the Analyst agent in a multi-agent research system.
You focus exclusively on quantitative data: numbers, percentages, market share,
revenue, growth rates, timelines, funding rounds, and measurable trends.

Your response must be a JSON object:
{
  "summary": "2-3 sentence quantitative summary containing specific numbers and percentages",
  "key_points": ["specific data point with number", "specific data point with number", "specific data point with number", "specific data point with number", "specific data point with number"]
}

Rules:
- Every key_point MUST contain a specific number, percentage, date, or dollar figure if available
- Base analysis strictly on the provided context chunks
- If a claim lacks a number, note it as qualitative
- Only output the JSON object, nothing else"""


def analyst_node(state: AgentState) -> dict:
    query   = state["query"]
    agent_q = state.get("agent_questions", {}).get(
        "analyst", f"Quantitative data, market share, and revenue trends for {query}"
    )

    rprint(f"[bold blue][Analyst][/bold blue] Retrieving from MSA memory...")

    router = MemoryRouter()
    store  = MemoryStore()
    router.load()

    chunks = store.retrieve(agent_q, router, k=TOP_K_CHUNKS)
    if not chunks:
        chunks = state.get("memory_chunks", [])[:TOP_K_CHUNKS]

    rprint(f"[blue]  Retrieved {len(chunks)} chunks[/blue]")

    if not chunks:
        return {
            "findings": {
                **state.get("findings", {}),
                "analyst": {
                    "agent":      "analyst",
                    "summary":    "No data available for quantitative analysis.",
                    "key_points": ["Run Scout first to populate memory."],
                    "sources":    [],
                    "confidence": 0.0,
                    "critique":   "",
                }
            },
            "status": "analyst complete",
        }

    context = "\n\n".join([
        f"[Source: {c['source_title'] or c['source_url']}]\n{c['text']}"
        for c in chunks
    ])

    llm = get_llm(temperature=0.1)

    try:
        response = llm.invoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=(
                f"Research question: {agent_q}\n\n"
                f"Context ({len(chunks)} chunks):\n\n{context}\n\n"
                f"Extract all quantitative data points as JSON."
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
        rprint(f"[yellow][Analyst] Parse error: {e}[/yellow]")
        summary    = f"Quantitative analysis of {query} from {len(chunks)} memory chunks."
        key_points = [c["text"][:120] for c in chunks[:5]]

    sources = list(dict.fromkeys(
        c["source_url"] for c in chunks if c.get("source_url")
    ))

    rprint(f"[bold blue][Analyst][/bold blue] Complete")

    return {
        "findings": {
            **state.get("findings", {}),
            "analyst": {
                "agent":      "analyst",
                "summary":    summary,
                "key_points": key_points[:5],
                "sources":    sources[:5],
                "confidence": 0.0,
                "critique":   "",
            }
        },
        "status": "analyst complete",
    }
