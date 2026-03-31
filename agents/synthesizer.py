"""
agents/synthesizer.py - Day 8 COMPLETE
MoA pattern: treats all 5 agent outputs as proposer layer,
one aggregator pass resolves conflicts weighted by confidence scores.
"""

import json
from state import AgentState
from config import get_llm
from rich import print as rprint
from langchain_core.messages import HumanMessage, SystemMessage


SYSTEM_PROMPT = """You are the Synthesis agent in a multi-agent research system.
You receive outputs from 5 specialist agents and produce a unified synthesis.

Each agent has a confidence score (1-10) from the critic. Weight higher-confidence
agents more heavily. Resolve any conflicts between agents explicitly.

Your response must be a JSON object:
{
  "executive_summary": "4-5 sentence synthesis covering the most important findings, with specific facts and numbers",
  "main_conclusions": ["conclusion 1", "conclusion 2", "conclusion 3"],
  "key_conflicts": ["conflict between agent X and Y: resolved by..."],
  "confidence": "HIGH / MEDIUM / LOW — one sentence explanation"
}

Rules:
- The executive_summary must contain specific numbers and facts from the agents
- Explicitly note where Contrarian challenges Expert or Scout
- Weight agents with higher confidence scores more heavily
- Only output the JSON object, nothing else"""


def synthesizer_node(state: AgentState) -> dict:
    rprint(f"[bold cyan][Synthesizer][/bold cyan] Running MoA aggregation pass...")

    findings = state.get("findings", {})
    scores   = state.get("confidence_scores", {})

    if not findings:
        return {
            "synthesis": "No agent findings available for synthesis.",
            "status":    "synthesis complete",
        }

    # Build proposer layer — all agent outputs with their scores
    proposer_text = ""
    for agent_name, finding in findings.items():
        score      = scores.get(agent_name, 0.0)
        summary    = finding.get("summary", "")
        key_points = finding.get("key_points", [])
        critique   = finding.get("critique", "")
        pts        = "\n".join(f"  - {p}" for p in key_points)
        proposer_text += (
            f"\n\n[{agent_name.upper()} — confidence {score}/10]\n"
            f"Summary: {summary}\n"
            f"Key points:\n{pts}\n"
            f"Critic note: {critique}"
        )

    llm = get_llm(temperature=0.3)

    try:
        response = llm.invoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=(
                f"Research query: {state['query']}\n\n"
                f"Agent outputs (proposer layer):{proposer_text}\n\n"
                f"Produce unified synthesis as JSON."
            )),
        ])

        raw = response.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        result = json.loads(raw.strip())

        exec_summary = result.get("executive_summary", "")
        conclusions  = result.get("main_conclusions",  [])
        conflicts    = result.get("key_conflicts",     [])
        confidence   = result.get("confidence",        "")

        # Build full synthesis text
        conclusions_text = "\n".join(f"- {c}" for c in conclusions)
        conflicts_text   = "\n".join(f"- {c}" for c in conflicts) if conflicts else "- No major conflicts detected"

        synthesis = (
            f"{exec_summary}\n\n"
            f"**Main conclusions:**\n{conclusions_text}\n\n"
            f"**Conflicts resolved:**\n{conflicts_text}\n\n"
            f"**Overall confidence:** {confidence}"
        )

    except Exception as e:
        rprint(f"[yellow][Synthesizer] Parse error: {e}[/yellow]")
        summaries = [f.get("summary","") for f in findings.values()]
        synthesis = " ".join(summaries)

    rprint(f"[bold cyan][Synthesizer][/bold cyan] Complete")

    return {
        "synthesis": synthesis,
        "status":    "synthesis complete",
    }
