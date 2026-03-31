"""
agents/critic.py - Day 8 COMPLETE
Reflexion pattern: reads all 5 agent outputs, scores each 1-10,
flags weak agents for re-run with written critique as context.
"""

import json
from state import AgentState
from config import get_llm, CONFIDENCE_THRESHOLD
from rich import print as rprint
from langchain_core.messages import HumanMessage, SystemMessage


SYSTEM_PROMPT = """You are the Critic agent in a multi-agent research system.
You evaluate the outputs of 5 specialist agents and score each one.

You will receive summaries and key points from each agent.
Score each agent 1-10 on these criteria:
- Specificity: are claims specific with real details, or vague?
- Evidence: are claims backed by real sources?
- Relevance: does the output actually answer the agent's question?
- Depth: is the analysis substantive, not just surface-level?

Your response must be a JSON object:
{
  "scores": {
    "scout":      8,
    "expert":     7,
    "analyst":    9,
    "contrarian": 6,
    "citation":   8
  },
  "critiques": {
    "scout":      "one sentence critique or praise",
    "expert":     "one sentence critique or praise",
    "analyst":    "one sentence critique or praise",
    "contrarian": "one sentence critique or praise",
    "citation":   "one sentence critique or praise"
  },
  "overall": "one sentence summary of the research quality overall"
}

Rules:
- Be genuinely critical — do not give everyone 8+ automatically
- A score below 7 means the agent should redo its work
- Scores must be integers 1-10
- Only output the JSON object, nothing else"""


def critic_node(state: AgentState) -> dict:
    rprint(f"[bold magenta][Critic][/bold magenta] Running Reflexion evaluation...")

    findings   = state.get("findings", {})
    iteration  = state.get("iteration_count", 0)

    if not findings:
        rprint("[yellow][Critic] No findings to evaluate[/yellow]")
        return {
            "confidence_scores": {},
            "critiques":         {},
            "agents_to_rerun":   [],
            "status":            "critic complete — no findings",
        }

    # Build evaluation prompt from all agent outputs
    agent_summaries = ""
    for agent_name, finding in findings.items():
        summary    = finding.get("summary", "")
        key_points = finding.get("key_points", [])
        pts        = "\n".join(f"  - {p}" for p in key_points)
        agent_summaries += f"\n\n[{agent_name.upper()} AGENT]\nSummary: {summary}\nKey points:\n{pts}"

    llm = get_llm(temperature=0.2)

    try:
        response = llm.invoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=(
                f"Research query: {state['query']}\n\n"
                f"Iteration: {iteration + 1}\n\n"
                f"Agent outputs to evaluate:{agent_summaries}\n\n"
                f"Score each agent and provide critiques as JSON."
            )),
        ])

        raw = response.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        result = json.loads(raw.strip())

        scores   = result.get("scores",   {})
        crits    = result.get("critiques", {})
        overall  = result.get("overall",  "")

        # Convert scores to float
        scores = {k: float(v) for k, v in scores.items()}

    except Exception as e:
        rprint(f"[yellow][Critic] Parse error: {e} — using default scores[/yellow]")
        scores  = {a: 7.5 for a in findings}
        crits   = {a: "Could not evaluate." for a in findings}
        overall = "Evaluation failed."

    # Flag agents below threshold for re-run
    agents_to_rerun = [
        agent for agent, score in scores.items()
        if score < CONFIDENCE_THRESHOLD
    ]

    # Print score table
    rprint(f"[bold magenta][Critic][/bold magenta] Scores (threshold: {CONFIDENCE_THRESHOLD}):")
    for agent, score in scores.items():
        color  = "green" if score >= CONFIDENCE_THRESHOLD else "red"
        rerun  = " <- RE-RUN" if agent in agents_to_rerun else ""
        critique = crits.get(agent, "")
        rprint(f"  [{color}]{agent:12} {score:4.1f}[/{color}]{rerun}  {critique}")

    if agents_to_rerun and iteration < 3:
        rprint(f"[bold magenta][Critic][/bold magenta] Looping back — {len(agents_to_rerun)} agents need re-run")
    else:
        rprint(f"[bold magenta][Critic][/bold magenta] All agents passed — continuing to synthesis")

    # Store critiques back into findings so agents can read them on re-run
    updated_findings = dict(findings)
    for agent_name, finding in updated_findings.items():
        finding["confidence"] = scores.get(agent_name, 0.0)
        finding["critique"]   = crits.get(agent_name, "")

    return {
        "findings":         updated_findings,
        "confidence_scores": scores,
        "critiques":         crits,
        "agents_to_rerun":   agents_to_rerun,
        "status":            f"critic complete — {len(agents_to_rerun)} flagged — {overall}",
    }
