"""
agents/orchestrator.py — Day 2 COMPLETE

What changed from Day 1:
  - Real LLM call via Groq (llama-3.3-70b-versatile)
  - Query is decomposed into 5 targeted sub-questions,
    one tailored for each specialist agent
  - Sub-questions are stored in state so agents can
    read their specific angle on Day 3+
"""

from state import AgentState
from config import get_llm
from rich import print as rprint
from langchain_core.messages import HumanMessage, SystemMessage


SYSTEM_PROMPT = """You are the orchestrator of a multi-agent research system.
Your job is to decompose a user query into exactly 5 focused sub-questions,
one for each specialist agent. Each sub-question should be specific and useful
for that agent's role.

Return ONLY a JSON object with this exact structure — no explanation, no markdown:
{
  "scout":      "sub-question for web search and information gathering",
  "expert":     "sub-question for deep domain knowledge and synthesis",
  "analyst":    "sub-question for quantitative data, numbers, and trends",
  "contrarian": "sub-question for risks, criticisms, and counterarguments",
  "citation":   "sub-question for verifying specific claims and finding sources"
}"""


def orchestrator_node(state: AgentState) -> dict:
    query = state["query"]
    rprint(f"[bold purple][Orchestrator][/bold purple] Decomposing query: [italic]{query}[/italic]")

    llm = get_llm(temperature=0.2)

    try:
        response = llm.invoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=f"User query: {query}"),
        ])

        # Parse the JSON response
        import json
        raw = response.content.strip()

        # Strip markdown code fences if the LLM added them
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip()

        sub_q = json.loads(raw)

        # Validate all 5 keys are present
        required = ["scout", "expert", "analyst", "contrarian", "citation"]
        for key in required:
            if key not in sub_q:
                raise ValueError(f"Missing key in LLM response: {key}")

        rprint(f"[purple]  Scout:      [/purple]{sub_q['scout']}")
        rprint(f"[purple]  Expert:     [/purple]{sub_q['expert']}")
        rprint(f"[purple]  Analyst:    [/purple]{sub_q['analyst']}")
        rprint(f"[purple]  Contrarian: [/purple]{sub_q['contrarian']}")
        rprint(f"[purple]  Citation:   [/purple]{sub_q['citation']}")

        sub_questions = [
            sub_q["scout"],
            sub_q["expert"],
            sub_q["analyst"],
            sub_q["contrarian"],
            sub_q["citation"],
        ]

    except Exception as e:
        # Fallback to sensible defaults if LLM fails or returns bad JSON
        rprint(f"[yellow][Orchestrator] LLM parse failed ({e}), using fallback questions[/yellow]")
        sub_questions = [
            f"Search for recent news and facts about {query}",
            f"What is the deep background and expert analysis of {query}?",
            f"What are the key numbers, trends, and data points for {query}?",
            f"What are the main risks, criticisms, and counterarguments for {query}?",
            f"What are the most cited sources and verifiable claims about {query}?",
        ]
        sub_q = {
            "scout":      sub_questions[0],
            "expert":     sub_questions[1],
            "analyst":    sub_questions[2],
            "contrarian": sub_questions[3],
            "citation":   sub_questions[4],
        }

    rprint(f"[bold purple][Orchestrator][/bold purple] Sub-questions ready for 5 agents")

    return {
        "sub_questions":    sub_questions,
        "agent_questions":  sub_q,          # keyed dict for agents to read their own question
        "status":           "orchestrator complete",
        "iteration_count":  0,
        "findings":         {},
        "confidence_scores":{},
        "critiques":        {},
        "agents_to_rerun":  [],
        "errors":           [],
    }
