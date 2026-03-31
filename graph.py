from langgraph.graph import StateGraph, END
from state import AgentState
from config import MAX_REFLEXION_LOOPS
from agents import (orchestrator_node, scout_node, expert_node, analyst_node,
                    contrarian_node, citation_node, critic_node,
                    synthesizer_node, reporter_node)

def should_loop(state: AgentState) -> str:
    if state.get("agents_to_rerun") and state.get("iteration_count", 0) < MAX_REFLEXION_LOOPS:
        return "loop"
    return "continue"

def increment_iteration(state: AgentState) -> dict:
    return {"iteration_count": state.get("iteration_count", 0) + 1}

def build_graph():
    g = StateGraph(AgentState)
    g.add_node("orchestrator",  orchestrator_node)
    g.add_node("scout",         scout_node)
    g.add_node("expert",        expert_node)
    g.add_node("analyst",       analyst_node)
    g.add_node("contrarian",    contrarian_node)
    g.add_node("citation",      citation_node)
    g.add_node("critic",        critic_node)
    g.add_node("loop_counter",  increment_iteration)
    g.add_node("synthesizer",   synthesizer_node)
    g.add_node("reporter",      reporter_node)
    g.set_entry_point("orchestrator")
    g.add_edge("orchestrator", "scout")
    g.add_edge("scout",        "expert")
    g.add_edge("expert",       "analyst")
    g.add_edge("analyst",      "contrarian")
    g.add_edge("contrarian",   "citation")
    g.add_edge("citation",     "critic")
    g.add_conditional_edges("critic", should_loop, {"loop": "loop_counter", "continue": "synthesizer"})
    g.add_edge("loop_counter", "scout")
    g.add_edge("synthesizer",  "reporter")
    g.add_edge("reporter",     END)
    return g

def compile_graph():
    return build_graph().compile()
