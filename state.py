from typing import TypedDict, Annotated
from operator import add

class MemoryChunk(TypedDict):
    chunk_id: str
    doc_id: str
    local_pos: int
    text: str
    source_url: str
    source_title: str
    agent: str
    relevance_score: float

class AgentFinding(TypedDict):
    agent: str
    summary: str
    key_points: list[str]
    sources: list[str]
    confidence: float
    critique: str

class AgentState(TypedDict):
    query: str
    sub_questions: list[str]
    agent_questions: dict[str, str]
    memory_chunks: Annotated[list[MemoryChunk], add]
    findings: dict[str, AgentFinding]
    confidence_scores: dict[str, float]
    critiques: dict[str, str]
    agents_to_rerun: list[str]
    iteration_count: int
    synthesis: str
    report: str
    report_sections: dict[str, str]
    status: str
    errors: Annotated[list[str], add]
