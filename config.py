import os
from dotenv import load_dotenv
load_dotenv()

LLM_PROVIDER         = os.getenv("LLM_PROVIDER", "groq")
LLM_MODEL            = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
SEARCH_PROVIDER      = os.getenv("SEARCH_PROVIDER", "duckduckgo")
TAVILY_API_KEY       = os.getenv("TAVILY_API_KEY", "")
CHROMA_PERSIST_DIR   = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma")
FAISS_INDEX_DIR      = os.getenv("FAISS_INDEX_DIR", "./data/faiss")
EMBEDDING_MODEL      = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
MAX_SEARCH_ROUNDS    = int(os.getenv("MAX_SEARCH_ROUNDS", "5"))
MAX_REFLEXION_LOOPS  = int(os.getenv("MAX_REFLEXION_LOOPS", "3"))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "7.0"))
TOP_K_CHUNKS         = int(os.getenv("TOP_K_CHUNKS", "8"))

def get_llm(temperature: float = 0.3):
    if LLM_PROVIDER == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model=LLM_MODEL, temperature=temperature,
                        api_key=os.getenv("GROQ_API_KEY"))
    elif LLM_PROVIDER == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=LLM_MODEL, temperature=temperature,
                             api_key=os.getenv("ANTHROPIC_API_KEY"))
    else:
        raise ValueError(f"Unknown LLM_PROVIDER: {LLM_PROVIDER}")

def check_config():
    from rich.console import Console
    from rich.table import Table
    console = Console()
    table = Table(title="DeepDossier config")
    table.add_column("Setting"); table.add_column("Value"); table.add_column("Status")
    def row(n, v, ok):
        table.add_row(n, str(v), "[green]ok[/green]" if ok else "[red]missing[/red]")
    row("LLM provider", LLM_PROVIDER, True)
    row("LLM model", LLM_MODEL, True)
    row("Search", SEARCH_PROVIDER, True)
    key = os.getenv("GROQ_API_KEY","") if LLM_PROVIDER=="groq" else os.getenv("ANTHROPIC_API_KEY","")
    row("API key", key[:8]+"..." if key else "NOT SET", bool(key))
    console.print(table)
