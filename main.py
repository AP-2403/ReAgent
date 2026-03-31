import sys, os
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from config import check_config
from graph import compile_graph

console = Console()

def run(query: str):
    console.print(Panel(f"[bold]Query:[/bold] {query}", title="[bold purple]DeepDossier[/bold purple]"))
    app = compile_graph()
    console.print("[green]Graph compiled[/green]\n")
    initial = {
        "query": query,
        "sub_questions": [],
        "agent_questions": {},
        "memory_chunks": [],
        "findings": {},
        "confidence_scores": {},
        "critiques": {},
        "agents_to_rerun": [],
        "iteration_count": 0,
        "synthesis": "",
        "report": "",
        "report_sections": {},
        "status": "starting",
        "errors": [],
    }
    final = app.invoke(initial)
    console.print(f"\n[bold green]Done![/bold green] Agents: {list(final['findings'].keys())}")
    console.print(Panel(Markdown(final["report"]), title="Report", border_style="green"))
    os.makedirs("./output", exist_ok=True)
    path = f"./output/{query[:40].replace(' ','_')}.md"
    open(path, "w", encoding="utf-8").write(final["report"])
    console.print(f"[dim]Saved to {path}[/dim]")

if __name__ == "__main__":
    check_config()
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "OpenAI competitive landscape 2025"
    run(query)
