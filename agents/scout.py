import uuid
import json
from state import AgentState, MemoryChunk
from config import get_llm, MAX_SEARCH_ROUNDS
from tools.search import web_search
from tools.fetch import url_fetch, extract_key_sentences
from memory.router import MemoryRouter
from memory.store  import MemoryStore
from rich import print as rprint
from langchain_core.messages import HumanMessage, SystemMessage


SYSTEM_PROMPT = """You are Scout, a web research agent using the ReAct pattern.
You search the web and gather information to answer a research question.

At each step respond with ONLY a JSON object in one of these formats:

To search the web:
{"action": "search", "query": "your search query here"}

To fetch a URL (ONLY use URLs that appeared in actual search results, never invent URLs):
{"action": "fetch", "url": "https://real-url-from-search-results.com"}

To finish when you have enough information:
{"action": "done", "summary": "2-3 sentence summary of what you found", "key_points": ["point 1", "point 2", "point 3", "point 4", "point 5"]}

CRITICAL RULES:
- NEVER invent or guess URLs, only fetch URLs that appeared verbatim in search results
- After 2 searches you likely have enough, use done
- If fetch fails, do another search instead
- key_points must be 5 specific factual strings based on what you actually found
- Only output the JSON object, nothing else"""


def scout_node(state: AgentState) -> dict:
    query = state["query"]
    agent_q = state.get("agent_questions", {}).get(
        "scout", f"Search for latest information about {query}"
    )

    rprint(f"[bold green][Scout][/bold green] Starting ReAct loop")
    rprint(f"[green]  Question: [/green][italic]{agent_q}[/italic]")

    llm = get_llm(temperature=0.1)
    router = MemoryRouter()
    store  = MemoryStore()

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Research question: {agent_q}\n\nStart with a search."),
    ]

    new_chunks: list[MemoryChunk] = []
    final_sources  = []
    final_summary  = ""
    final_key_points = []
    available_urls = []
    round_num = 0

    while round_num < MAX_SEARCH_ROUNDS:
        round_num += 1
        rprint(f"[green]  Round {round_num}/{MAX_SEARCH_ROUNDS}[/green]", end=" ")

        try:
            response = llm.invoke(messages)
            raw = response.content.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            raw = raw.strip()
            action = json.loads(raw)
        except Exception as e:
            rprint(f"[yellow]parse error: {e}[/yellow]")
            break

        act_type = action.get("action", "done")

        if act_type == "search":
            search_query = action.get("query", query)
            rprint(f"[dim]searching: {search_query}[/dim]")
            results = web_search(search_query, max_results=5)

            for r in results:
                if r.get("url"):
                    available_urls.append(r["url"])
                    final_sources.append(r["url"])

            for i, r in enumerate(results):
                if r.get("snippet") and r.get("url"):
                    chunk: MemoryChunk = {
                        "chunk_id":        str(uuid.uuid4()),
                        "doc_id":          r["url"],
                        "local_pos":       i,
                        "text":            f"{r['title']}: {r['snippet']}",
                        "source_url":      r["url"],
                        "source_title":    r["title"],
                        "agent":           "scout",
                        "relevance_score": 0.0,
                    }
                    new_chunks.append(chunk)

            results_text = "\n\n".join([
                f"[{i+1}] Title: {r['title']}\nURL: {r['url']}\nSnippet: {r['snippet']}"
                for i, r in enumerate(results)
            ])
            available_text = "\n".join(f"  - {u}" for u in available_urls[-10:])
            messages.append(response)
            messages.append(HumanMessage(
                content=(
                    f"Search results:\n\n{results_text}\n\n"
                    f"Available URLs you may fetch (only these):\n{available_text}\n\n"
                    f"What next? {MAX_SEARCH_ROUNDS - round_num} rounds left."
                )
            ))

        elif act_type == "fetch":
            url = action.get("url", "")
            if url not in available_urls:
                rprint(f"[yellow]  Rejected hallucinated URL[/yellow]")
                messages.append(response)
                messages.append(HumanMessage(
                    content=(
                        f"That URL was not in search results. Only use:\n"
                        + "\n".join(f"  - {u}" for u in available_urls)
                        + "\n\nTry a different action."
                    )
                ))
                continue

            rprint(f"[dim]fetching: {url[:70]}[/dim]")
            page = url_fetch(url)

            if page["success"]:
                sentences = extract_key_sentences(page["text"], agent_q, max_sentences=8)
                for i, sentence in enumerate(sentences):
                    chunk: MemoryChunk = {
                        "chunk_id":        str(uuid.uuid4()),
                        "doc_id":          url,
                        "local_pos":       i,
                        "text":            sentence,
                        "source_url":      url,
                        "source_title":    page["title"],
                        "agent":           "scout",
                        "relevance_score": 0.0,
                    }
                    new_chunks.append(chunk)
                page_text = " ".join(sentences)
                messages.append(response)
                messages.append(HumanMessage(
                    content=(
                        f"Page content from {url}:\n\n{page_text[:2000]}\n\n"
                        f"What next? {MAX_SEARCH_ROUNDS - round_num} rounds left."
                    )
                ))
            else:
                rprint(f"[yellow]  Fetch failed: {page['error'][:60]}[/yellow]")
                messages.append(response)
                messages.append(HumanMessage(
                    content="Fetch failed. Do another search or use done."
                ))

        elif act_type == "done":
            final_summary    = action.get("summary", "")
            final_key_points = action.get("key_points", [])
            rprint(f"[green]  Done — {len(new_chunks)} chunks[/green]")
            break

        else:
            rprint(f"[yellow]  Unknown action: {act_type}[/yellow]")
            break

    # Fallback
    if not final_summary:
        final_summary = f"Scout gathered {len(new_chunks)} chunks about: {agent_q}"
    if not final_key_points:
        all_text  = " ".join(c["text"] for c in new_chunks[:10])
        sentences = extract_key_sentences(all_text, agent_q, max_sentences=5)
        final_key_points = sentences or ["Research complete."]

    final_sources = list(dict.fromkeys(s for s in final_sources if s))

    # MSA: ingest all chunks into two-tier memory
    if new_chunks:
        rprint(f"[green]  Ingesting {len(new_chunks)} chunks into MSA memory...[/green]")
        chunk_ids = [c["chunk_id"] for c in new_chunks]
        texts     = [c["text"]     for c in new_chunks]
        router.add_batch(chunk_ids, texts)     # FAISS routing keys
        store.add_batch(new_chunks)            # ChromaDB full content
        router.save()
        rprint(f"[green]  Memory: {len(router)} routing keys, {len(store)} content chunks[/green]")

    rprint(f"[bold green][Scout][/bold green] Complete — {len(new_chunks)} chunks, {len(final_sources)} sources")

    return {
        "findings": {
            **state.get("findings", {}),
            "scout": {
                "agent":      "scout",
                "summary":    final_summary,
                "key_points": final_key_points[:5],
                "sources":    final_sources[:8],
                "confidence": 0.0,
                "critique":   "",
            }
        },
        "memory_chunks": new_chunks,
        "status": "scout complete",
    }
