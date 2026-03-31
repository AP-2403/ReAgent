from config import SEARCH_PROVIDER, TAVILY_API_KEY

def web_search(query: str, max_results: int = 5) -> list[dict]:
    if SEARCH_PROVIDER == "tavily":
        return _tavily(query, max_results)
    return _ddg(query, max_results)

def _ddg(query, max_results):
    try:
        from ddgs import DDGS
        with DDGS() as d:
            return [
                {
                    "title":   r.get("title", ""),
                    "url":     r.get("href", ""),
                    "snippet": r.get("body", ""),
                }
                for r in d.text(query, max_results=max_results)
            ]
    except Exception as e:
        return [{"title": "Search failed", "url": "", "snippet": str(e)}]

def _tavily(query, max_results):
    try:
        from tavily import TavilyClient
        r = TavilyClient(api_key=TAVILY_API_KEY).search(query, max_results=max_results)
        return [
            {
                "title":   x.get("title", ""),
                "url":     x.get("url", ""),
                "snippet": x.get("content", ""),
            }
            for x in r.get("results", [])
        ]
    except Exception:
        return _ddg(query, max_results)
