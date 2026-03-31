import re

def url_fetch(url: str, max_chars: int = 8000) -> dict:
    try:
        import httpx
        from bs4 import BeautifulSoup
        r = httpx.get(url, headers={"User-Agent": "DeepDossier/1.0"}, timeout=10, follow_redirects=True)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        for t in soup(["script", "style", "nav", "footer", "header"]):
            t.decompose()
        title = soup.title.string.strip() if soup.title else url
        text  = re.sub(r"\s+", " ", soup.get_text(separator=" ", strip=True))[:max_chars]
        return {"url": url, "title": title, "text": text, "success": True, "error": ""}
    except Exception as e:
        return {"url": url, "title": "", "text": "", "success": False, "error": str(e)}

def extract_key_sentences(text: str, query: str, max_sentences: int = 10) -> list[str]:
    if not text.strip():
        return []
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 30]
    qw = set(query.lower().split())
    ranked = sorted(sentences, key=lambda s: len(qw & set(s.lower().split())), reverse=True)
    return ranked[:max_sentences]
