import requests
from bs4 import BeautifulSoup
from typing import List, Dict, Any
from urllib.parse import urlparse


def load_url(url: str) -> List[Dict[str, Any]]:
    """
    Scrape a webpage and extract clean text content.
    Returns a list with a single page dict + metadata.
    """
    headers = {"User-Agent": "Mozilla/5.0 (compatible; RAGBot/1.0)"}

    response = requests.get(url, headers=headers, timeout=15)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    # Remove noise tags
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()

    # Extract title
    title = soup.title.string.strip() if soup.title else urlparse(url).netloc

    # Extract main text
    text = soup.get_text(separator="\n")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    clean_text = "\n".join(lines)

    if not clean_text:
        raise ValueError(f"No text content found at: {url}")

    print(f"Loaded URL: {title} ({len(clean_text)} chars)")

    return [{
        "text": clean_text,
        "metadata": {
            "source": url,
            "filename": title,
            "page_number": 1,
            "total_pages": 1,
            "file_type": "web",
        }
    }]