import fitz
from pathlib import Path
from typing import List, Dict, Any


def load_pdf(file_path: str) -> List[Dict[str, Any]]:
    """
    Load a PDF file and extract text page by page.
    Returns a list of page dicts with text + metadata.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Not a PDF file: {file_path}")

    doc = fitz.open(str(path))
    pages = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text().strip()

        if not text:
            continue

        pages.append({
            "text": text,
            "metadata": {
                "source": str(path),
                "filename": path.name,
                "page_number": page_num + 1,
                "total_pages": len(doc),
                "file_type": "pdf",
            }
        })

    doc.close()
    print(f"Loaded {len(pages)} pages from {path.name}")
    return pages