from pathlib import Path
from typing import List, Any
from langchain_community.document_loaders import PyPDFLoader


def load_research_papers(pdf_dir: str = "pdfs") -> List[Any]:
    pdf_path = Path(pdf_dir).resolve()
    print(f"[DATA_LOADER] Looking for PDFs in: {pdf_path}")

    documents = []
    pdf_files = sorted(pdf_path.glob("**/*.pdf"))
    print(f"[DATA_LOADER] Found {len(pdf_files)} PDF files")

    for pdf_file in pdf_files:
        try:
            loader = PyPDFLoader(str(pdf_file))
            loaded_pages = loader.load()
            for page in loaded_pages:
                page.metadata["paper_title"] = pdf_file.stem
            documents.extend(loaded_pages)
            print(f"[DATA_LOADER]   Loaded {len(loaded_pages)} pages from {pdf_file.name}")
        except Exception as e:
            print(f"[DATA_LOADER]   ERROR loading {pdf_file.name}: {e}")

    print(f"[DATA_LOADER] Total documents loaded: {len(documents)}")
    return documents


if __name__ == "__main__":
    docs = load_research_papers("pdfs")
    if docs:
        print(f"\nExample document metadata: {docs[0].metadata}")
        print(f"Example text (first 200 chars): {docs[0].page_content[:200]}")
