
from pathlib import Path
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]

MANUALS_DIR = ROOT / "knowledge_base" / "maintenance_manuals"


def load_markdown(file_path):
    return file_path.read_text(encoding="utf-8")


def load_pdf(file_path):
    reader = PdfReader(str(file_path))

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            pages.append(
                f"\n[Page {page_number}]\n{text}"
            )

    return "\n".join(pages)


def load_documents():
    if not MANUALS_DIR.exists():
        raise FileNotFoundError(
            f"Manual directory not found: {MANUALS_DIR}"
        )

    documents = []

    for file_path in MANUALS_DIR.iterdir():

        if file_path.suffix.lower() == ".md":
            content = load_markdown(file_path)

        elif file_path.suffix.lower() == ".pdf":
            content = load_pdf(file_path)

        else:
            continue

        if content.strip():
            documents.append({
                "source": file_path.name,
                "content": content
            })

    if not documents:
        raise ValueError("No readable maintenance manuals found.")

    return documents


if __name__ == "__main__":
    docs = load_documents()

    print(f"Documents loaded: {len(docs)}")

    for doc in docs:
        print(f"\nSource: {doc['source']}")
        print(f"Characters: {len(doc['content'])}")
