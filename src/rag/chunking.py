
from src.rag.document_loader import load_documents

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def split_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):

    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")

    words = text.split()

    chunks = []
    start = 0

    while start < len(words):

        end = start + chunk_size
        chunk_words = words[start:end]

        chunk = " ".join(chunk_words).strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def create_chunks():

    documents = load_documents()

    all_chunks = []

    for document in documents:

        chunks = split_text(document["content"])

        for index, chunk in enumerate(chunks):

            all_chunks.append({
                "chunk_id": f"{document['source']}_{index}",
                "source": document["source"],
                "content": chunk
            })

    return all_chunks


if __name__ == "__main__":

    chunks = create_chunks()

    print(f"Total chunks created: {len(chunks)}")

    for chunk in chunks[:3]:
        print("\nChunk ID:", chunk["chunk_id"])
        print("Source:", chunk["source"])
        print("Content:", chunk["content"][:200])
