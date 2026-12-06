
from pathlib import Path
from importlib import import_module

from src.rag.chunking import create_chunks
from src.rag.embeddings import generate_embeddings

ROOT = Path(__file__).resolve().parents[2]

VECTOR_STORE_DIR = ROOT / "vector_store"
COLLECTION_NAME = "maintenance_manuals"

VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)


def get_chroma_client():
    try:
        chromadb = import_module("chromadb")
    except ModuleNotFoundError as exc:
        if exc.name != "chromadb":
            raise
        raise ImportError(
            "chromadb is not installed in the active Python environment. "
            "Install it with: python -m pip install chromadb"
        ) from exc

    return chromadb.PersistentClient(
        path=str(VECTOR_STORE_DIR)
    )


def build_vector_store():

    print("Loading document chunks...")

    chunks = create_chunks()

    if not chunks:
        raise ValueError("No document chunks available.")

    texts = [chunk["content"] for chunk in chunks]

    print(f"Generating embeddings for {len(texts)} chunks...")

    embeddings = generate_embeddings(texts)

    client = get_chroma_client()

    # Rebuild this project collection to avoid retaining
    # outdated chunks when source documents are changed.
    try:
        print("1")
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        print("2")
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )


    print("\n--- Embedding validation ---")

    print("Number of chunks:", len(chunks))
    print("Number of embeddings:", len(embeddings))

    for index, embedding in enumerate(embeddings):
        print(
            f"Embedding {index + 1}: "
            f"type={type(embedding)}, "
            f"dimensions={len(embedding)}, "
            f"first_values={embedding[:3]}"
        )

        if not all(
            isinstance(value, (int, float))
            for value in embedding
        ):
            raise ValueError("Embedding contains non-numeric values.")

        if not all(
            __import__("math").isfinite(value)
            for value in embedding
        ):
            raise ValueError("Embedding contains NaN or infinity.")

    print("Embedding validation passed!")


    print("Starting document insertion...")

    collection.add(
        ids=[chunk["chunk_id"] for chunk in chunks],
        documents=texts,
        embeddings=embeddings,
        metadatas=[
            {"source": chunk["source"]}
            for chunk in chunks
        ]
    )

    print("Document insertion completed!")

    print("Checking collection count...")

    stored_count = collection.count()
    
    print("\nVector database created successfully!")
    print("Stored chunks:", collection.count())
    print("Database location:", VECTOR_STORE_DIR)

    return collection


def get_collection():

    client = get_chroma_client()

    return client.get_collection(
        name=COLLECTION_NAME
    )


if __name__ == "__main__":
    build_vector_store()
