
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=API_KEY)

EMBEDDING_MODEL = "gemini-embedding-001"


def generate_embedding(text):

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text
    )

    return response.embeddings[0].values


def generate_embeddings(texts):

    embeddings = []

    for text in texts:
        vector = generate_embedding(text)
        embeddings.append(vector)

    return embeddings


if __name__ == "__main__":

    sample_texts = [
        "Motor temperature is increasing.",
        "Bearing lubrication is important.",
        "Industrial machine maintenance."
    ]

    vectors = generate_embeddings(sample_texts)

    for index, vector in enumerate(vectors):

        print(f"\nText {index + 1}")
        print("Embedding dimensions:", len(vector))
        print("First 10 values:", vector[:10])
