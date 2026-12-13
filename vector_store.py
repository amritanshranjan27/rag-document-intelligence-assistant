
from sentence_transformers import SentenceTransformer
import faiss
import pickle
import os  

from pdf_loader import load_multiple_pdfs
from text_splitter import split_documents


# Load the embedding model
print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")


def create_vector_store(chunks):

    # Extract text from chunks
    texts = [chunk["text"] for chunk in chunks]

    # Convert text into embeddings
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    embeddings = embeddings.astype("float32")

    # Create FAISS index
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    # Store embeddings
    index.add(embeddings)

    # Create directory
    os.makedirs("vector_db", exist_ok=True)

    # Save FAISS index
    faiss.write_index(
        index,
        "vector_db/index.faiss"
    )

    # Save corresponding text and metadata
    with open("vector_db/chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)

    print("Vector database created successfully!")
    print("Total vectors:", index.ntotal)
    print("Embedding dimensions:", dimension)


def search_vector_store(query, top_k=3):

    # Load FAISS index
    index = faiss.read_index("vector_db/index.faiss")

    # Load original chunks
    with open("vector_db/chunks.pkl", "rb") as f:
        chunks = pickle.load(f)

    # Convert question into embedding
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    # Search similar vectors
    k = min(top_k, index.ntotal)

    scores, indices = index.search(query_embedding, k)

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        results.append({
            "text": chunks[idx]["text"],
            "metadata": chunks[idx]["metadata"],
            "score": float(score)
        })

    return results


if __name__ == "__main__":

    print("Loading PDFs...")

    documents = load_multiple_pdfs("data/uploaded_pdfs")

    print("Splitting documents...")

    chunks = split_documents(documents)

    print("Creating vector database...")

    create_vector_store(chunks)

    print("\nTesting semantic search...")

    query = "What is logistic regression?"

    results = search_vector_store(query, top_k=3)

    for i, result in enumerate(results):

        print(f"\nResult {i+1}")
        print("Similarity:", round(result["score"], 4))
        print("Source:", result["metadata"])
        print("Content:", result["text"][:300])
