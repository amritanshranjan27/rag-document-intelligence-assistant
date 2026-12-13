
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pdf_loader import load_multiple_pdfs


def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = []

    for doc in documents:

        text_chunks = splitter.split_text(doc["text"])

        for chunk in text_chunks:

            chunks.append({
                "text": chunk,
                "metadata": doc["metadata"]
            })

    return chunks


if __name__ == "__main__":

    documents = load_multiple_pdfs("data/uploaded_pdfs")

    chunks = split_documents(documents)

    print("Total pages:", len(documents))
    print("Total chunks:", len(chunks))

    for i, chunk in enumerate(chunks[:5]):

        print(f"\nCHUNK {i+1}")
        print("Metadata:", chunk["metadata"])
        print("Text:", chunk["text"][:200])

