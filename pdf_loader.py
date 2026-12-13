
from pathlib import Path
from pypdf import PdfReader


def load_pdf(file_path):

    reader = PdfReader(file_path)

    documents = []

    for page_number, page in enumerate(reader.pages):

        text = page.extract_text()

        if text and text.strip():

            document = {
                "text": text,
                "metadata": {
                    "source": Path(file_path).name,
                    "page": page_number + 1
                }
            }

            documents.append(document)

    return documents


def load_multiple_pdfs(folder_path):

    all_documents = []

    pdf_files = list(Path(folder_path).glob("*.pdf"))

    for pdf_file in pdf_files:

        documents = load_pdf(pdf_file)

        all_documents.extend(documents)

    return all_documents


if __name__ == "__main__":

    docs = load_multiple_pdfs("data/uploaded_pdfs")

    print("Total pages extracted:", len(docs))

    for doc in docs[:3]:

        print("\nMetadata:", doc["metadata"])
        print("Text:", doc["text"][:300])

