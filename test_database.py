from database import create_tables, add_document, get_all_documents

create_tables()

add_document(
    "test.pdf",
    "data/uploaded_pdfs/test.pdf",
    2,
    5
)

documents = get_all_documents()

for document in documents:
    print(dict(document))