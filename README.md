# RAG-Based Document Intelligence Assistant

A Retrieval-Augmented Generation (RAG) application that enables users to upload multiple PDF documents and ask natural-language questions. The system retrieves relevant information from the uploaded documents and generates context-aware answers using Google's Gemini LLM.

## Key Features

- **Multiple PDF Upload:** Upload and process multiple PDF documents.
- **PDF Text Extraction:** Extract text page by page while preserving document metadata.
- **Intelligent Chunking:** Split extracted text into smaller, overlapping chunks for effective retrieval.
- **Semantic Search:** Generate embeddings using Sentence Transformers and retrieve relevant chunks using FAISS.
- **Context-Aware Answers:** Use Gemini to generate answers grounded in retrieved document content.
- **Source References:** Display document filenames and page references for retrieved information.
- **Metadata Management:** Store document metadata and processing information in PostgreSQL.
- **Retrieval Evaluation:** Evaluate search performance using Precision@K, Recall@K, Mean Reciprocal Rank (MRR), and search time.
- **Interactive Interface:** Use Streamlit to interact with uploaded documents.

## System Architecture

```text
              PDF Documents
                    |
                    v
              PDF Extraction
                 (PyPDF)
                    |
                    v
              Text Chunking
        (Recursive Character Splitter)
                    |
                    v
             Embedding Generation
         (Sentence Transformers)
                    |
                    v
              FAISS Vector Store
                    |
             User's Question
                    |
                    v
             Query Embedding
                    |
                    v
              Semantic Search
                    |
                    v
          Top-K Relevant Chunks
                    |
                    v
          Context + User Question
                    |
                    v
              Gemini LLM
                    |
                    v
           Contextual Answer
                    |
                    v
         Answer with Source References
```

PostgreSQL separately maintains document metadata and processing information.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| PDF Processing | PyPDF |
| Text Chunking | LangChain Text Splitters |
| Embedding Model | Sentence Transformers |
| Vector Database | FAISS |
| Large Language Model | Google Gemini |
| Relational Database | PostgreSQL |
| Data Processing | NumPy, Pandas |

## Project Structure

```text
rag-document-assistant/
│
├── data/
│   └── uploaded_pdfs/
│
├── vector_db/
│
├── app.py
├── pdf_loader.py
├── text_splitter.py
├── vector_store.py
├── rag_pipeline.py
├── database.py
├── evaluate_retrieval.py
│
├── test_gemini.py
├── test_database.py
├── retrieval_evaluation.csv
├── requirements.txt
├── .env
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/amritanshranjan27/rag-document-intelligence-assistant.git

cd rag-document-intelligence-assistant
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv

source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key

DB_HOST=localhost
DB_NAME=rag_document_db
DB_USER=your_postgres_username
DB_PASSWORD=your_postgres_password
DB_PORT=5432
```

Replace the placeholder values with your own credentials.

### 5. Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal to access the application.

## Retrieval Evaluation

The retrieval pipeline was evaluated using six test questions and manually defined relevant document references.

| Metric | Result |
|---|---:|
| Precision@3 | 0.6667 |
| Recall@3 | 1.0000 |
| Mean Reciprocal Rank | 0.8889 |
| Average Search Time | 0.0355 seconds |

**Interpretation:**
- Recall@3 of 1.0 indicates that the relevant reference documents were retrieved within the top three results for the evaluation queries.
- Precision@3 of 0.6667 indicates that, on average, two out of the three retrieved results were relevant.
- MRR of 0.8889 reflects how highly relevant results appeared in the ranked retrieval results.
- Average search time measures the vector retrieval stage, not the complete LLM response time.

*Note: These are preliminary results from a small, manually curated evaluation set of six questions. They should not be interpreted as benchmark performance on a large dataset.*

## Future Improvements

- Implement hybrid search combining keyword and semantic retrieval.
- Add reranking to improve retrieval relevance.
- Introduce conversation memory for follow-up questions.
- Improve document processing for tables and scanned PDFs.
- Expand retrieval evaluation with a larger test dataset.
- Add document deletion and re-indexing functionality.

## Security

- API keys and database credentials are stored in environment variables.
- `.env` and `.venv/` are excluded from version control.
- Uploaded documents and local vector database files are not committed to the repository.

## Author

**Amritansh Ranjan**

B.Tech Mechanical Engineering, IIT Bhilai

GitHub: [amritanshranjan27](https://github.com/amritanshranjan27)

LinkedIn: [Amritansh Ranjan](https://www.linkedin.com/in/amritansh-ranjan-b6709b30b)
