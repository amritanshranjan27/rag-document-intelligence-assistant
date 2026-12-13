
import os
import time

from dotenv import load_dotenv
from google import genai

from vector_store import search_vector_store


# ==================================================
# 1. CONFIGURATION
# ==================================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env")

client = genai.Client(api_key=API_KEY)

# IMPORTANT:
# Use the exact model name that worked in test_gemini.py
MODEL_NAME = "gemini-3.8-flash"

TOP_K = 2
MAX_OUTPUT_TOKENS = 400


# ==================================================
# 2. GEMINI STREAMING WITH RETRIES
# ==================================================

def generate_gemini_response(prompt):

    for attempt in range(3):

        try:
            answer_parts = []

            response_stream = client.models.generate_content_stream(
                model="gemini-3.8-flash",
                contents=prompt,
                config={
                    "temperature": 0.2,
                    "max_output_tokens": MAX_OUTPUT_TOKENS
                }
            )

            for chunk in response_stream:

                if chunk.text:
                    answer_parts.append(chunk.text)

            answer = "".join(answer_parts)

            if not answer.strip():
                raise RuntimeError("Gemini returned an empty response.")

            return answer

        except Exception as e:

            error_message = str(e)

            temporary_error = any(
                code in error_message
                for code in ["503", "429", "500", "504"]
            )

            if temporary_error and attempt < 2:

                wait_time = 2 ** (attempt + 1)

                print(
                    f"Gemini temporarily unavailable. "
                    f"Retrying in {wait_time} seconds..."
                )

                time.sleep(wait_time)

            else:
                raise


# ==================================================
# 3. MAIN RAG PIPELINE
# ==================================================

def generate_answer(question, top_k=TOP_K):

    total_start = time.time()

    # ----------------------------------------------
    # STEP 1: RETRIEVE RELEVANT CHUNKS
    # ----------------------------------------------

    print("\nSearching FAISS vector database...")

    retrieval_start = time.time()

    results = search_vector_store(
        question,
        top_k=top_k
    )

    retrieval_time = round(
        time.time() - retrieval_start, 2
    )

    print(f"Retrieval time: {retrieval_time} seconds")

    if not results:

        return {
            "answer": "No relevant information was found in the uploaded PDFs.",
            "sources": [],
            "retrieval_time": retrieval_time,
            "gemini_time": 0,
            "total_time": round(time.time() - total_start, 2)
        }

    # ----------------------------------------------
    # STEP 2: BUILD CONTEXT AND SOURCES
    # ----------------------------------------------

    context_parts = []
    sources = []

    for result in results:

        metadata = result["metadata"]

        score = result.get(
            "score",
            result.get("similarity", 0.0)
        )

        document_name = metadata["source"]
        page_number = metadata["page"]
        chunk_text = result["text"]

        context_parts.append(
            f"""
Document: {document_name}
Page: {page_number}
Content: {chunk_text}
"""
        )

        sources.append({
            "document": document_name,
            "page": page_number,
            "score": round(float(score), 4)
        })

    context = "\n\n".join(context_parts)

    # ----------------------------------------------
    # STEP 3: CREATE CONCISE PROMPT
    # ----------------------------------------------

    prompt = f"""
You are an intelligent PDF question-answering assistant.

Answer the question using ONLY the provided document context.

Instructions:
1. Give an accurate and concise answer.
2. Explain technical concepts in simple language.
3. Do not invent information.
4. If information is unavailable, say so.
5. Use examples only when supported by the context.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    # ----------------------------------------------
    # STEP 4: GENERATE ANSWER USING GEMINI
    # ----------------------------------------------

    print("Generating answer using Gemini...")

    gemini_start = time.time()

    answer = generate_gemini_response(prompt)

    gemini_time = round(
        time.time() - gemini_start, 2
    )

    total_time = round(
        time.time() - total_start, 2
    )

    print(f"Gemini time: {gemini_time} seconds")
    print(f"Total time: {total_time} seconds")

    # ----------------------------------------------
    # STEP 5: RETURN ANSWER AND SOURCES
    # ----------------------------------------------

    return {
        "answer": answer,
        "sources": sources,
        "retrieval_time": retrieval_time,
        "gemini_time": gemini_time,
        "total_time": total_time
    }


# ==================================================
# 4. TERMINAL TESTING
# ==================================================

if __name__ == "__main__":

    print("\n===== RAG DOCUMENT ASSISTANT =====")

    while True:

        question = input(
            "\nAsk a question (or type exit): "
        )

        if question.lower() == "exit":
            break

        try:

            output = generate_answer(question)

            print("\n===== GENERATED ANSWER =====")
            print(output["answer"])

            print("\n===== SOURCE DOCUMENTS =====")

            for source in output["sources"]:

                print(
                    f"Document: {source['document']} | "
                    f"Page: {source['page']} | "
                    f"Similarity: {source['score']}"
                )

            print("\n===== PERFORMANCE =====")

            print(
                "Retrieval:",
                output["retrieval_time"],
                "seconds"
            )

            print(
                "Gemini:",
                output["gemini_time"],
                "seconds"
            )

            print(
                "Total:",
                output["total_time"],
                "seconds"
            )

        except Exception as e:

            print("\nError:", str(e))
