
import time
import csv

from vector_store import search_vector_store


# ==================================================
# 1. EVALUATION DATASET
# ==================================================

# Each question has a manually assigned relevant PDF.
# These labels should be checked against your actual PDFs.

TEST_CASES = [
    {
        "question": "What is machine learning?",
        "relevant_documents": [
            "01_Machine_Learning_Fundamentals.pdf"
        ]
    },
    {
        "question": "What is overfitting?",
        "relevant_documents": [
            "01_Machine_Learning_Fundamentals.pdf"
        ]
    },
    {
        "question": "Explain logistic regression.",
        "relevant_documents": [
            "02_Supervised_Learning_Algorithms.pdf"
        ]
    },
    {
        "question": "Explain supervised learning algorithms.",
        "relevant_documents": [
            "02_Supervised_Learning_Algorithms.pdf"
        ]
    },
    {
        "question": "What are precision and recall?",
        "relevant_documents": [
            "03_Model_Evaluation_and_Retrieval.pdf"
        ]
    },
    {
        "question": "How can retrieval quality be evaluated?",
        "relevant_documents": [
            "03_Model_Evaluation_and_Retrieval.pdf"
        ]
    }
]


# ==================================================
# 2. EVALUATION CONFIGURATION
# ==================================================

K = 3


# ==================================================
# 3. EVALUATION METRICS
# ==================================================

def calculate_precision_at_k(results, relevant_documents, k):

    retrieved = results[:k]

    if not retrieved:
        return 0.0

    relevant_count = sum(
        1 for result in retrieved
        if result["metadata"]["source"] in relevant_documents
    )

    return relevant_count / k


def calculate_recall_at_k(results, relevant_documents, k):

    retrieved = results[:k]

    retrieved_documents = {
        result["metadata"]["source"]
        for result in retrieved
    }

    relevant_retrieved = (
        retrieved_documents.intersection(relevant_documents)
    )

    return len(relevant_retrieved) / len(relevant_documents)


def calculate_mrr(results, relevant_documents, k):

    retrieved = results[:k]

    for rank, result in enumerate(retrieved, start=1):

        if result["metadata"]["source"] in relevant_documents:
            return 1 / rank

    return 0.0


# ==================================================
# 4. RUN EVALUATION
# ==================================================

def evaluate_retrieval():

    precision_scores = []
    recall_scores = []
    mrr_scores = []
    retrieval_times = []

    report_rows = []

    print("\n====================================")
    print("       RAG RETRIEVAL EVALUATION")
    print("====================================")

    for index, test in enumerate(TEST_CASES, start=1):

        question = test["question"]

        relevant_documents = set(
            test["relevant_documents"]
        )

        print(f"\nTest {index}: {question}")

        start_time = time.perf_counter()

        results = search_vector_store(
            question,
            top_k=K
        )

        retrieval_time = time.perf_counter() - start_time

        retrieval_times.append(retrieval_time)

        precision = calculate_precision_at_k(
            results,
            relevant_documents,
            K
        )

        recall = calculate_recall_at_k(
            results,
            relevant_documents,
            K
        )

        mrr = calculate_mrr(
            results,
            relevant_documents,
            K
        )

        precision_scores.append(precision)
        recall_scores.append(recall)
        mrr_scores.append(mrr)

        print(f"Precision@{K}: {precision:.4f}")
        print(f"Recall@{K}:    {recall:.4f}")
        print(f"MRR:           {mrr:.4f}")
        print(f"Search time:   {retrieval_time:.4f} seconds")

        print("Retrieved documents:")

        for rank, result in enumerate(results[:K], start=1):

            metadata = result["metadata"]

            source = metadata["source"]
            page = metadata["page"]

            score = result.get(
                "score",
                result.get("similarity", 0.0)
            )

            print(
                f"  {rank}. {source} | "
                f"Page {page} | Score: {score:.4f}"
            )

        report_rows.append({
            "question": question,
            "precision_at_k": precision,
            "recall_at_k": recall,
            "mrr": mrr,
            "retrieval_time_seconds": retrieval_time
        })

    # ==========================================
    # 5. CALCULATE AVERAGE METRICS
    # ==========================================

    total_tests = len(TEST_CASES)

    avg_precision = sum(precision_scores) / total_tests
    avg_recall = sum(recall_scores) / total_tests
    avg_mrr = sum(mrr_scores) / total_tests
    avg_time = sum(retrieval_times) / total_tests

    print("\n====================================")
    print("          FINAL RESULTS")
    print("====================================")

    print(f"Total test questions: {total_tests}")
    print(f"Precision@{K}:        {avg_precision:.4f}")
    print(f"Recall@{K}:           {avg_recall:.4f}")
    print(f"MRR:                  {avg_mrr:.4f}")
    print(f"Average search time:  {avg_time:.4f} seconds")

    # ==========================================
    # 6. SAVE RESULTS TO CSV
    # ==========================================

    with open(
        "retrieval_evaluation.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "question",
                "precision_at_k",
                "recall_at_k",
                "mrr",
                "retrieval_time_seconds"
            ]
        )

        writer.writeheader()
        writer.writerows(report_rows)

    print("\nResults saved to retrieval_evaluation.csv")


# ==================================================
# 7. EXECUTION
# ==================================================

if __name__ == "__main__":
    evaluate_retrieval()
