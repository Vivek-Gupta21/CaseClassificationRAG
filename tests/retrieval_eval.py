# import json

from collections import Counter
from typing import Dict, List

import pandas as pd
from dotenv import load_dotenv
from langfuse import get_client

from case_classification.embeddings import qdrant_embedding

# from case_classification.llm import get_class_label
from case_classification.retrieval import get_retriever, retrieve_and_rerank
from case_classification.utils.model import get_chat_model

load_dotenv()


def majority_category_accuracy(
    ground_truth_category: str,
    retrieved_categories: List[str],
) -> float:
    """
    Returns 1.0 if the majority retrieved category matches the ground truth
    category, otherwise 0.0.
    """
    if not retrieved_categories:
        return 0.0

    majority_category = Counter(retrieved_categories).most_common(1)[0][0]

    return float(majority_category == ground_truth_category)


def hit_rate_at_k(relevant_ids, retrieved_ids):
    return int(len(set(relevant_ids) & set(retrieved_ids)) > 0)


def recall_at_k(relevant_ids, retrieved_ids):
    relevant_ids = set(relevant_ids)
    retrieved_ids = set(retrieved_ids)
    return len(relevant_ids & retrieved_ids) / len(relevant_ids)


def reciprocal_rank(retrieved_ids: List[str], relevant_ids: set) -> float:
    """Reciprocal Rank: 1/rank of the first relevant document."""
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0  # No relevant doc found


def mean_reciprocal_rank(all_rr_scores: List[float]) -> float:
    """Average Reciprocal Rank across all queries."""
    return sum(all_rr_scores) / len(all_rr_scores) if all_rr_scores else 0.0


def run_evaluator(
    rr_scores: List[float],
    recall_scores: List[float],
    hr_scores: List[float],
    maj_cat_scores: List[float],
    top_k: int,
) -> Dict[str, float]:
    """
    Aggregates per-item scores into experiment-level (run-level) metrics.
    Called once after all items have been scored.
    """
    n = len(rr_scores)
    return {
        "MRR_avg": mean_reciprocal_rank(rr_scores),
        f"Recall@{top_k}_avg": sum(recall_scores) / n if n else 0.0,
        f"HitRate@{top_k}_avg": sum(hr_scores) / n if n else 0.0,
        "MajorityCategoryAccuracy_avg": sum(maj_cat_scores) / n if n else 0.0,
    }


TOP_K = 20

llm = get_chat_model()
dense_embeddings, sparse_embeddings = qdrant_embedding()

langfuse = get_client()
# Verify connection
if langfuse.auth_check():
    print("Langfuse client is authenticated and ready!")
else:
    print("Authentication failed. Please check your credentials and host.")


# Build category lookup from index
index_df = pd.read_csv("data/retrieval_index.csv")
doc_id_to_category = dict(zip(index_df["id"].astype(str), index_df["category"]))

eval_df = pd.read_csv("data/retrieval_eval.csv")

# Accumulate metrics
rr_scores, hr_scores, recall_scores, maj_cat_scores = [], [], [], []

retriever = get_retriever(TOP_K)

for _, row in eval_df.iterrows():

    query = row["query"]
    relevant_doc_ids = {x.strip() for x in row["relevant_doc_ids"].split(",")}
    ground_truth_category = row["ground_truth_category"]

    with langfuse.start_as_current_observation(
        as_type="span",
        name="retrieval-eval",
        input={"query": query, "ground_truth_category": ground_truth_category},
    ) as trace:

        with trace.start_as_current_observation(
            as_type="span", name="retrieval"
        ) as retrieval_span:

            retrieved_docs = retrieve_and_rerank(query)
            # response = get_class_label(query)
            # retrieved_docs = response["retrieved_context"]
            # predicted_category = response["predicted_label"]
            retrieved_doc_ids = [str(doc.metadata["id"]) for doc in retrieved_docs]
            retrieved_categories = [doc.metadata["category"] for doc in retrieved_docs]

            retrieval_span.update(
                output={
                    "retrieved_doc_ids": retrieved_doc_ids,
                    "retrieved_categories": retrieved_categories,
                }
            )

        rr = reciprocal_rank(retrieved_doc_ids, relevant_doc_ids)
        recall = recall_at_k(relevant_doc_ids, retrieved_doc_ids)
        hit_rate = hit_rate_at_k(relevant_doc_ids, retrieved_doc_ids)
        majority_acc = majority_category_accuracy(
            ground_truth_category, retrieved_categories
        )

        trace.score(name="MRR", value=rr)
        trace.score(name=f"Recall@{TOP_K}", value=recall)
        trace.score(name=f"HitRate@{TOP_K}", value=hit_rate)
        trace.score(name="MajorityCategoryAccuracy", value=majority_acc)

        # accumulate for run-level aggregation
        rr_scores.append(rr)
        recall_scores.append(recall)
        hr_scores.append(hit_rate)
        maj_cat_scores.append(majority_acc)


# --- run-level (experiment-level) evaluation ---
aggregate_metrics = run_evaluator(
    rr_scores, recall_scores, hr_scores, maj_cat_scores, top_k=TOP_K
)

with langfuse.start_as_current_observation(
    as_type="span",
    name="retrieval-eval-run-summary",
    input={"n_queries": len(eval_df), "top_k": TOP_K},
) as run_trace:
    run_trace.update(output=aggregate_metrics)
    for name, value in aggregate_metrics.items():
        run_trace.score(name=name, value=value)


print(f"MRR: {mean_reciprocal_rank(rr_scores):.4f}")
print(f"Avg Hit Rate: {sum(hr_scores)/len(hr_scores):.4f}")
print(f"Avg Recall@{TOP_K}: {sum(recall_scores)/len(recall_scores):.4f}")
print(f"Majority Category Accuracy: {sum(maj_cat_scores)/len(maj_cat_scores):.4f}")

langfuse.flush()


# use llm to generate a answer with the chunks
# answer = get_response_from_llm(question, chunks)

# with trace.start_as_current_observation(
#     name="generation",
#     input={"question": query, "contexts": result["retrieved_context"]},
#     output={"answer": result["predicted_label"]},
# ):
#     pass
