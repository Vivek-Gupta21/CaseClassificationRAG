# import json
import asyncio
import pandas as pd
from dotenv import load_dotenv

# from sklearn.metrics import accuracy_score
from ragas.embeddings import LangchainEmbeddingsWrapper
from langfuse import get_client

# wrappers
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    Faithfulness,
    LLMContextPrecisionWithoutReference,
    ResponseRelevancy,
)
from ragas.metrics.base import MetricWithEmbeddings, MetricWithLLM
from ragas.run_config import RunConfig

from case_classification.embeddings import qdrant_embedding
from case_classification.llm import get_class_label
from case_classification.utils.model import get_chat_model
from ragas.dataset_schema import SingleTurnSample

load_dotenv()

# Initialize Langfuse CallbackHandler for Langchain (tracing)
# langfuse_handler = CallbackHandler()


TOP_K = 5

# metrics you chose
metrics = [
    Faithfulness(),
    ResponseRelevancy(),
    LLMContextPrecisionWithoutReference(),
]

llm = get_chat_model()
dense_embeddings, sparse_embeddings = qdrant_embedding()


# util function to init Ragas Metrics
def init_ragas_metrics(metrics, llm, embedding):
    for metric in metrics:
        if isinstance(metric, MetricWithLLM):
            metric.llm = llm
        if isinstance(metric, MetricWithEmbeddings):
            metric.embeddings = embedding
        run_config = RunConfig()
        metric.init(run_config)


init_ragas_metrics(
    metrics,
    llm=LangchainLLMWrapper(llm),
    embedding=LangchainEmbeddingsWrapper(dense_embeddings),
)


langfuse = get_client()
# Verify connection
if langfuse.auth_check():
    print("Langfuse client is authenticated and ready!")
else:
    print("Authentication failed. Please check your credentials and host.")


async def score_with_ragas(query, chunks, answer):
    scores = {}
    for m in metrics:
        sample = SingleTurnSample(
            user_input=query,
            retrieved_contexts=chunks,
            response=answer,
        )
        print(f"calculating {m.name}")
        scores[m.name] = await m.single_turn_ascore(sample)
    return scores


async def main():
    eval_df = pd.read_csv("data/retrieval_eval.csv")
    query = eval_df["query"].values[0]

    # for index, row in eval_df.iterrows():
    with langfuse.start_as_current_observation(as_type="span", name="rag") as trace:
        # Store trace_id for later use
        trace_id = trace.trace_id

        # retrieve the relevant chunks
        result = get_class_label(query)

        # pass it as span
        with trace.start_as_current_observation(
            name="retrieval",
            input={"question": query},
            output={"contexts": result["retrieved_context"]},
        ):
            pass
        # use llm to generate a answer with the chunks
        # answer = get_response_from_llm(question, chunks)

        with trace.start_as_current_observation(
            name="generation",
            input={"question": query, "contexts": result["retrieved_context"]},
            output={"answer": result["predicted_label"]},
        ):
            pass

        # compute scores for the question, context, answer tuple
        ragas_scores = await score_with_ragas(
            query, result["retrieved_context"], result["predicted_label"]
        )
        print("RAGAS Scores:", ragas_scores)

    # send the scores
    # Use the trace_id stored from the previous cell
    for m in metrics:
        langfuse.create_score(
            name=m.name, value=ragas_scores[m.name], trace_id=trace_id
        )


if __name__ == "__main__":
    asyncio.run(main())
