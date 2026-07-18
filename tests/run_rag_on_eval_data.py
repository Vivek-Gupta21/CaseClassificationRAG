from case_classification.llm import build_graph
from case_classification.utils.state import AgentState
import pandas as pd

eval_df = pd.read_csv("data/retrieval_eval.csv")
eval_df = eval_df[:5]
# Build the graph once (compiles the LangGraph state graph)
graph = build_graph()

# Prepare batch inputs
queries = eval_df["query"].tolist()
initial_states = [
    AgentState(
        query=query,
        messages=[],
        retrieved_context=[],
        predicted_label="",
        confidence=0.0,
        reasoning="",
        session_id="",
    )
    for query in queries
]

# Run batch invoke - processes all queries in parallel
results = graph.batch(initial_states)
