# Generate Class labels from model based on provided context
import json

from langchain.agents import create_agent
from langfuse import observe, propagate_attributes, get_client
from langfuse.langchain import CallbackHandler
from langgraph.graph import END, START, StateGraph

from case_classification.retrieval.retrieve import retrieve_and_rerank
from case_classification.utils.model import get_chat_model
from case_classification.utils.state import (
    AgentState,
    PredictionState,
    GroundedEvaluationState,
)


def retrieve_context_node(state: AgentState) -> dict:
    """Retrieve similar cases using hybrid search + reranking and store them in state."""

    docs = retrieve_and_rerank(query=state["query"], top_k=5)
    return {"retrieved_context": docs}


def rag_agent_node(state: AgentState) -> dict:
    """Agent node that uses retrieved context from state to classify the case."""

    retrieved_docs = state.get("retrieved_context", [])
    context_text = (
        "\n\n".join(
            [
                f"Case {i+1}:\nContent: {doc.page_content}\nCategory: {doc.metadata['category']}"
                for i, doc in enumerate(retrieved_docs)
            ]
        )
        if retrieved_docs
        else "No relevant cases found."
    )

    system_prompt = f"""You are an expert case classification chatbot assistant. You are given a query and have already retrieved similar historical cases from the knowledge base using RAG.
The retrieved context contains case descriptions and category of the documents.

Your task is to determine the most appropriate category label and provide explanation for your classification for the user query by using content and category relationships. 

User Query:
{state['query']}

Instructions:
- Analyze the retrieved cases provided in the context below.
- Determine the most appropriate class label based on the retrieved cases.
- Return the predicted class label and the explanation.
- If the retrieved cases are conflicting, choose the label supported by the strongest evidence.
- Do not invent new class labels.

OUTPUT : predicted category and explanation, why is this label selected?

Retrieved Context:
{context_text}
"""

    llm = get_chat_model()
    agent = create_agent(model=llm, response_format=PredictionState)
    response = agent.invoke(
        {"messages": [{"role": "system", "content": system_prompt}]}
    )
    last_message = response["messages"][-1].content
    response["prediction"] = PredictionState.model_validate(json.loads(last_message))
    return response


def build_graph():
    # Build the LangGraph state graph
    graph_builder = StateGraph(AgentState)

    # Build the graph with proper flow
    graph_builder.add_node("retrieve_context", retrieve_context_node)
    graph_builder.add_node("rag_agent", rag_agent_node)

    graph_builder.add_edge(START, "retrieve_context")
    graph_builder.add_edge("retrieve_context", "rag_agent")
    graph_builder.add_edge("rag_agent", END)

    graph = graph_builder.compile()

    return graph


def judge_llm_node(state: AgentState):

    judge_llm = get_chat_model()
    retrieved_docs = state.get("retrieved_context", [])
    context_text = (
        "\n\n".join(
            [
                f"Case {i+1}:\nContent: {doc.page_content}\nCategory: {doc.metadata['category']}"
                for i, doc in enumerate(retrieved_docs)
            ]
        )
        if retrieved_docs
        else "No relevant cases found."
    )

    judge_llm_prompt = """You are evaluating a RAG-based classification system. 
You are given the following information, determine whether the predicted category is fully supported by the retrieved cases.

User Query:
{query}

Retrieved Cases:
{context_text}

Predicted Category:
{prediction}

Instructions:
- Analyze the retrieved cases provided in the context below.
- Check if the predicted category is grounded in retrieved cases.
- Generate a score for groundedness between 0 to 1. 0 indicates no groundedness and 1 indicates full groundedness.
- Provide a reason for your scoring.

OUTPUT :  Grounded(True or False), Score(float between 0 and 1), Reason(str)
"""

    judge_llm_prompt = judge_llm_prompt.format(
        query=state["query"],
        context_text=context_text,
        prediction=state["prediction"].prediction_label,
    )

    judge_agent = create_agent(model=judge_llm, response_format=GroundedEvaluationState)
    messages = [{"role": "system", "content": judge_llm_prompt}]
    result = judge_agent.invoke({"messages": messages})

    return result


@observe(name="case-classification")
def get_class_label(query: str, session_id: str = "") -> dict:
    """Run the agent with the given query and return the classification result.

    Uses state to store chat history (with memory) and retrieved context.

    Args:
        query: The user's query to classify.
        session_id: Optional session identifier for tracking conversations.

    Returns:
        A dictionary containing the predicted label, reasoning, and full state.
    """
    langfuse = get_client()
    handler = CallbackHandler()
    with propagate_attributes(
        trace_name="CaseClassification",
        user_id="vivek",
        session_id=session_id,
        tags=["langgraph", "rag"],
    ):
        initial_state = AgentState(
            query=query,
            messages=[],
            retrieved_context=[],
            session_id=session_id,
        )

        graph = build_graph()
        response = graph.invoke(
            initial_state,
            config={
                "callbacks": [handler],
            },
        )

        # Get Groundedness Score
        llm_judge_result = judge_llm_node(response)
        judge_score = llm_judge_result["structured_response"]

        grounded, score, reason = (
            judge_score.grounded,
            judge_score.score,
            judge_score.reason,
        )

        langfuse.score_current_trace(
            name="groundedness",
            value=float(score),
            data_type="NUMERIC",
            comment=reason,
        )

        # Boolean "grounded" flag as a separate score
        langfuse.score_current_trace(
            name="is_grounded",
            value=1 if grounded else 0,
            data_type="BOOLEAN",
        )

        return response
