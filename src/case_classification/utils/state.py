from typing import List

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from typing_extensions import Annotated, TypedDict


class PredictionState(BaseModel):
    """Pydantic model for storing prediction label with explaination."""

    prediction_label: str = Field(
        default="", description="Predicted Class Label based on retrieved context"
    )
    explaination: str = Field(
        default="", description="Explaination for selecting the above class label"
    )


class GroundedEvaluationState(BaseModel):

    grounded: bool = Field(
        default_factory=False,
        description="True if the response is grounded, False otherwise",
    )
    score: float = Field(
        default_factory=0.0,
        description="Assign a score from 0 to 1 based on grounded-ness of the prediction and explaination",
    )
    reason: str = Field(default="", description="Reason for the groundedness score.")


class AgentState(TypedDict):
    """State for the case classification agent with memory support."""

    query: str
    messages: Annotated[List[BaseMessage], add_messages]
    retrieved_context: List[Document]
    prediction: PredictionState
    session_id: str
