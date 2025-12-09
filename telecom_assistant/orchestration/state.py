# State management
from typing import TypedDict, List, Optional
from langchain_core.messages import BaseMessage

class AgentState(TypedDict):
    query: str
    user_email: Optional[str]  # Email of logged-in user
    classification: Optional[str]
    messages: List[BaseMessage]
    final_response: Optional[str]
