# LangGraph orchestration
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from telecom_assistant.orchestration.state import AgentState
from telecom_assistant.agents.billing_agents import run_billing_crew
from telecom_assistant.agents.network_agents import run_network_troubleshooting
from telecom_assistant.agents.service_agents import run_service_recommendation
from telecom_assistant.agents.knowledge_agents import run_knowledge_retrieval
from telecom_assistant.config.config import Config

def classify_query(state: AgentState):
    """Classifies the user query into a specific category."""
    query = state["query"]
    llm = ChatOpenAI(model=Config.OPENAI_MODEL_NAME, temperature=0)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant that classifies telecom queries. "
                   "Classify the following query into one of these categories: "
                   "'billing', 'network', 'service', 'knowledge', 'other'. "
                   "Return ONLY the category name."),
        ("user", "{query}")
    ])
    
    chain = prompt | llm
    result = chain.invoke({"query": query})
    return {"classification": result.content.strip().lower()}

def billing_node(state: AgentState):
    """Handles billing and account queries using CrewAI."""
    query = state["query"]
    user_email = state.get("user_email")
    result = run_billing_crew(query, user_email)
    return {"final_response": str(result)}

def network_node(state: AgentState):
    """Handles network troubleshooting queries using AutoGen."""
    query = state["query"]
    result = run_network_troubleshooting(query)
    return {"final_response": str(result)}

def service_node(state: AgentState):
    """Handles service recommendation queries using LangChain."""
    query = state["query"]
    user_email = state.get("user_email")
    result = run_service_recommendation(query, user_email)
    return {"final_response": str(result)}

def knowledge_node(state: AgentState):
    """Handles technical documentation queries using LlamaIndex."""
    query = state["query"]
    result = run_knowledge_retrieval(query)
    return {"final_response": str(result)}

def formulate_response(state: AgentState):
    """Formats the final response."""
    # Check if final_response already exists (from specialized nodes)
    if state.get("final_response"):
        return {"final_response": state["final_response"]}
    
    # Handle "other" queries or unclassified queries with a general LLM response
    query = state["query"]
    llm = ChatOpenAI(model=Config.OPENAI_MODEL_NAME, temperature=0.7)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful telecom service assistant. Answer the user's question in a friendly and helpful manner. "
                   "If the question is not related to telecom services, politely acknowledge it and try to relate it back to telecom if possible."),
        ("user", "{query}")
    ])
    
    chain = prompt | llm
    result = chain.invoke({"query": query})
    
    return {"final_response": result.content}

def route_query(state: AgentState):
    """Routes the query based on classification."""
    classification = state["classification"]
    if classification == "billing":
        return "billing_node"
    elif classification == "network":
        return "network_node"
    elif classification == "service":
        return "service_node"
    elif classification == "knowledge":
        return "knowledge_node"
    # Placeholder for other routes
    return "formulate_response"

# Build the graph
workflow = StateGraph(AgentState)

workflow.add_node("classify_query", classify_query)
workflow.add_node("billing_node", billing_node)
workflow.add_node("network_node", network_node)
workflow.add_node("service_node", service_node)
workflow.add_node("knowledge_node", knowledge_node)
workflow.add_node("formulate_response", formulate_response)

workflow.set_entry_point("classify_query")

workflow.add_conditional_edges(
    "classify_query",
    route_query,
    {
        "billing_node": "billing_node",
        "network_node": "network_node",
        "service_node": "service_node",
        "knowledge_node": "knowledge_node",
        "formulate_response": "formulate_response"
    }
)

workflow.add_edge("billing_node", "formulate_response")
workflow.add_edge("network_node", "formulate_response")
workflow.add_edge("service_node", "formulate_response")
workflow.add_edge("knowledge_node", "formulate_response")
workflow.add_edge("formulate_response", END)

app = workflow.compile()
