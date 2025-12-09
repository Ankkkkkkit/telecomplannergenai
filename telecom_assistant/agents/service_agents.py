# LangChain implementation for service recommendations
from langchain_community.agent_toolkits import create_sql_agent
from langchain_openai import ChatOpenAI
from telecom_assistant.utils.database import get_database_connection
from telecom_assistant.config.config import Config

def run_service_recommendation(query: str, user_email: str = None):
    """
    Executes the service recommendation process using a LangChain SQL agent.
    Filters by user_email if provided.
    """
    llm = ChatOpenAI(model=Config.OPENAI_MODEL_NAME, temperature=0)
    db = get_database_connection()
    
    # Create SQL agent
    agent_executor = create_sql_agent(
        llm=llm,
        db=db,
        agent_type="openai-tools",
        verbose=True
    )
    
    # Build query with user context
    user_context = ""
    if user_email:
        user_context = f"\n\nIMPORTANT: This query is for the customer with email: {user_email}. Filter all queries using WHERE email = '{user_email}' to show only this customer's data and current plan."
    
    # Execute the query
    result = agent_executor.invoke({
        "input": f"Answer the following query about telecom service plans: {query}{user_context}"
    })
    
    return result['output']
