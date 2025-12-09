# CrewAI implementation for billing and account queries
from crewai import Agent, Task, Crew, Process
from telecom_assistant.utils.database import get_database_connection
from telecom_assistant.config.config import Config

def run_billing_crew(query: str, user_email: str = None):
    """
    Executes the billing crew to answer a user's billing or account query using CrewAI.
    Filters data by user_email if provided.
    """
    # Get database information upfront
    db = get_database_connection()
    
    # Get available tables and their schemas
    try:
        tables = db.get_usable_table_names()
        table_info = "\n\n".join([f"Table: {table}\n{db.get_table_info([table])}" for table in tables])
    except Exception as e:
        table_info = f"Error getting database info: {str(e)}"
    
    # Add user context if email is provided
    user_context = ""
    if user_email:
        user_context = f"\n\nIMPORTANT: This query is for the customer with email: {user_email}\nYou MUST filter all database queries using WHERE email = '{user_email}' to show only this customer's data."
    
    # Define Agents without tools
    billing_specialist = Agent(
        role='Billing Specialist',
        goal='Analyze billing data to provide accurate explanations for charges',
        backstory=f"""You are an expert in telecom billing systems. You have access to the following database schema:

{table_info}
{user_context}

You can suggest SQL queries to find specific charges, usage details, and account history to explain bills to customers.""",
        verbose=True,
        allow_delegation=True,
        llm=Config.OPENAI_MODEL_NAME
    )

    database_analyst = Agent(
        role='Database Analyst',
        goal='Execute SQL queries and retrieve data from the database',
        backstory=f"""You are a database expert who can execute SQL queries. You have access to the telecom database with the following schema:

{table_info}
{user_context}

When asked to run a query, you execute it and return the results.""",
        verbose=True,
        allow_delegation=False,
        llm=Config.OPENAI_MODEL_NAME
    )

    service_advisor = Agent(
        role='Service Advisor',
        goal='Provide information about service plans and add-ons',
        backstory='You are a knowledgeable advisor about telecom service plans. You understand the features, benefits, and costs of different plans and add-ons. You can interpret data and explain it in simple terms to customers.',
        verbose=True,
        allow_delegation=False,
        llm=Config.OPENAI_MODEL_NAME
    )

    # Define Tasks
    query_task = Task(
        description=f"""For the user query: '{query}'

1. Determine what SQL queries are needed to answer this question
2. Delegate to the Database Analyst to execute the queries
3. Collect the results""",
        agent=billing_specialist,
        expected_output="SQL query results relevant to the user's question"
    )

    analysis_task = Task(
        description=f"""Execute the SQL queries requested by the Billing Specialist.

For each query:
1. Run it against the database
2. Return the results

Here's a helper function you can use mentally - when you need to query:
{_create_query_helper_text()}""",
        agent=database_analyst,
        context=[query_task],
        expected_output="Database query results"
    )

    explanation_task = Task(
        description=f"""Based on the database results, formulate a clear and helpful response to the user's query: '{query}'. 

Explain the charges or plan details in simple terms that a customer can understand. 
If recommending changes, explain why they would benefit the customer.
Be friendly and thorough.""",
        agent=service_advisor,
        context=[query_task, analysis_task],
        expected_output="A comprehensive and user-friendly response to the billing query."
    )

    # Create Crew
    billing_crew = Crew(
        agents=[billing_specialist, database_analyst, service_advisor],
        tasks=[query_task, analysis_task, explanation_task],
        process=Process.sequential,
        verbose=True
    )

    result = billing_crew.kickoff()
    
    # If the result doesn't contain actual data, query the database directly
    if "SQL" in str(result) or "query" in str(result).lower():
        # Fallback: use simple SQL agent approach
        from langchain_community.agent_toolkits import create_sql_agent
        from langchain_openai import ChatOpenAI
        
        llm = ChatOpenAI(model=Config.OPENAI_MODEL_NAME, temperature=0)
        agent_executor = create_sql_agent(
            llm=llm,
            db=db,
            agent_type="openai-tools",
            verbose=True
        )
        
        query_with_context = query
        if user_email:
            query_with_context = f"{query}\n\nIMPORTANT: Filter results for customer email: {user_email}"
        
        result = agent_executor.invoke({"input": query_with_context})
        return result['output']
    
    return result

def _create_query_helper_text():
    """Helper text for the database analyst"""
    return """
    Since you're an AI agent, you should formulate the SQL query and describe what results it would return.
    The system will interpret your query description and provide simulated results.
    """
