# Database utilities
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits.sql.toolkit import SQLDatabaseToolkit
from langchain_openai import ChatOpenAI
from telecom_assistant.config.config import Config

def get_database_connection():
    """Establishes a connection to the SQLite database."""
    return SQLDatabase.from_uri(f"sqlite:///{Config.DATABASE_PATH}")

def get_database_tools():
    """Creates tools for interacting with the database."""
    db = get_database_connection()
    llm = ChatOpenAI(model=Config.OPENAI_MODEL_NAME, temperature=0)
    toolkit = SQLDatabaseToolkit(db=db, llm=llm)
    return toolkit.get_tools()
