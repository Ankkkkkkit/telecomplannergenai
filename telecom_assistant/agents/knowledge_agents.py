# LlamaIndex implementation for knowledge retrieval
from llama_index.core import VectorStoreIndex, Settings, StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.openai import OpenAI
from telecom_assistant.utils.document_loader import load_documents
from telecom_assistant.config.config import Config
import chromadb
import os

def run_knowledge_retrieval(query: str):
    """
    Executes the knowledge retrieval process using LlamaIndex with ChromaDB persistence.
    """
    # Configure LlamaIndex settings
    Settings.llm = OpenAI(model=Config.OPENAI_MODEL_NAME, api_key=Config.OPENAI_API_KEY)
    
    # Get the absolute path relative to this file
    agents_dir = os.path.dirname(os.path.abspath(__file__))
    telecom_assistant_dir = os.path.dirname(agents_dir)
    
    # Initialize ChromaDB client
    db_path = os.path.join(telecom_assistant_dir, "data", "chroma_db")
    db = chromadb.PersistentClient(path=db_path)
    chroma_collection = db.get_or_create_collection("telecom_knowledge")
    
    # Set up ChromaVectorStore and StorageContext
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    
    # Load documents
    docs_path = os.path.join(telecom_assistant_dir, "data", "documents")
    documents = load_documents(docs_path)
    
    # Create index (this will update the vector store)
    # In a production app, you might check if the index exists or use ingestion pipelines
    index = VectorStoreIndex.from_documents(
        documents, storage_context=storage_context
    )
    
    # Create query engine
    query_engine = index.as_query_engine()
    
    # Execute query
    response = query_engine.query(query)
    
    return str(response)

def refresh_knowledge_base():
    """
    Refreshes the knowledge base by re-indexing all documents.
    Call this after uploading new documents.
    """
    # Configure LlamaIndex settings
    Settings.llm = OpenAI(model=Config.OPENAI_MODEL_NAME, api_key=Config.OPENAI_API_KEY)
    
    # Get the absolute path relative to this file
    agents_dir = os.path.dirname(os.path.abspath(__file__))
    telecom_assistant_dir = os.path.dirname(agents_dir)
    
    # Initialize ChromaDB client
    db_path = os.path.join(telecom_assistant_dir, "data", "chroma_db")
    db = chromadb.PersistentClient(path=db_path)
    
    # Delete and recreate collection to refresh
    try:
        db.delete_collection("telecom_knowledge")
    except:
        pass
    
    chroma_collection = db.get_or_create_collection("telecom_knowledge")
    
    # Set up ChromaVectorStore and StorageContext
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    
    # Load documents
    docs_path = os.path.join(telecom_assistant_dir, "data", "documents")
    documents = load_documents(docs_path)
    
    # Create index
    index = VectorStoreIndex.from_documents(
        documents, storage_context=storage_context
    )
    
    return len(documents)
