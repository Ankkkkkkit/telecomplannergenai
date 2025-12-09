# Document loader utilities
from llama_index.core import SimpleDirectoryReader
import os

def load_documents(directory_path: str):
    """
    Loads documents from the specified directory.
    """
    if not os.path.exists(directory_path):
        raise FileNotFoundError(f"Directory not found: {directory_path}")
        
    reader = SimpleDirectoryReader(directory_path)
    documents = reader.load_data()
    return documents

def save_uploaded_file(uploaded_file, directory_path: str):
    """
    Saves an uploaded file to the specified directory.
    Returns the full path of the saved file.
    """
    if not os.path.exists(directory_path):
        os.makedirs(directory_path)
    
    file_path = os.path.join(directory_path, uploaded_file.name)
    
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    return file_path
