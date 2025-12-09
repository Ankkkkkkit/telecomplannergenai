import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    OPENAI_MODEL_NAME = "gpt-4o"
    ADMIN_EMAIL = os.getenv("ADMIN_EMAIL", "admin@telecom.com")  # Default admin email
    # Get the absolute path to the database file relative to this config file
    _config_dir = os.path.dirname(os.path.abspath(__file__))
    _project_root = os.path.dirname(_config_dir)  # Go up one level from config/
    DATABASE_PATH = os.path.join(_project_root, "data", "telecom.db")
