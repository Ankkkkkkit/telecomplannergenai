# Main entry point to run the Streamlit app
import sys
import os

# Add the project root to the python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
from telecom_assistant.ui.streamlit_app import main

if __name__ == "__main__":
    main()
