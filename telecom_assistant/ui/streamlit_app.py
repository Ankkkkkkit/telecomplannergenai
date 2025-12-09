# Streamlit app UI
import streamlit as st
from telecom_assistant.orchestration.graph import app as graph_app
from telecom_assistant.utils.document_loader import save_uploaded_file
from telecom_assistant.agents.knowledge_agents import refresh_knowledge_base
import os

def show_login_page():
    """Display the login page"""
    from telecom_assistant.config.config import Config
    
    st.markdown("""
        <style>
        .login-container {
            max-width: 400px;
            margin: 100px auto;
            padding: 2rem;
            background: #1e1e1e;
            border-radius: 10px;
        }
        </style>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.title("📞 Telecom Service Assistant")
        st.subheader("Login")
        
        with st.form("login_form"):
            email = st.text_input("Email Address", placeholder="Enter your email")
            user_type = st.selectbox("User Type", ["Customer", "Admin"])
            
            submit = st.form_submit_button("Login", use_container_width=True)
            
            if submit:
                if email:
                    # Validate admin access
                    if user_type == "Admin":
                        if email != Config.ADMIN_EMAIL:
                            st.error("❌ Access Denied")
                            return
                    
                    st.session_state.logged_in = True
                    st.session_state.user_email = email
                    st.session_state.user_type = user_type
                    st.rerun()
                else:
                    st.error("Please enter your email address")

def main():
    st.set_page_config(page_title="Telecom Service Assistant", page_icon="📞", layout="wide")
    
    # Initialize session state
    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False
    
    # Show login page if not logged in
    if not st.session_state.logged_in:
        show_login_page()
        return
    
    # Sidebar for admin functions (only show for Admin users)
    with st.sidebar:
        st.write(f"👤 **{st.session_state.user_email}**")
        st.caption(f"Role: {st.session_state.user_type}")
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🚪 Logout", use_container_width=True):
                st.session_state.logged_in = False
                st.session_state.user_email = None
                st.session_state.user_type = None
                st.session_state.messages = []
                st.rerun()
        
        with col2:
            if st.button("🗑️ Clear Chat", use_container_width=True):
                st.session_state.messages = []
                st.rerun()
        
        st.divider()
        
        # Only show admin panel for Admin users
        if st.session_state.user_type == "Admin":
            st.header("⚙️ Admin Panel")
            
            with st.expander("📤 Upload Documents", expanded=False):
                st.write("Upload PDF, Markdown, or Text files to enhance the knowledge base.")
                
                uploaded_files = st.file_uploader(
                    "Choose files",
                    type=["pdf", "md", "txt"],
                    accept_multiple_files=True,
                    key="doc_uploader"
                )
                
                if uploaded_files:
                    if st.button("Process & Add to Knowledge Base"):
                        with st.spinner("Processing files..."):
                            # Get documents directory path
                            agents_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                            docs_path = os.path.join(agents_dir, "data", "documents")
                            
                            success_count = 0
                            for uploaded_file in uploaded_files:
                                try:
                                    file_path = save_uploaded_file(uploaded_file, docs_path)
                                    st.success(f"✅ {uploaded_file.name} added successfully!")
                                    success_count += 1
                                except Exception as e:
                                    st.error(f"❌ Error uploading {uploaded_file.name}: {str(e)}")
                            
                            if success_count > 0:
                                with st.spinner("Refreshing knowledge base..."):
                                    try:
                                        doc_count = refresh_knowledge_base()
                                        st.success(f"🔄 Knowledge base refreshed! Total documents: {doc_count}")
                                    except Exception as e:
                                        st.error(f"Error refreshing knowledge base: {str(e)}")
            
            st.divider()
        
        st.caption("Telecom Service Assistant v1.0")
    
    # Main chat interface
    st.title("📞 Telecom Service Assistant")
    st.markdown("Welcome! I can help you with billing, network issues, service plans, and technical support.")

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat messages from history on app rerun
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Accept user input
    if prompt := st.chat_input("How can I help you today?"):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        # Display user message in chat message container
        with st.chat_message("user"):
            st.markdown(prompt)

        # Display assistant response in chat message container
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            message_placeholder.markdown("Thinking...")
            
            try:
                # Run the graph
                inputs = {
                    "query": prompt,
                    "user_email": st.session_state.user_email  # Pass logged-in user's email
                }
                result = graph_app.invoke(inputs)
                
                final_response = result.get("final_response", "I'm sorry, I couldn't process your request.")
                
                # Show classification (optional, for debugging/transparency)
                classification = result.get("classification", "unknown")
                # st.caption(f"Processed as: {classification}") 
                
                message_placeholder.markdown(final_response)
                
                # Add assistant response to chat history
                st.session_state.messages.append({"role": "assistant", "content": final_response})
                
            except Exception as e:
                error_msg = f"An error occurred: {str(e)}"
                message_placeholder.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})

if __name__ == "__main__":
    main()
