"""
Main Application Entry Point
Returns & Warranty Intelligence Platform - Streamlit Chat Interface
"""

# Fix OpenMP library conflict (FAISS/NumPy issue on Windows)
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import streamlit as st
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.database.models import DatabaseManager
from src.database.vector_store import VectorStoreManager
from src.coordinator.coordinator import Coordinator
from src.utils.config import settings


@st.cache_resource
def get_database_manager():
    """Cached database manager initialization"""
    import time
    start = time.time()
    db = DatabaseManager(settings.database_path)
    print(f"[STARTUP] Database init: {(time.time() - start)*1000:.0f}ms")
    return db


@st.cache_resource
def get_vector_store():
    """Cached vector store initialization"""
    import time
    start = time.time()
    
    result = None
    if settings.use_gemini and settings.gemini_api_key:
        result = VectorStoreManager(
            persist_directory=settings.vector_store_path,
            api_key=settings.gemini_api_key
        )
    elif settings.openai_api_key:
        result = VectorStoreManager(
            persist_directory=settings.vector_store_path,
            api_key=settings.openai_api_key
        )
    
    print(f"[STARTUP] Vector store init: {(time.time() - start)*1000:.0f}ms")
    return result


@st.cache_resource
def get_coordinator(_db_manager, _vector_store):
    """Cached coordinator initialization"""
    import time
    start = time.time()
    coord = Coordinator(_db_manager, _vector_store)
    print(f"[STARTUP] Coordinator init: {(time.time() - start)*1000:.0f}ms")
    return coord
from src.ui.chat_interface import (
    init_page_config,
    apply_custom_css,
    render_header,
    render_sidebar,
    render_welcome_message,
    render_chat_interface,
    handle_user_input,
    render_return_details,
    show_error_message
)


def check_api_key():
    """Check if OpenAI API key is configured"""
    if not settings.openai_api_key:
        st.error("⚠️ **OpenAI API Key not found!**")
        st.markdown("""
        Please set your OpenAI API key in one of these ways:
        
        1. **Environment Variable:**
        ```bash
        export OPENAI_API_KEY='your-api-key-here'
        ```
        
        2. **Create .env file:**
        ```
        OPENAI_API_KEY=your-api-key-here
        ```
        
        Then restart the application.
        """)
        st.stop()


def initialize_session_state():
    """Initialize Streamlit session state"""
    if 'initialized' not in st.session_state:
        import time
        total_start = time.time()
        print("\n" + "="*70)
        print("[STARTUP] Initializing application...")
        print("="*70)
        
        try:
            # Use cached initializations (loads once, reuses on reruns)
            st.session_state.db_manager = get_database_manager()
            st.session_state.vector_store = get_vector_store()
            st.session_state.coordinator = get_coordinator(
                st.session_state.db_manager,
                st.session_state.vector_store
            )
            
            # Initialize message history
            st.session_state.messages = render_welcome_message()
            
            st.session_state.initialized = True
            
            total_time = (time.time() - total_start) * 1000
            print(f"[STARTUP] TOTAL initialization time: {total_time:.0f}ms")
            print("="*70 + "\n")
            
        except Exception as e:
            st.error(f"❌ **Initialization Error:** {str(e)}")
            st.markdown("""
            **Troubleshooting Steps:**
            
            1. Make sure you've run the initialization script:
            ```bash
            python src/utils/init_db.py
            ```
            
            2. Check that your .env file has the correct API key
            
            3. Ensure all dependencies are installed:
            ```bash
            pip install -r requirements.txt
            ```
            """)
            st.stop()


def main():
    """Main application function"""
    # Initialize page config
    init_page_config()
    
    # Apply custom CSS
    apply_custom_css()
    
    # Check API key
    check_api_key()
    
    # Initialize session state
    initialize_session_state()
    
    # Render header
    render_header()
    
    # Create main layout
    col1, col2 = st.columns([3, 1])
    
    with col2:
        # Render sidebar in column
        render_sidebar(st.session_state.db_manager)
    
    with col1:
        # Chat container
        chat_container = st.container()
        
        with chat_container:
            # Render chat messages
            render_chat_interface(st.session_state.messages)
        
        # Chat input (stays at bottom)
        user_input = st.chat_input(
            "Type your message here...",
            key="chat_input"
        )
        
        if user_input:
            # Add user message to history
            user_message = {
                'role': 'user',
                'content': user_input
            }
            st.session_state.messages.append(user_message)
            
            # Get coordinator response
            try:
                response_data = handle_user_input(
                    user_input,
                    st.session_state.coordinator
                )
                
                # Add assistant response to history
                assistant_message = {
                    'role': 'assistant',
                    'content': response_data['response']
                }
                st.session_state.messages.append(assistant_message)
                
                # If return was successfully inserted, show details
                if response_data.get('is_complete') and response_data.get('return_data'):
                    # Store for display
                    st.session_state.last_return = response_data['return_data']
                
                # If Excel report was generated, store it for download
                if response_data.get('excel_ready') and response_data.get('excel_file'):
                    st.session_state.excel_file = response_data['excel_file']
                    st.session_state.excel_ready = True
                
                # If forecast image was generated, store it with the message
                if response_data.get('has_image') and response_data.get('forecast_image'):
                    # Add image to the last message
                    if st.session_state.messages:
                        st.session_state.messages[-1]['forecast_image'] = response_data['forecast_image']
                
            except Exception as e:
                error_msg = f"An error occurred: {str(e)}"
                st.session_state.messages.append({
                    'role': 'assistant',
                    'content': f"❌ {error_msg}"
                })
            
            # Rerun to update chat
            st.rerun()


if __name__ == "__main__":
    main()
