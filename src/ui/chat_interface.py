"""
Streamlit Chat Interface
Professional, fast-loading chat UI for the Returns & Warranty Intelligence Platform
"""

import streamlit as st
from typing import Dict, List
from datetime import datetime


def init_page_config():
    """Initialize Streamlit page configuration"""
    st.set_page_config(
        page_title="Returns & Warranty Intelligence",
        page_icon="🔄",
        layout="wide",
        initial_sidebar_state="expanded"
    )


def apply_custom_css():
    """Apply custom CSS for professional look"""
    st.markdown("""
    <style>
        /* Main container styling */
        .main {
            background-color: #f8f9fa;
        }
        
        /* Chat message styling */
        .stChatMessage {
            background-color: white;
            border-radius: 10px;
            padding: 1rem;
            margin-bottom: 1rem;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        
        /* Input box styling */
        .stChatInputContainer {
            border-top: 1px solid #e0e0e0;
            padding-top: 1rem;
        }
        
        /* Success message styling */
        .success-box {
            background-color: #d4edda;
            border: 1px solid #c3e6cb;
            border-radius: 5px;
            padding: 1rem;
            margin: 1rem 0;
            color: #155724;
        }
        
        /* Warning message styling */
        .warning-box {
            background-color: #fff3cd;
            border: 1px solid #ffeaa7;
            border-radius: 5px;
            padding: 1rem;
            margin: 1rem 0;
            color: #856404;
        }
        
        /* Info card styling */
        .info-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 1.5rem;
            border-radius: 10px;
            margin-bottom: 1rem;
        }
        
        /* Metric card */
        .metric-card {
            background-color: white;
            padding: 1rem;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            text-align: center;
        }
        
        /* Hide Streamlit branding */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        
        /* Custom scrollbar */
        ::-webkit-scrollbar {
            width: 8px;
            height: 8px;
        }
        ::-webkit-scrollbar-track {
            background: #f1f1f1;
        }
        ::-webkit-scrollbar-thumb {
            background: #888;
            border-radius: 4px;
        }
        ::-webkit-scrollbar-thumb:hover {
            background: #555;
        }
    </style>
    """, unsafe_allow_html=True)


def render_header():
    """Render application header"""
    st.markdown("""
    <div class="info-card">
        <h1 style="margin: 0; font-size: 2rem;">🔄 Returns & Warranty Intelligence Platform</h1>
        <p style="margin: 0.5rem 0 0 0; opacity: 0.9;">AI-Powered Multi-Agent System for Retail Returns Management</p>
    </div>
    """, unsafe_allow_html=True)


def render_sidebar(db_manager):
    """Render sidebar with information and controls"""
    with st.sidebar:
        st.markdown("### 🎯 System Status")
        
        # Database stats
        try:
            total_returns = db_manager.get_returns_count()
            st.metric("Total Returns", total_returns)
        except Exception as e:
            st.metric("Total Returns", "N/A")
            st.error(f"Error loading stats: {str(e)}")
        
        st.markdown("---")
        
        # Agent capabilities
        st.markdown("### 🤖 Available Agents")
        st.markdown("""
        **✅ Retrieval Agent**
        - Process returns
        - Insert into database
        - RAG-powered search
        
        **⏳ Report Agent** 
        - Analytics & insights
        - Excel reports
               
        **⏳ Forecast Agent**
        - Total Return volume forecasting, by product, category, store, total cost
         """)
        
        st.markdown("---")
        
        # Usage tips
        st.markdown("### 💡 Usage Tips")
        st.markdown("""
        1. **Be conversational** - Talk naturally but dont be vague or ambiguous
        2. **Provide complete info** - Product, store, price, reason
        3. **One task at a time** - Complete returns before asking for reports
        4. **Be specific** - When asking for analytics for certain products,stores,timelines etc 
            be specific with your inputs
        """)
        
        st.markdown("---")
        
        # Clear conversation button
        if st.button("🔄 Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.coordinator.reset_conversation()
            st.rerun()
        
        st.markdown("---")
        
        # Footer
        st.markdown("""
        <div style="text-align: center; opacity: 0.6; font-size: 0.8rem;">
        Built with LangGraph & OpenAI<br>
        Assignment Project 2026
        </div>
        """, unsafe_allow_html=True)


def render_welcome_message():
    """Render initial welcome message"""
    welcome_msg = {
        'role': 'assistant',
        'content': """👋 **Welcome to the Returns & Warranty Intelligence Platform!**

I'm your AI assistant powered by multiple specialized agents. I can help you with:

🔄 **Process Returns**- Guide you through return procedures

📊 **Analytics & Reports** - Generate insights on return trends,Create Excel reportsAnalyze patterns

📈 **Forecasting** - Predict future return volumes,Forecast by category,Trend analysis

**To get started, just tell me what you'd like to do!**"""
    }
    
    return [welcome_msg]


def render_chat_message(message: Dict):
    """Render a single chat message"""
    import re
    
    role = message['role']
    content = message['content']
    
    # Clean content to prevent formatting issues
    if isinstance(content, str):
        content = content.strip()
        
        # Fix text that has no spaces (LLM bug - generates malformed text)
        # Look for very long "words" (>50 chars) that are likely missing spaces
        def fix_spacing(text):
            # Find sequences of 50+ chars without spaces
            pattern = r'([a-z]{50,})'
            
            def add_spaces(match):
                word = match.group(1)
                # This is malformed - likely missing spaces
                # Try to intelligently add spaces before capitals
                result = re.sub(r'([a-z])([A-Z])', r'\1 \2', word)
                # Add space before numbers
                result = re.sub(r'([a-z])(\d)', r'\1 \2', result)
                # Add space after punctuation
                result = re.sub(r'([.,!?])([a-zA-Z])', r'\1 \2', result)
                return result
            
            return re.sub(pattern, add_spaces, text, flags=re.IGNORECASE)
        
        content = fix_spacing(content)
        
        # Ensure code blocks are on new lines
        content = content.replace('```', '\n```\n')
    
    # Determine avatar
    avatar = "🤖" if role == "assistant" else "👤"
    
    with st.chat_message(role, avatar=avatar):
        st.markdown(content, unsafe_allow_html=False)
        
        # Display forecast image if present
        if 'forecast_image' in message and message['forecast_image']:
            st.image(message['forecast_image'], use_column_width=True, caption="Forecast Visualization")


def render_chat_interface(messages: List[Dict]):
    """Render the chat interface with message history"""
    # Display all messages
    for message in messages:
        render_chat_message(message)
    
    # Show Excel download button if available
    if st.session_state.get('excel_ready', False) and st.session_state.get('excel_file'):
        with st.container():
            st.markdown("---")
            from datetime import datetime
            filename = f"returns_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
            
            st.download_button(
                label="📥 Download Excel Report",
                data=st.session_state.excel_file,
                file_name=filename,
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="excel_download"
            )
            
            # Clear the flag after showing once
            if st.session_state.get('excel_downloaded', False):
                st.session_state.excel_ready = False
                st.session_state.excel_file = None


def handle_user_input(user_input: str, coordinator) -> Dict:
    """
    Handle user input and get coordinator response
    
    Args:
        user_input: User's message
        coordinator: Coordinator instance
        
    Returns:
        Response dictionary from coordinator
    """
    # Show thinking indicator
    with st.spinner("🤔 Processing..."):
        response_data = coordinator.process_message(user_input)
    
    return response_data


def render_return_details(return_data: Dict):
    """Render return details in a nice card format"""
    if not return_data:
        return
    
    st.markdown("---")
    st.markdown("### ✅ Return Successfully Processed")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"""
        **Order ID:** `{return_data.get('order_id', 'N/A')}`  
        **Product:** {return_data.get('product', 'N/A')}  
        **Category:** {return_data.get('category', 'N/A')}  
        **Cost:** NT${return_data.get('cost', 0):.2f}
        """)
    
    with col2:
        st.markdown(f"""
        **Store:** {return_data.get('store_name', 'N/A')}  
        **Reason:** {return_data.get('return_reason', 'N/A')}  
        **Status:** {return_data.get('approved_flag', 'Pending')}  
        **Date:** {return_data.get('date', 'N/A')}
        """)
    
    st.markdown("---")


def show_error_message(error_msg: str):
    """Display error message"""
    st.error(f"⚠️ {error_msg}")


def show_success_message(success_msg: str):
    """Display success message"""
    st.success(f"✅ {success_msg}")


def show_info_message(info_msg: str):
    """Display info message"""
    st.info(f"ℹ️ {info_msg}")
