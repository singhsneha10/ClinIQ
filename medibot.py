import os
import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain import hub
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from dotenv import load_dotenv
import time
import json
from datetime import datetime

load_dotenv()

DB_FAISS_PATH = "vectorstore/db_faiss"

# Initialize session state
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = {}
if 'current_chat_id' not in st.session_state:
    st.session_state.current_chat_id = None
if 'search_query' not in st.session_state:
    st.session_state.search_query = ""
if 'vectorstore' not in st.session_state:
    st.session_state.vectorstore = None

def load_vectorstore():
    """Load vector store once"""
    if st.session_state.vectorstore is None:
        embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        st.session_state.vectorstore = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)
    return st.session_state.vectorstore

def create_new_chat():
    """Create a new chat session"""
    chat_id = f"chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    st.session_state.current_chat_id = chat_id
    st.session_state.messages = []
    st.session_state.chat_history[chat_id] = {
        'messages': [],
        'title': 'New Chat',
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }

def load_chat(chat_id):
    """Load a specific chat from history"""
    st.session_state.current_chat_id = chat_id
    st.session_state.messages = st.session_state.chat_history[chat_id]['messages']

def save_current_chat():
    """Save current chat to history"""
    if st.session_state.current_chat_id and st.session_state.messages:
        # Generate title from first user message
        title = st.session_state.messages[0]['content'][:50] + "..." if len(st.session_state.messages) > 0 else "New Chat"
        st.session_state.chat_history[st.session_state.current_chat_id] = {
            'messages': st.session_state.messages.copy(),
            'title': title,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }

def main():
    st.set_page_config(page_title="Medical Chatbot", page_icon="🩺", layout="wide")
    
    # Custom CSS
    st.markdown("""
        <style>
        .nurse-icon {
            font-size: 2rem;
            margin-right: 10px;
        }
        .welcome-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 2rem;
            border-radius: 15px;
            text-align: center;
            color: white;
            margin-bottom: 2rem;
        }
        .example-prompt {
            background-color: #f0f2f6;
            padding: 15px;
            border-radius: 10px;
            margin: 10px 0;
            cursor: pointer;
            transition: all 0.3s;
            border: 2px solid transparent;
        }
        .example-prompt:hover {
            background-color: #e0e2e6;
            border: 2px solid #667eea;
            transform: translateY(-2px);
        }
        .chat-item {
            padding: 10px;
            border-radius: 8px;
            margin: 5px 0;
            cursor: pointer;
            background-color: #f8f9fa;
            transition: all 0.2s;
        }
        .chat-item:hover {
            background-color: #e9ecef;
        }
        .chat-item-active {
            background-color: #667eea;
            color: white;
        }
        </style>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.title("💬 Chat History")
        
        # New Chat Button
        if st.button("➕ New Chat", use_container_width=True):
            create_new_chat()
            st.rerun()
        
        st.divider()
        
        # Search Bar
        search_query = st.text_input("🔍 Search chats", placeholder="Type to search...", key="search_input")
        
        # Show filtered search results as you type
        if search_query:
            st.markdown("### 🔎 Search Results")
            filtered_chats = {
                k: v for k, v in st.session_state.chat_history.items()
                if search_query.lower() in v['title'].lower()
            }
            
            if filtered_chats:
                for chat_id, chat_data in sorted(filtered_chats.items(), reverse=True):
                    col1, col2 = st.columns([4, 1])
                    with col1:
                        if st.button(
                            f"💬 {chat_data['title'][:35]}",
                            key=f"search_{chat_id}",
                            use_container_width=True
                        ):
                            load_chat(chat_id)
                            st.session_state.search_query = ""
                            st.rerun()
                    with col2:
                        if st.button("🗑️", key=f"search_del_{chat_id}"):
                            del st.session_state.chat_history[chat_id]
                            if st.session_state.current_chat_id == chat_id:
                                create_new_chat()
                            st.rerun()
                    st.caption(f"🕒 {chat_data['timestamp']}")
            else:
                st.info("No chats found matching your search.")
        else:
            # Display all chat history when not searching
            st.divider()
            
            if st.session_state.chat_history:
                st.subheader("Recent Chats")
                
                for chat_id, chat_data in sorted(st.session_state.chat_history.items(), reverse=True):
                    is_active = chat_id == st.session_state.current_chat_id
                    button_type = "primary" if is_active else "secondary"
                    
                    col1, col2 = st.columns([4, 1])
                    with col1:
                        if st.button(
                            f"💬 {chat_data['title'][:30]}...",
                            key=f"chat_{chat_id}",
                            use_container_width=True,
                            type=button_type
                        ):
                            load_chat(chat_id)
                            st.rerun()
                    
                    with col2:
                        if st.button("🗑️", key=f"del_{chat_id}"):
                            del st.session_state.chat_history[chat_id]
                            if st.session_state.current_chat_id == chat_id:
                                create_new_chat()
                            st.rerun()
                    
                    st.caption(chat_data['timestamp'])
        
        st.divider()
        
        # Download Chat Button
        st.subheader("Actions")
        if st.session_state.messages:
            chat_text = "\n\n".join([f"{m['role'].upper()}: {m['content']}" for m in st.session_state.messages])
            st.download_button(
                label="📥 Download Chat",
                data=chat_text,
                file_name=f"chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain",
                use_container_width=True
            )
    
    # Main Content
    st.title("🩺 Medical Assistant Chatbot")
    
    # Initialize first chat if none exists
    if not st.session_state.current_chat_id:
        create_new_chat()
    
    # Welcome message with example prompts (only show when no messages)
    if not st.session_state.messages:
        st.markdown("""
            <div class="welcome-card">
                <h1>👋 How can I help you today?</h1>
                <p>Ask me anything about medical topics, health concerns, or general wellness!</p>
            </div>
        """, unsafe_allow_html=True)
        
        st.subheader("💡 Example Questions:")
        
        example_prompts = [
            "What are the symptoms of diabetes?",
            "How can I maintain a healthy lifestyle?",
            "What should I know about hypertension?",
            "Tell me about common cold remedies"
        ]
        
        cols = st.columns(2)
        for idx, prompt_text in enumerate(example_prompts):
            with cols[idx % 2]:
                if st.button(prompt_text, key=f"example_{idx}", use_container_width=True):
                    # Process the example prompt
                    process_prompt(prompt_text)
                    st.rerun()
    
    # Display chat messages with nurse icon
    for message in st.session_state.messages:
        if message["role"] == "assistant":
            with st.chat_message("assistant", avatar="👩‍⚕️"):
                st.markdown(message["content"])
        else:
            with st.chat_message("user"):
                st.markdown(message["content"])
    
    # Chat input
    prompt = st.chat_input("Type your message here...")
    
    if prompt:
        process_prompt(prompt)
        st.rerun()

def process_prompt(prompt):
    """Process user prompt and generate response"""
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    try:
        # Load vectorstore without showing loader
        vectorstore = load_vectorstore()
        
        if vectorstore is None:
            st.error("Failed to load the vector store.")
            return
        
        GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
        GROQ_MODEL_NAME = "llama-3.1-8b-instant"
        llm = ChatGroq(model=GROQ_MODEL_NAME, temperature=0.5, max_tokens=512, api_key=GROQ_API_KEY)
        
        retrieval_qa_chat_prompt = hub.pull("langchain-ai/retrieval-qa-chat")
        combine_docs_chain = create_stuff_documents_chain(llm, retrieval_qa_chat_prompt)
        rag_chain = create_retrieval_chain(vectorstore.as_retriever(search_kwargs={'k': 3}), combine_docs_chain)
        
        start_time = time.time()
        response = rag_chain.invoke({'input': prompt})
        elapsed_time = time.time() - start_time
        
        result = response['answer']
        
        st.session_state.messages.append({"role": "assistant", "content": result})
        
        # Save chat to history
        save_current_chat()
        
    except Exception as e:
        st.error(f"Error: {str(e)}")

if __name__ == "__main__":
    main()