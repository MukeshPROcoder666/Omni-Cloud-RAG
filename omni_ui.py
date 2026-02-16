import streamlit as st
from rag_brain import load_brain

# PAGE CONFIG
st.set_page_config(page_title="Omni-Cloud", page_icon="🧠", layout="wide")

st.title("🧠 Omni-Cloud: The Second Brain")
st.markdown("### Private Knowledge Base | Powered by Llama 3 & RAG")

# SIDEBAR
with st.sidebar:
    st.header("Project Gamma")
    st.write("This system uses **Retrieval Augmented Generation** to answer questions from your local PDFs.")
    st.info("Ensure 'ingest_knowledge.py' has been run first!")

# INITIALIZE SESSION STATE (Memory)
if "messages" not in st.session_state:
    st.session_state.messages = []

if "brain" not in st.session_state:
    st.session_state.brain = load_brain()

# CHAT INTERFACE
# 1. Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 2. User Input
if prompt := st.chat_input("Ask your documents..."):
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 3. AI Generation
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = st.session_state.brain.invoke(prompt)
            answer = response['result']
            sources = response['source_documents']
            
            # Format Sources
            source_text = "\n\n**Sources:**"
            for doc in sources:
                source_name = doc.metadata['source'].split('/')[-1]
                source_text += f"\n- *{source_name}*"
            
            full_response = answer + source_text
            st.markdown(full_response)
    
    # Add assistant response to history
    st.session_state.messages.append({"role": "assistant", "content": full_response})