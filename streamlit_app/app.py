
import sys
from pathlib import Path

import streamlit as st

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
LANGCHAIN_DIR = PROJECT_ROOT / "langchain_copilot"

sys.path.insert(0, str(LANGCHAIN_DIR))

import copilot


# Page configuration
st.set_page_config(
    page_title="Banking Operations Copilot",
    page_icon="🏦",
    layout="wide"
)

st.title("🏦 Banking Operations Copilot")
st.caption("Powered by LangChain + QLoRA V7 + RAG")

st.markdown("---")

# Initialize the model and chain only once
@st.cache_resource
def load_banking_chain():

    copilot.rag_app.validate_setup()

    knowledge = copilot.rag_app.load_knowledge()

    tokenizer, model = copilot.rag_app.load_model()

    chain = copilot.build_banking_chain(
        knowledge,
        tokenizer,
        model
    )

    return chain


# Load model
with st.spinner("Loading Banking Copilot model..."):
    try:
        banking_chain = load_banking_chain()
        st.success("Banking Copilot is ready!")
    except Exception as error:
        st.error(f"Model loading failed: {error}")
        st.stop()


# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# User input
question = st.chat_input(
    "Ask a banking operations question..."
)

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Analyzing banking knowledge..."):

            try:
                result = banking_chain.invoke({
                    "question": question
                })

                answer = result["answer"]

                st.markdown(answer)

                with st.expander("Retrieved Knowledge Sources"):

                    copilot.rag_app.display_references(
                        result["retrieved"]
                    )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as error:
                st.error(f"Error: {error}")


# Sidebar
with st.sidebar:

    st.header("Banking Copilot")

    st.write("**Technology Stack**")
    st.write("- LangChain")
    st.write("- QLoRA V7")
    st.write("- TF-IDF Retrieval")
    st.write("- Banking Knowledge Base")

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()
