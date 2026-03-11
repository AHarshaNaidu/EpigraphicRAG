import streamlit as st
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# ===== CONFIG =====
CHROMA_PATH = "./chroma_db"

# ===== Streamlit UI =====
st.title("📜 Epigraphic-RAG")
st.subheader("Retrieval Augmented Epigraphic Analysis")

# ===== Sidebar =====
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input(
        "Google API Key",
        type="password",
        placeholder="Enter your Google API key...",
        help="Get your API key from https://aistudio.google.com/app/apikey"
    )
    st.markdown("---")
    st.markdown("🔑 Your key is used only for this session and never stored.")

# ===== Guard: require API key =====
if not api_key:
    st.info("👈 Please enter your Google API key in the sidebar to get started.")
    st.stop()

# ===== Load DB — fix 4: explicit ttl=None to prevent cache expiry =====
@st.cache_resource(show_spinner=False, ttl=None)
def load_retriever():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings
    )
    # Fix 1 & 2: use similarity_score_threshold + k=5 instead of default k=3
    return vector_store.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"k": 5, "score_threshold": 0.3}
    )

retriever = load_retriever()

# ===== LLM & Chain — fix 4: explicit ttl=None =====
@st.cache_resource(show_spinner=False, ttl=None)
def load_chain(key: str):
    # Fix 5: temperature=0 for fully deterministic generation
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0,
        google_api_key=key
    )
    prompt = ChatPromptTemplate.from_template("""
Answer the question **only from the context**.
If not found, say "Not found in document".

Context:
{context}

Question:
{input}

Answer:
""")
    document_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, document_chain)

retrieval_chain = load_chain(api_key)

# ===== Query =====
query = st.text_input("Ask a question related to Epigraphy:")

if query:
    with st.spinner("Searching..."):
        try:
            response = retrieval_chain.invoke({"input": query})
            st.subheader("Answer")
            st.write(response["answer"])

        except Exception as e:
            st.error(f"Something went wrong: {e}")