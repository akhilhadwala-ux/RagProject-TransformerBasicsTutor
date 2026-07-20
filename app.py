import os
import streamlit as st

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import (
    FastEmbedSparse,
    QdrantVectorStore,
    RetrievalMode,
)

from qdrant_client import QdrantClient
from sentence_transformers import CrossEncoder

load_dotenv()

# --------------------
# PAGE CONFIG
# --------------------

st.set_page_config(
    page_title="Transformer Architecture Tutor",
    page_icon="📊",
    layout="wide",
)

st.title("Transformer Architecture Tutor")
st.markdown(
    "Ask any question related to Transformer Architecture."
)

# --------------------
# LOAD MODELS
# --------------------

@st.cache_resource
def load_rag():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        encode_kwargs={"normalize_embeddings": True},
    )

    sparse_embeddings = FastEmbedSparse(
        model_name="Qdrant/bm25"
    )

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DB_PATH = os.path.join(BASE_DIR, "qdrant_storage")

    client = QdrantClient(path=DB_PATH)

    vector_store = QdrantVectorStore(
        client=client,
        collection_name="Transformer Basics",
        embedding=embeddings,
        sparse_embedding=sparse_embeddings,
        retrieval_mode=RetrievalMode.HYBRID,
        vector_name="dense",
        sparse_vector_name="sparse",
    )

    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 5,
            "fetch_k": 20,
            "lambda_mult": 0.5,
        },
    )

    reranker = CrossEncoder("BAAI/bge-reranker-base")

    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        groq_api_key=os.getenv("GROQ_API_KEY"),
        reasoning_format="hidden",
    )

    return vector_store, retriever, reranker, llm

vector_store, retriever, reranker, llm = load_rag()

# --------------------
# CHAT HISTORY
# --------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --------------------
# USER INPUT
# --------------------

question = st.chat_input(
    "Ask question related to Transformer Architecture ..."
)

if question:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Searching PDF..."):

            # --------------------
            # MMR RETRIEVAL
            # --------------------

            docs = retriever.invoke(question)

            # Extract document texts
            texts = [
                doc.page_content
                for doc in docs
            ]

            # --------------------
            # CROSS ENCODER RERANKING
            # --------------------

            scores = reranker.predict(
                [
                    (question, text)
                    for text in texts
                ]
            )

            ranking = sorted(
                zip(docs, scores),
                key=lambda x: x[1],
                reverse=True
            )

            # Select top 5 documents
            reranked_docs = [doc for doc,_ in ranking[:5]]

            # --------------------
            # CONTEXT CREATION
            # --------------------

            context = "\n\n".join(
                doc.page_content
                for doc in reranked_docs
            )


            prompt = f"""
You are an expert in answering questions regarding Transformer Architecture.

Answer ONLY from the provided context.

If the answer is not present in the context,
say:

"I could not find that information in the PDF."

Context:
{context}

Question:
{question}
"""


            response = llm.invoke(prompt)

            answer = response.content

            st.markdown(answer)


            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                }
            )


    # --------------------
    # DISPLAY RERANKED CONTEXT
    # --------------------

    with st.expander("Retrieved Context"):

        for i, (doc, score) in enumerate(ranking[:5], start=1):

            st.markdown(
                f"### Chunk {i} | Reranker Score: {score:.4f}"
            )

            st.write(doc.page_content)

            st.divider()