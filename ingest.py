import os
from dotenv import load_dotenv
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import SentenceTransformersTokenTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import (
    FastEmbedSparse,
    QdrantVectorStore,
    RetrievalMode,
)

from qdrant_client import QdrantClient, models
from qdrant_client.http.models import (
    Distance,
    SparseVectorParams,
    VectorParams,
)

load_dotenv()

PDF_PATH = r"C:\Users\akhil\Downloads\oreilly_chapter_excerpt_nlpt.pdf"

print("Loading PDF...")

loader = PyPDFLoader(file_path=PDF_PATH)
documents = loader.load()

print(f"Loaded {len(documents)} documents")

splitter = SentenceTransformersTokenTextSplitter(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    tokens_per_chunk=256,
    chunk_overlap=30,
)

chunks = splitter.split_documents(documents)

print(f"Created {len(chunks)} chunks")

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

collection_name = "Transformer Basics"

collections = [c.name for c in client.get_collections().collections]


if collection_name not in collections:

    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "dense": VectorParams(
                size=384,
                distance=Distance.COSINE,
            )
        },
        sparse_vectors_config={
            "sparse": SparseVectorParams(
                index=models.SparseIndexParams(
                    on_disk=True
                )
            )
        },
    )

    print("Collection created.")

else:
    print("Collection already exists.")

vector_store = QdrantVectorStore(
    client=client,
    collection_name=collection_name,
    embedding=embeddings,
    sparse_embedding=sparse_embeddings,
    retrieval_mode=RetrievalMode.HYBRID,
    vector_name="dense",
    sparse_vector_name="sparse",
)

vector_store.add_documents(chunks)

print("Vector database created successfully!")