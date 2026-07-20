#  Transformer Architecture Tutor using RAG (Retrieval-Augmented Generation)

##  Project Overview

This project is an intelligent **Retrieval-Augmented Generation (RAG)** application that answers questions related to **Transformer Architecture** using a PDF as its knowledge source.

Instead of relying solely on the Large Language Model's internal knowledge, the application retrieves the most relevant information from a custom document, reranks the retrieved results, and generates accurate, context-aware responses.

The application combines **Hybrid Search**, **Maximum Marginal Relevance (MMR)** retrieval, **Cross-Encoder Re-ranking**, and **Groq's GPT-OSS-120B** model to provide high-quality answers while minimizing hallucinations.

---

#  Problem Statement

Large Language Models often generate inaccurate or outdated responses when domain-specific knowledge is required.

The objective of this project is to build a Retrieval-Augmented Generation (RAG) system that:

* Retrieves relevant information from a PDF.
* Uses only retrieved content to answer user queries.
* Reduces hallucinations.
* Improves response accuracy.
* Demonstrates an end-to-end RAG pipeline using modern AI tools.

---

#  Features

*  PDF-based Question Answering
*  Hybrid Search (Dense + Sparse Retrieval)
*  Maximum Marginal Relevance (MMR) Retrieval
*  Cross-Encoder Re-ranking
*  Groq GPT-OSS-120B Integration
*  Streamlit Interactive Chat Interface
*  Chat History Support
*  Retrieved Context Viewer

---

#  System Architecture

```text
                  PDF Document
                        │
                        ▼
              Document Loader
                        │
                        ▼
             Token-based Text Splitter
                        │
                        ▼
             Dense + Sparse Embeddings
                        │
                        ▼
               Qdrant Vector Database
                        │
                        ▼
                 Hybrid Retrieval
                        │
                        ▼
          Maximum Marginal Relevance
                        │
                        ▼
           Cross-Encoder Re-ranking
                        │
                        ▼
               Context Construction
                        │
                        ▼
             Groq GPT-OSS-120B LLM
                        │
                        ▼
                Final AI Response
```

---

# 📂 Project Structure

```text
RAG-Transformer-Tutor/
│
├── app.py                  # Streamlit RAG application
├── ingest.py               # PDF ingestion pipeline
├── requirements.txt
├── qdrant_storage/         # Local Qdrant vector database
├── .env                    # API keys
└── README.md
```

---

#  Project Workflow

## Step 1 – PDF Loading

The PDF is loaded using **PyPDFLoader**.

---

## Step 2 – Text Chunking

The document is split into semantic chunks using

* SentenceTransformer Token Splitter
* Chunk Size: 256 tokens
* Chunk Overlap: 30 tokens

This preserves context while improving retrieval quality.

---

## Step 3 – Embedding Generation

Two embedding techniques are used simultaneously.

### Dense Embeddings

Model:

```text
sentence-transformers/all-MiniLM-L6-v2
```

### Sparse Embeddings

Model:

```text
Qdrant BM25
```

This enables **Hybrid Search**, combining semantic similarity with keyword matching.

---

## Step 4 – Vector Storage

The embeddings are stored in a **local Qdrant Vector Database**.

Collection:

```text
Transformer Basics
```

---

## Step 5 – Hybrid Retrieval

The retriever uses

* Dense Search
* Sparse Search
* Hybrid Search Mode

to retrieve the most relevant document chunks.

---

## Step 6 – Maximum Marginal Relevance (MMR)

Instead of selecting only the highest-scoring chunks, MMR balances:

* Relevance
* Diversity

This reduces duplicate information and improves answer quality.

---

## Step 7 – Cross-Encoder Re-ranking

The retrieved chunks are reranked using:

```text
BAAI/bge-reranker-base
```

Unlike embedding similarity, Cross-Encoder models evaluate the query and document together, producing more accurate relevance scores.

---

## Step 8 – Context Generation

The top-ranked chunks are merged into a single context block.

The LLM is instructed to answer **only using this retrieved context**.

If the answer is unavailable, the application responds:

> "I could not find that information in the PDF."

---

## Step 9 – Response Generation

The final response is generated using:

**Groq GPT-OSS-120B**

The application hides intermediate reasoning while providing concise, context-grounded answers.

---

# 🛠️ Tech Stack

## Programming Language

* Python

## Framework

* Streamlit

## LLM

* Groq
* GPT-OSS-120B

## RAG Framework

* LangChain

## Embeddings

* HuggingFace Embeddings
* all-MiniLM-L6-v2

## Sparse Retrieval

* FastEmbed BM25

## Vector Database

* Qdrant

## Retrieval

* Hybrid Search
* Maximum Marginal Relevance (MMR)

## Re-ranking

* BAAI/bge-reranker-base

## Document Loader

* PyPDFLoader

---

#  Installation

Clone the repository

```bash
git clone https://github.com/yourusername/rag-transformer-tutor.git
```

Install dependencies

```bash
pip install -r requirements.txt
```

Create a `.env` file

```env
GROQ_API_KEY=your_api_key
```

---

#  Running the Project

### Step 1

Ingest the PDF

```bash
python ingest.py
```

### Step 2

Launch the Streamlit application

```bash
streamlit run app.py
```

---

# 📸 Application Features

✔ Chat-based interface

✔ Ask questions related to Transformer Architecture

✔ Displays retrieved context

✔ Context-aware responses

✔ Local vector database

---

#  Key Learnings

* Retrieval-Augmented Generation (RAG)
* Dense and Sparse Embeddings
* Hybrid Search
* Maximum Marginal Relevance (MMR)
* Cross-Encoder Re-ranking
* Vector Databases using Qdrant
* Prompt Engineering
* Context-aware LLM Applications
* Streamlit Deployment

---

#  Future Enhancements

* Multi-PDF Support
* Upload Your Own Documents
* Conversation Memory
* Source Citations
* Metadata Filtering
* LangSmith / Langfuse Tracing
* Docker Deployment
* Cloud-hosted Qdrant
* OCR Support for Scanned PDFs
* Multi-modal RAG

---
##  Acknowledgments

This project uses a Transformer Architecture PDF as the knowledge source for demonstrating Retrieval-Augmented Generation (RAG).

The document is an excerpt from an O'Reilly publication and is used solely for educational and learning purposes.

All rights to the original content belong to the respective authors and publisher.

If you wish to use this project, please replace the PDF with your own document or obtain the original from the official publisher.

#  Author

**Hadwala Akhil**

Data Science | Machine Learning | Generative AI | Retrieval-Augmented Generation (RAG)

---

#  Key Takeaway

> This project demonstrates a production-style Retrieval-Augmented Generation (RAG) pipeline by combining Hybrid Search, MMR Retrieval, Cross-Encoder Re-ranking, Qdrant Vector Database, and Groq's GPT-OSS-120B model to deliver accurate, context-grounded answers from a custom knowledge base.
