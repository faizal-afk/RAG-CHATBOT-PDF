# PDF RAG Chatbot

Chat with any PDF. Upload a document, ask questions, and get answers grounded in the
document with page-number sources. Runs fully locally and free using Ollama.

## How it works (RAG pipeline)
1. **Load** the PDF with PyPDF (page numbers kept as metadata)
2. **Chunk** text with `RecursiveCharacterTextSplitter` (1000 chars, 150 overlap)
3. **Embed** chunks with `nomic-embed-text` (Ollama)
4. **Store** vectors in **ChromaDB** (vector database)
5. **Retrieve** the top-4 most similar chunks for a question (semantic search)
6. **Generate** an answer with a local LLM (`llama3.2`) using a prompt that restricts it to the retrieved context (reduces hallucination)
7. Stream the answer in a **Streamlit** chat UI, showing source pages

## Tech stack
Python, LangChain, ChromaDB, Ollama (Llama 3.2, nomic-embed-text), Streamlit, PyPDF

## Setup
1. Install Ollama from https://ollama.com
2. Pull the models:
   ```
   ollama pull llama3.2
   ollama pull nomic-embed-text
   ```
3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
4. Run:
   ```
   streamlit run app.py
   ```
5. Upload a PDF in the sidebar, click **Process document**, and start asking questions.

Optional: use other models with `LLM_MODEL=mistral EMBED_MODEL=mxbai-embed-large streamlit run app.py`

## Project structure
- `rag.py` - RAG pipeline (loading, chunking, embedding, retrieval, generation)
- `app.py` - Streamlit chat interface

## Possible improvements
- Multi-PDF support, conversation memory, reranking, evaluation of answer quality
