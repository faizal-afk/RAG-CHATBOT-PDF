RAG Chatbot for PDF Documents

A Retrieval-Augmented Generation (RAG) chatbot that answers questions from your PDF files and shows the source page for each answer. It runs fully locally using Ollama, so there are no paid APIs and your documents stay on your computer.

Features
📥 Upload a PDF and ask questions about it in a chat interface
📌 Answers include source page citations
🧠 Reduces hallucination: the model is told to answer only from the retrieved context
⚡ Streams answers in real time in a Streamlit chat UI
🔒 100% local: no API keys, no cloud, no cost
Tech Stack

Python · LangChain · ChromaDB (vector database) · Ollama (Llama 3.2, nomic-embed-text embeddings) · Streamlit

How It Works
Load: the PDF text is extracted page by page.
Chunk: the text is split into chunks of 1000 characters with 150 overlap, so context isn't lost at chunk edges.
Embed: each chunk is converted to a vector with Ollama's nomic-embed-text model.
Store: the vectors are saved in ChromaDB for semantic search.
Retrieve: for each question, the top 4 most similar chunks are found.
Generate: the chunks and the question are sent to Llama 3.2 with a context-only prompt, and the answer is streamed back with page citations.
PDF → chunks → embeddings → ChromaDB → top-4 retrieval → Llama 3.2 → answer + sources
Prerequisites
Python 3.10+
Ollama installed and running

Pull the two models once:

bash
ollama pull llama3.2
ollama pull nomic-embed-text
Run Locally
bash
git clone https://github.com/faizal-afk/RAG-CHATBOT-PDF.git
cd RAG-CHATBOT-PDF
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux
pip install -r requirements.txt
streamlit run app.py

Open the link Streamlit shows (usually http://localhost:8501), upload a PDF and start asking questions.

If your main file isn't named app.py, replace it in the last command.

Example Questions
"Summarize this document in 5 points."
"What does the document say about <topic>?"
"What is the conclusion on page 3?"
Limitations
Answer quality depends on the PDF text: scanned or image-only PDFs need OCR first.
Llama 3.2 runs on your own hardware, so speed depends on your CPU/GPU and RAM.
Tables and images in PDFs may not be understood well.
Screenshots
<img width="959" height="471" alt="image" src="https://github.com/user-attachments/assets/f969e65c-3383-4bb7-93f1-b6b0e16236e7" />
# RAG-CHATBOT-PDF
