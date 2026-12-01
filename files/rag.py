"""Core RAG pipeline: PDF -> chunks -> embeddings -> ChromaDB -> retrieval -> LLM (Ollama)."""
import os
import uuid

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2")
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 4

PROMPT_TEMPLATE = """You are a helpful assistant that answers questions about a PDF document.
Use ONLY the context below to answer. If the answer is not in the context,
say "I couldn't find that in the document." Keep the answer clear and concise.

Context:
{context}

Question: {question}

Answer:"""


def load_and_split(pdf_path):
    """Load a PDF and split it into overlapping chunks (page number kept in metadata)."""
    pages = PyPDFLoader(pdf_path).load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    return splitter.split_documents(pages)


def build_vectorstore(chunks, embeddings=None):
    """Embed the chunks and store them in an in-memory ChromaDB collection."""
    embeddings = embeddings or OllamaEmbeddings(model=EMBED_MODEL)
    return Chroma.from_documents(
        chunks,
        embedding=embeddings,
        collection_name=f"pdf_{uuid.uuid4().hex[:8]}",
    )


def retrieve(vectorstore, question, k=TOP_K):
    """Return the k most similar chunks for the question."""
    return vectorstore.similarity_search(question, k=k)


def build_prompt(question, docs):
    context = "\n\n".join(
        f"[Page {d.metadata.get('page', 0) + 1}] {d.page_content}" for d in docs
    )
    return PROMPT_TEMPLATE.format(context=context, question=question)


def stream_answer(vectorstore, question):
    """Retrieve context, then stream the LLM answer. Returns (generator, source_docs)."""
    docs = retrieve(vectorstore, question)
    prompt = build_prompt(question, docs)
    llm = ChatOllama(model=LLM_MODEL, temperature=0)

    def gen():
        for chunk in llm.stream(prompt):
            yield chunk.content

    return gen(), docs
