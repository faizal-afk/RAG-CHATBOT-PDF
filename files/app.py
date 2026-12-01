"""Streamlit chat UI for the PDF RAG chatbot."""
import os
import tempfile

import streamlit as st

from rag import LLM_MODEL, build_vectorstore, load_and_split, stream_answer

st.set_page_config(page_title="Chat with your PDF", page_icon="📄")
st.title("📄 Chat with your PDF (RAG)")
st.caption(f"LangChain + ChromaDB + Ollama ({LLM_MODEL}) - runs 100% locally")

if "vs" not in st.session_state:
    st.session_state.vs = None
    st.session_state.messages = []

with st.sidebar:
    st.header("1. Upload PDF")
    pdf = st.file_uploader("Choose a PDF", type="pdf")
    if pdf and st.button("Process document", type="primary"):
        with st.spinner("Reading, chunking and embedding..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
                f.write(pdf.getvalue())
                path = f.name
            try:
                chunks = load_and_split(path)
                st.session_state.vs = build_vectorstore(chunks)
                st.session_state.messages = []
                st.success(f"Ready! {len(chunks)} chunks indexed.")
            except Exception as e:
                st.error(f"Failed: {e}. Is Ollama running and the models pulled?")
            finally:
                os.remove(path)

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if question := st.chat_input("Ask something about your PDF..."):
    if st.session_state.vs is None:
        st.warning("Upload and process a PDF first (sidebar).")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            stream, docs = stream_answer(st.session_state.vs, question)
            answer = st.write_stream(stream)
            pages = sorted({d.metadata.get("page", 0) + 1 for d in docs})
            st.caption(f"Sources: pages {', '.join(map(str, pages))}")
            with st.expander("Retrieved chunks"):
                for d in docs:
                    st.markdown(f"**Page {d.metadata.get('page', 0) + 1}**")
                    st.write(d.page_content)
        st.session_state.messages.append({"role": "assistant", "content": answer})
