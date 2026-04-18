"""Streamlit-based Multi-Modal RAG QA Interface.

Dual-path: ColPali visual retrieval + pdfplumber structured text → Gemini.
"""

import sys
import tempfile
from pathlib import Path

import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline import RAGPipeline


def init_pipeline():
    if "pipeline" not in st.session_state:
        with st.spinner("Loading ColPali model... (this may take a moment on first run)"):
            st.session_state.pipeline = RAGPipeline()
    return st.session_state.pipeline


def render_citations(citations, pipeline):
    """Render citation details with page images and extracted text."""
    for cite in citations:
        col1, col2 = st.columns([3, 1])
        with col1:
            st.markdown(f"**{cite['source']}** — Page {cite['page']}")
            if cite.get("image_path"):
                st.image(cite["image_path"], width=400)
            if cite.get("has_extracted_text"):
                text = pipeline.get_page_text(cite["source"], cite["page"])
                if text:
                    with st.expander(f"Extracted text (Page {cite['page']})"):
                        st.text(text[:1000])
        with col2:
            st.metric("ColPali Score", f"{cite['score']:.1f}")
            if cite.get("has_extracted_text"):
                st.caption("✅ Text extracted")
            else:
                st.caption("📷 Image only")
        st.divider()


def main():
    st.set_page_config(
        page_title="Multi-Modal Document QA",
        page_icon="📄",
        layout="wide",
    )

    st.title("📄 Multi-Modal Document Intelligence")
    st.caption("Dual-path RAG: ColPali visual retrieval + pdfplumber text extraction → Gemini")

    pipeline = init_pipeline()

    # --- Sidebar ---
    with st.sidebar:
        st.header("📁 Document Upload")
        uploaded_files = st.file_uploader(
            "Upload PDF documents",
            type=["pdf"],
            accept_multiple_files=True,
        )

        if uploaded_files:
            for uploaded_file in uploaded_files:
                if uploaded_file.name not in pipeline.ingested_files:
                    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                        tmp.write(uploaded_file.read())
                        tmp_path = tmp.name

                    with st.spinner(f"Ingesting {uploaded_file.name}..."):
                        stats = pipeline.ingest(tmp_path)

                    st.success(f"✅ {uploaded_file.name}")
                    st.json(stats)

        st.divider()
        st.subheader("Index Stats")
        c1, c2 = st.columns(2)
        with c1:
            st.metric("ColPali Pages", pipeline.page_count)
        with c2:
            st.metric("Text Chunks", pipeline.chunk_count)
        st.metric("Documents", len(pipeline.ingested_files))

        if pipeline.ingested_files:
            st.subheader("Ingested Files")
            for f in pipeline.ingested_files:
                st.text(f"• {f}")

        st.divider()
        st.caption("**Path A**: pdfplumber → text/table chunks")
        st.caption("**Path B**: ColPali → visual page embeddings")
        st.caption("**Generation**: Gemini (images + text)")

    # --- Chat Interface ---
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("citations"):
                with st.expander("📌 Retrieved Pages & Sources"):
                    render_citations(msg["citations"], pipeline)

    if prompt := st.chat_input("Ask a question about your documents..."):
        if pipeline.page_count == 0:
            st.warning("⚠️ Please upload a document first.")
            return

        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("ColPali retrieval → text enrichment → Gemini generation..."):
                result = pipeline.query(prompt)

            st.markdown(result["answer"])

            if result["citations"]:
                with st.expander("📌 Retrieved Pages & Sources"):
                    render_citations(result["citations"], pipeline)

        st.session_state.messages.append({
            "role": "assistant",
            "content": result["answer"],
            "citations": result["citations"],
        })


if __name__ == "__main__":
    main()
