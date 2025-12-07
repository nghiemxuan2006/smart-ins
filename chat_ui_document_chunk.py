"""Streamlit UI backed by the document-specific chunk collection."""

import os
from typing import List

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from config import OPENAI_API_KEY, QDRANT_API_KEY, QDRANT_URL

load_dotenv()

COLLECTION_NAME = "insurance_docs_document_specific"


@st.cache_resource
def initialize_chatbot():
    """Create the RAG chain targeting the document-specific chunk collection."""

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=OPENAI_API_KEY,
    )

    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
    )

    retriever = vector_store.as_retriever(search_kwargs={"k": 10})

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.0,
        openai_api_key=OPENAI_API_KEY,
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are an assistant that answers questions using document-specific chunks
                extracted from insurance PDFs. Use the supplied context only. If there is not enough
                information, say so explicitly.

                Context:
                {context}
                """,
            ),
            ("user", "{question}"),
        ]
    )

    def format_docs(docs: List) -> str:
        formatted = []
        for idx, doc in enumerate(docs, start=1):
            header = doc.metadata.get("header", "N/A")
            path = doc.metadata.get("structure_path", [])
            path_str = " > ".join(path) if path else header
            formatted.append(
                f"Document {idx} (Section: {path_str})\n{doc.page_content}"
            )
        return "\n\n".join(formatted)

    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain, retriever


def main() -> None:
    """Streamlit entry point."""

    st.set_page_config(
        page_title="Document-Specific Insurance Chatbot",
        page_icon="📄",
        layout="wide",
    )

    st.title("📄 Document-Specific Insurance Chatbot")
    st.markdown(
        "Chat with the insurance collection that was ingested using the document-specific chunker."
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "show_sources" not in st.session_state:
        st.session_state.show_sources = True

    with st.sidebar:
        st.header("⚙️ Settings")
        st.session_state.show_sources = st.checkbox(
            "Show source chunks",
            value=st.session_state.show_sources,
        )

        st.markdown("---")
        st.markdown(
            """This UI targets the `insurance_docs_document_specific` collection produced by
            `DocumentChunker`. Run `test.py` first to ensure the database is populated."""
        )

        if st.button("Clear Conversation"):
            st.session_state.messages = []
            st.rerun()

    try:
        rag_chain, retriever = initialize_chatbot()
    except Exception as exc:
        st.error(f"Failed to initialize chatbot: {exc}")
        st.info(
            """Ensure OPENAI and Qdrant credentials are set and that `test.py` has populated the
            document-specific collection."""
        )
        return

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if (
                message["role"] == "assistant"
                and message.get("sources")
                and st.session_state.show_sources
            ):
                with st.expander("📚 Sources"):
                    for idx, source in enumerate(message["sources"], start=1):
                        st.markdown(f"**Source {idx}** - Section: {source['header']}")
                        st.text(source["content"])
                        st.markdown("---")

    if prompt := st.chat_input("Ask about the document-specific collection..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Consulting the document chunks..."):
                try:
                    answer = rag_chain.invoke(prompt)
                    sources = []
                    if st.session_state.show_sources:
                        docs = retriever.invoke(prompt)
                        for doc in docs:
                            sources.append(
                                {
                                    "header": doc.metadata.get("header", "N/A"),
                                    "chunk_type": doc.metadata.get("chunk_type", "N/A"),
                                    "content": doc.page_content[:300] + "...",
                                }
                            )

                    st.markdown(answer)
                    if sources and st.session_state.show_sources:
                        with st.expander("📚 Sources"):
                            for idx, source in enumerate(sources, start=1):
                                st.markdown(f"**Source {idx}** - Section: {source['header']}")
                                st.text(source["content"])
                                st.markdown("---")

                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer, "sources": sources}
                    )
                except Exception as exc:
                    error_message = f"❌ Error generating response: {exc}"
                    st.error(error_message)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": error_message, "sources": []}
                    )
if __name__ == "__main__":
    main()
