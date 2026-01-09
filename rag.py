from __future__ import annotations

import os
from typing import List, Optional, Tuple

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter


def build_vectorstore(docs: List[Document]) -> FAISS:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vs = FAISS.from_documents(chunks, embeddings)
    return vs


def build_rag_chain(
    vectorstore: FAISS,
    api_key: str,
    model: str,
    base_url: Optional[str],
    temperature: float = 0.2,
):
    """
    Cria:
    - Retriever (busca semântica no FAISS)
    - Chain RAG (recupera contexto e chama LLM via OpenAI-compatible endpoint)
    """

    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    # Headers de atribuição do OpenRouter (opcionais, mas recomendados).
    # Docs: HTTP-Referer e X-Title são usados para ranking/analytics. :contentReference[oaicite:1]{index=1}
    app_url = os.getenv("OPENROUTER_APP_URL", "http://localhost:8501")
    app_name = os.getenv("OPENROUTER_APP_NAME", "LangChain RAG Chat (Streamlit)")

    default_headers = {
        "HTTP-Referer": app_url,
        "X-Title": app_name,
    }

    llm = ChatOpenAI(
        api_key=api_key,
        model=model,
        base_url=base_url or None,
        temperature=temperature,
        # Robustez contra rede instável
        request_timeout=60,
        max_retries=3,
        # Headers extras (úteis no OpenRouter)
        default_headers=default_headers,
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Você é um assistente técnico. Use o CONTEXTO para responder. "
                "Se não houver informação suficiente no contexto, diga que não sabe. "
                "Se possível, cite a origem (source).",
            ),
            (
                "human",
                "PERGUNTA:\n{question}\n\n"
                "CONTEXTO (trechos recuperados):\n{context}\n\n"
                "Responda de forma objetiva.",
            ),
        ]
    )

    def format_docs(docs: List[Document]) -> str:
        parts = []
        for d in docs:
            src = d.metadata.get("source", "desconhecido")
            parts.append(f"[source={src}]\n{d.page_content}")
        return "\n\n---\n\n".join(parts)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
    )

    return chain, retriever
