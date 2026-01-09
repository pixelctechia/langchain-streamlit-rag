import os

import requests
import streamlit as st
from dotenv import load_dotenv

from loaders import load_pdf_bytes, load_txt_bytes, to_documents
from rag import build_rag_chain, build_vectorstore

load_dotenv()

st.set_page_config(page_title="LangChain RAG Chat", layout="wide")
st.title("LangChain RAG Chat (Protótipo)")

# =======================
# Sidebar – Configuração
# =======================

st.sidebar.header("Configuração do Modelo (OpenRouter)")

api_key = st.sidebar.text_input(
    "API Key (OpenRouter)",
    value=os.getenv("OPENAI_API_KEY", ""),
    type="password",
    help="Sua chave do OpenRouter (sk-or-...).",
)

base_url = st.sidebar.text_input(
    "Base URL",
    value=os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1"),
    help="Para OpenRouter use: https://openrouter.ai/api/v1",
)

model = st.sidebar.text_input(
    "Modelo",
    value=os.getenv("OPENAI_MODEL", "qwen/qwen-2.5-7b-instruct"),
    help="Ex.: qwen/qwen-2.5-7b-instruct (barato).",
)

temperature = st.sidebar.slider("Temperatura", 0.0, 1.0, 0.2, 0.05)

st.sidebar.divider()
st.sidebar.header("Diagnóstico de Conexão")

def test_openrouter_connection(url: str, key: str) -> tuple[bool, str]:
    """
    Testa conectividade e autenticação chamando /models do OpenRouter.
    Endpoint documentado: GET https://openrouter.ai/api/v1/models :contentReference[oaicite:3]{index=3}
    """
    url = (url or "").strip().rstrip("/")
    if not url:
        return False, "Base URL está vazia."
    if not key:
        return False, "API Key está vazia."

    try:
        resp = requests.get(
            f"{url}/models",
            headers={"Authorization": f"Bearer {key}"},
            timeout=20,
        )
        if resp.status_code == 200:
            return True, "Conexão OK (GET /models retornou 200)."
        return False, f"Conectou, mas retornou HTTP {resp.status_code}: {resp.text[:200]}"
    except requests.exceptions.Timeout:
        return False, "Timeout ao conectar. Possível bloqueio/rede lenta/proxy."
    except requests.exceptions.RequestException as e:
        return False, f"Falha de rede ao conectar: {type(e).__name__}: {e}"

if st.sidebar.button("Testar conexão com OpenRouter"):
    ok, msg = test_openrouter_connection(base_url, api_key)
    if ok:
        st.sidebar.success(msg)
    else:
        st.sidebar.error(msg)
        st.sidebar.info(
            "Dicas rápidas:\n"
            "- Confirme Base URL = https://openrouter.ai/api/v1\n"
            "- Confirme a chave começa com sk-or-\n"
            "- Verifique firewall/proxy corporativo\n"
            "- Teste em outra rede (ex.: hotspot do celular)\n"
        )

st.sidebar.divider()
st.sidebar.header("Documentos")

uploaded = st.sidebar.file_uploader(
    "Envie PDFs ou TXTs",
    type=["pdf", "txt"],
    accept_multiple_files=True,
)

build_btn = st.sidebar.button("Construir / Atualizar Índice")

# =======================
# Session State
# =======================

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "chain" not in st.session_state:
    st.session_state.chain = None

if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "messages" not in st.session_state:
    st.session_state.messages = []

# =======================
# Construção do índice
# =======================

if build_btn:
    if not uploaded:
        st.sidebar.warning("Envie pelo menos 1 arquivo.")
    else:
        loaded_docs = []

        for f in uploaded:
            data = f.getvalue()
            if f.name.lower().endswith(".pdf"):
                loaded_docs.append(load_pdf_bytes(data, f.name))
            else:
                loaded_docs.append(load_txt_bytes(data, f.name))

        docs = to_documents(loaded_docs)

        st.session_state.vectorstore = build_vectorstore(docs)

        st.session_state.chain, st.session_state.retriever = build_rag_chain(
            st.session_state.vectorstore,
            api_key=api_key,
            model=model,
            base_url=base_url.strip() or None,
            temperature=temperature,
        )

        st.sidebar.success("Índice construído com sucesso.")

# =======================
# Chat UI
# =======================

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("Digite sua pergunta sobre os documentos...")

if prompt:
    if st.session_state.chain is None:
        st.warning("Primeiro envie documentos e clique em 'Construir / Atualizar Índice'.")
    elif not api_key:
        st.warning("Informe a API Key do OpenRouter na sidebar.")
    elif not base_url:
        st.warning("Informe a Base URL na sidebar (OpenRouter: https://openrouter.ai/api/v1).")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Gerando resposta..."):
                    result = st.session_state.chain.invoke(prompt)
                    text = getattr(result, "content", str(result))
                    st.markdown(text)
                st.session_state.messages.append({"role": "assistant", "content": text})
            except Exception as e:
                # Mensagem amigável + próxima ação concreta
                st.error(f"Erro ao chamar o modelo: {type(e).__name__}: {e}")
                st.info(
                    "Ações recomendadas:\n"
                    "1) Clique em 'Testar conexão com OpenRouter' na sidebar.\n"
                    "2) Confirme Base URL = https://openrouter.ai/api/v1\n"
                    "3) Confirme a chave sk-or- está correta.\n"
                    "4) Se estiver em rede corporativa, pode haver proxy/firewall bloqueando.\n"
                    "   Teste em outra rede (hotspot) para confirmar.\n"
                )

st.sidebar.divider()

if st.sidebar.button("Limpar conversa"):
    st.session_state.messages = []
    st.rerun()
