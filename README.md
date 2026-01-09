# LangChain RAG Chat (Streamlit)

Protótipo funcional com LangChain + Streamlit:
- Upload de PDFs/TXTs
- Indexação local com FAISS + sentence-transformers (embeddings locais)
- Chat com LLM via API (OpenAI ou OpenAI-compatible)

## Como rodar
1) Crie e ative venv
2) `pip install -r requirements.txt`
3) Copie `.env.example` para `.env` e ajuste as variáveis
4) `streamlit run app.py`

## Variáveis
- OPENAI_API_KEY
- OPENAI_BASE_URL (opcional)
- OPENAI_MODEL (ex.: gpt-4o-mini)
