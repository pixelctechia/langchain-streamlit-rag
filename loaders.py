from __future__ import annotations

import io
from dataclasses import dataclass
from typing import List

from langchain_core.documents import Document
from pypdf import PdfReader


@dataclass
class LoadedDoc:
    filename: str
    text: str


def load_pdf_bytes(file_bytes: bytes, filename: str) -> LoadedDoc:
    """
    Lê um PDF a partir de bytes usando um stream file-like (BytesIO).
    O PdfReader exige um objeto com .read() e .seek().
    """
    stream = io.BytesIO(file_bytes)
    reader = PdfReader(stream)

    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")

    return LoadedDoc(filename=filename, text="\n".join(pages))


def load_txt_bytes(file_bytes: bytes, filename: str) -> LoadedDoc:
    text = file_bytes.decode("utf-8", errors="ignore")
    return LoadedDoc(filename=filename, text=text)


def to_documents(loaded: List[LoadedDoc]) -> List[Document]:
    """
    Converte os LoadedDoc em objetos Document do LangChain,
    preservando o nome do arquivo como metadata[source].
    """
    docs: List[Document] = []
    for item in loaded:
        docs.append(
            Document(
                page_content=item.text,
                metadata={"source": item.filename}
            )
        )
    return docs
