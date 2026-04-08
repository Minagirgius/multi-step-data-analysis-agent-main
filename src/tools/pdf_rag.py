import os
from typing import List
from src.config import DOCS_DIR, INDEX_DIR, EMBEDDING_MODEL, ensure_dirs
from src.orchestrator.schemas import Citation

# LangChain components
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

_VECTORSTORE = None

def _pdf_paths() -> List[str]:
    if not os.path.isdir(DOCS_DIR):
        return []
    paths = []
    for fn in os.listdir(DOCS_DIR):
        if fn.lower().endswith(".pdf"):
            paths.append(os.path.join(DOCS_DIR, fn))
    return sorted(paths)

def build_or_load_index(force_rebuild: bool = False):
    global _VECTORSTORE
    ensure_dirs()

    index_file = os.path.join(INDEX_DIR, "faiss_index")
    has_index = os.path.exists(index_file)

    if _VECTORSTORE is not None and not force_rebuild:
        return _VECTORSTORE

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    if has_index and not force_rebuild:
        try:
            _VECTORSTORE = FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)
            return _VECTORSTORE
        except Exception:
            pass

    pdfs = _pdf_paths()
    if not pdfs:
        _VECTORSTORE = None
        return None

    docs = []
    for path in pdfs:
        loader = PyPDFLoader(path)
        loaded = loader.load()
        # Ensure we keep source filename in metadata
        for d in loaded:
            d.metadata["source"] = os.path.basename(path)
        docs.extend(loaded)

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    chunks = splitter.split_documents(docs)

    _VECTORSTORE = FAISS.from_documents(chunks, embeddings)
    _VECTORSTORE.save_local(INDEX_DIR)
    return _VECTORSTORE

def retrieve_with_citations(query: str, top_k: int = 6) -> List[Citation]:
    vs = build_or_load_index()
    if vs is None:
        return []

    results = vs.similarity_search(query, k=top_k)
    citations: List[Citation] = []
    for doc in results:
        meta = doc.metadata or {}
        source = meta.get("source", "unknown.pdf")
        page = int(meta.get("page", meta.get("page_number", 0)) or 0)
        snippet = (doc.page_content or "").strip().replace("\n", " ")
        snippet = snippet[:280] + ("..." if len(snippet) > 280 else "")
        citations.append(Citation(source=source, page=page, snippet=snippet))
    return citations
