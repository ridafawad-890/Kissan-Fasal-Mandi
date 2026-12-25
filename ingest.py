"""Build the FAISS vector store for Kissan Fasal & Mandi RAG.

Runs fully locally: no Groq API calls and no API key needed.
"""

import os

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

import config


def list_data_files():
    """Return the .pdf and .txt filenames in DATA_DIR (case-insensitive)."""
    if not os.path.isdir(config.DATA_DIR):
        return []
    return sorted(
        name for name in os.listdir(config.DATA_DIR)
        if name.lower().endswith((".pdf", ".txt"))
        and os.path.isfile(os.path.join(config.DATA_DIR, name))
    )


def load_pdf(path, filename):
    """Extract one Document per PDF page that has text."""
    docs, skipped = [], 0
    reader = PdfReader(path)
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            skipped += 1
            continue
        docs.append(Document(
            page_content=text,
            metadata={"source": filename, "page": page_number},
        ))
    if skipped:
        print(f"   ℹ️ {filename}: skipped {skipped} empty/scanned page(s)")
    return docs


def load_txt(path, filename):
    """Load a text file as a single Document."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read().strip()
    if not text:
        return []
    return [Document(page_content=text, metadata={"source": filename, "page": 1})]


def load_documents(filenames):
    """Load all files. A bad file is reported and skipped."""
    documents, files_loaded, failed = [], 0, []
    for filename in filenames:
        path = os.path.join(config.DATA_DIR, filename)
        try:
            loader = load_pdf if filename.lower().endswith(".pdf") else load_txt
            docs = loader(path, filename)
            if not docs:
                print(f"⚠️ No readable text in {filename}, skipping.")
                failed.append(filename)
                continue
            documents.extend(docs)
            files_loaded += 1
            print(f"✅ Loaded {filename}")
        except Exception as e:
            print(f"⚠️ Could not read {filename}: {type(e).__name__}: {e}")
            failed.append(filename)
    return documents, files_loaded, failed


def main():
    filenames = list_data_files()
    if not filenames:
        print(f"📂 No .pdf or .txt files found in: {config.DATA_DIR}")
        print("Upload your agricultural files to that Drive folder, then run ingest.py again.")
        return

    documents, files_loaded, failed = load_documents(filenames)
    if not documents:
        print("❌ No text could be extracted. Scanned PDFs need OCR first.")
        return

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(documents)

    print(f"\n🔄 Embedding {len(chunks)} chunks (the first run downloads the model)...")
    embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    vectorstore = FAISS.from_documents(chunks, embeddings)

    os.makedirs(config.VECTORSTORE_DIR, exist_ok=True)
    vectorstore.save_local(config.VECTORSTORE_DIR)

    print("\n========== Ingestion Summary ==========")
    print(f"Files loaded : {files_loaded}/{len(filenames)}")
    if failed:
        print(f"Files skipped: {', '.join(failed)}")
    print(f"Total chunks : {len(chunks)}")
    print(f"Saved to     : {config.VECTORSTORE_DIR}")


if __name__ == "__main__":
    main()
