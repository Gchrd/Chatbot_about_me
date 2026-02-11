import os
from langchain_community.vectorstores import FAISS
from src.config import VECTORSTORE_DIR
from src.document_loader import load_documents, split_documents
from src.embeddings import get_embedding_model


def build_vector_store(save_dir: str = VECTORSTORE_DIR) -> FAISS:
    """Build FAISS vector store from CV PDF documents and save to disk."""
    # Load and split documents
    documents = load_documents()
    chunks = split_documents(documents)

    # Create embeddings and vector store
    embeddings = get_embedding_model()
    print("🔄 Building FAISS vector store...")
    vector_store = FAISS.from_documents(chunks, embeddings)

    # Save to disk
    os.makedirs(save_dir, exist_ok=True)
    vector_store.save_local(save_dir)
    print(f"✅ Vector store saved to '{save_dir}'")

    return vector_store


def load_vector_store(store_dir: str = VECTORSTORE_DIR) -> FAISS:
    """Load existing FAISS vector store from disk."""
    embeddings = get_embedding_model()
    print(f"🔄 Loading vector store from '{store_dir}'...")
    vector_store = FAISS.load_local(
        store_dir, embeddings, allow_dangerous_deserialization=True
    )
    print("✅ Vector store loaded successfully")
    return vector_store


def get_vector_store(store_dir: str = VECTORSTORE_DIR) -> FAISS:
    """Get vector store — load if exists, build if not."""
    if os.path.exists(os.path.join(store_dir, "index.faiss")):
        return load_vector_store(store_dir)
    else:
        print("⚠️  No existing vector store found. Building from PDF...")
        return build_vector_store(store_dir)


# Allow running as script to pre-build vector store
if __name__ == "__main__":
    print("=" * 50)
    print("  Building Vector Store from CV")
    print("=" * 50)
    build_vector_store()
    print("\n✅ Done! Vector store is ready.")
