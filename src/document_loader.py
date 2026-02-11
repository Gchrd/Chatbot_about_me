import os
import glob
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP

def load_documents(data_dir: str = DATA_DIR) -> list:
    """Load all PDF and TXT files from the data directory."""
    pdf_files = glob.glob(os.path.join(data_dir, "*.pdf"))
    txt_files = glob.glob(os.path.join(data_dir, "*.txt"))
    
    all_files = pdf_files + txt_files

    if not all_files:
        raise FileNotFoundError(
            f"No PDF or TXT files found in '{data_dir}'. "
            "Please place your CV PDF or 'additional_info.txt' in the 'data/' folder."
        )

    all_documents = []
    
    for pdf_path in pdf_files:
        print(f"📄 Loading PDF: {os.path.basename(pdf_path)}")
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()
        all_documents.extend(documents)

    for txt_path in txt_files:
        print(f"📄 Loading TXT: {os.path.basename(txt_path)}")
        loader = TextLoader(txt_path, encoding='utf-8')
        documents = loader.load()
        all_documents.extend(documents)

    print(f"✅ Loaded {len(all_documents)} documents from {len(all_files)} file(s)")
    return all_documents


def split_documents(documents: list) -> list:
    """Split documents into smaller chunks for embedding."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = text_splitter.split_documents(documents)
    print(f"✅ Split into {len(chunks)} chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    return chunks
