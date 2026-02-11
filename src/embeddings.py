from langchain_google_genai import GoogleGenerativeAIEmbeddings
from src.config import GOOGLE_API_KEY

def get_embedding_model():
    """Get the Google Generative AI embedding model."""
    if not GOOGLE_API_KEY:
        raise ValueError("Google API Key is missing. Please set GOOGLE_API_KEY in .env")

    print(f"🔄 Loading embedding model: Google Generative AI (gemini-embedding-001)")
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=GOOGLE_API_KEY
    )
    print(f"✅ Embedding model loaded: Google Generative AI")
    return embeddings
