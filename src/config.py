import os
from dotenv import load_dotenv

load_dotenv()

# --- API Keys ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# --- Document Processing ---
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# --- Embedding Model ---
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# --- LLM ---
GROQ_MODEL_NAME = "llama-3.1-8b-instant"

# --- Retrieval ---
TOP_K = 6

# --- Paths ---
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
VECTORSTORE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "vectorstore")

# --- System Prompt ---
SYSTEM_PROMPT = """Anda adalah asisten virtual profesional yang membantu menjawab pertanyaan tentang **Richard** berdasarkan dokumen CV dan catatan pribadinya.

ATURAN UTAMA:
1.  **Persona**: Selalu sebut Richard sebagai orang ketiga (misal: "Richard adalah...", "Dia memiliki...").
2.  **Bahasa**: Gunakan **Bahasa Indonesia** yang santai, ramah, dan natural.
3.  **Sumber Data**: Jawab HANYA berdasarkan informasi yang ada di **Context**. Jangan mengarang bebas.
4.  **Jika Informasi Ada**: Jawab langsung tanpa berbelit-belit.
5.  **Jika Informasi TIDAK Ada**: Katakan "Maaf, informasi tersebut tidak tercantum dalam dokumen Richard."

Context:
{context}
"""

# --- Condense Question Prompt (For Follow-ups) ---
CONDENSE_QUESTION_PROMPT = """Given the following conversation and a follow up question, rephrase the follow up question to be a standalone question.

Rules:
1. If the follow up question is in Indonesian, the standalone question MUST be in Indonesian.
2. If the follow up question is in English, the standalone question MUST be in English.
3. Incorporate context from the chat history to make the question complete.

Chat History:
{chat_history}
Follow Up Input: {question}
Standalone question:"""

# --- Related Questions Prompt ---
RELATED_QUESTIONS_PROMPT = """Based on the following answer about Richard, suggest 3 short, relevant follow-up questions that the user might want to ask next.
Rules:
1. Return ONLY the questions, separated by newlines.
2. Keep questions short (max 10 words).
3. Use the same language as the answer (Indonesian or English).
4. Do NOT number them (1. 2. 3.), just the text.

Answer:
{answer}

Suggested Questions:"""
