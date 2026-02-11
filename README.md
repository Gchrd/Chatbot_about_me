# Richard's CV Chatbot

Project ini adalah sebuah Chatbot berbasis AI yang dirancang untuk menjawab pertanyaan seputar profil profesional Richard Giansanto (Pengalaman, Skill, Pendidikan, dll) berdasarkan dokumen CV dan catatan pribadinya.

Dibangun menggunakan teknik **RAG (Retrieval-Augmented Generation)**, memungkinkan AI untuk memberikan jawaban yang akurat, relevan, dan sesuai fakta tanpa perlu training ulang model.

## Fitur Utama

- **RAG Architecture**: Menggabungkan kemampuan model bahasa (LLM) dengan pencarian dokumen vektor.
- **Teknologi**: Menggunakan LangChain, Groq (Llama 3), Google Generative AI Embeddings, dan FAISS Vector Store.
- **Antarmuka**: Chat interface modern menggunakan Chainlit.
- **Bahasa Indonesia**: Dikonfigurasi khusus untuk merespons dalam Bahasa Indonesia yang natural.
- **Privasi**: Dokumen pribadi diproses secara lokal dan diubah menjadi vektor, tidak di-upload ke public cloud selain untuk proses embedding/inference.

## Tech Stack

- **Language**: Python 3.12+
- **Framework**: LangChain, Chainlit
- **LLM**: Groq (Llama-3.1-8b-instant)
- **Embeddings**: Google Generative AI (gemini-embedding-001)
- **Vector Store**: FAISS (Facebook AI Similarity Search)

## Struktur Project

```
Chatbot_AboutMe/
├── src/
│   ├── config.py       
```

## Cara Menjalankan (Local Development)

1.  **Clone Repository**
    ```bash
    git clone https://github.com/username/project-chatbot.git
    cd project-chatbot
    ```

2.  **Buat Virtual Environment**
    ```bash
    python -m venv venv
    # Windows:
    .\venv\Scripts\activate
    # Mac/Linux:
    source venv/bin/activate
    ```

3.  **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Setup Environment Variables**
    Buat file `.env` di root folder dan isi dengan API Key Anda:
    ```env
    GROQ_API_KEY=gsk_...
    GOOGLE_API_KEY=AIza...
    ```

5.  **Siapkan Data**
    Masukkan file CV (PDF) atau catatan (TXT) ke dalam folder `data/`.

6.  **Build Vector Store**
    Jalankan perintah ini setiap kali ada perubahan pada data:
    ```bash
    python -m src.vector_store
    ```

7.  **Jalankan Aplikasi**
    ```bash
    chainlit run app.py
    ```
    Aplikasi akan terbuka di browser pada alamat `http://localhost:8000`.

## Catatan Penting

- File dalam folder `/data` tidak disertakan dalam repository ini untuk menjaga privasi. Silakan tambahkan file dummy atau CV Anda sendiri untuk mencoba.
- Pastikan API Key Groq dan Google Generative AI masih aktif.

## License

MIT License
  # Konfigurasi dan Environment Variables
│   ├── document_loader.py# Script untuk membaca PDF/TXT
│   ├── embeddings.py     # Inisialisasi model embedding
│   ├── rag_chain.py      # Logika utama RAG pipeline
│   └── vector_store.py   # Script untuk membuat database vektor
├── data/                 # Folder tempat menyimpa file CV (PDF/TXT)
├── vectorstore/          # Database vektor lokal (FAISS index)
├── .chainlit/            # Konfigurasi UI Chainlit
├── app.py                # Entry point aplikasi utama
└── requirements.txt      # Daftar library Python