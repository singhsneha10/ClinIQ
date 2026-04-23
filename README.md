# 🩺 ClinIQ — AI-Powered Medical Assistant

A **Retrieval-Augmented Generation (RAG)** medical chatbot built with LangChain, Groq LLM, and FAISS vector search. ClinIQ answers medical queries by retrieving relevant context from a trusted medical knowledge base (The Gale Encyclopedia of Medicine) before generating responses — grounding answers in real medical literature rather than relying on LLM memory alone.

---

## 📌 Project Overview

Generic LLM chatbots hallucinate medical information. ClinIQ solves this by:

- **Indexing** a curated medical encyclopedia into a FAISS vector store
- **Retrieving** the most relevant document chunks for each user query
- **Augmenting** the LLM prompt with retrieved context before generating a response
- **Presenting** answers through a clean, multi-session Streamlit chat interface

This ensures responses are grounded in verified medical content, not fabricated from training data.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    OFFLINE (one-time)                    │
│                                                          │
│  Medical PDF  →  Text Chunks  →  Embeddings  →  FAISS   │
│  (Gale Encyclopedia)  (500 tokens)  (MiniLM-L6-v2)  DB  │
└─────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────┐
│                    ONLINE (per query)                    │
│                                                          │
│  User Query  →  Embed Query  →  FAISS Similarity Search  │
│                                        │                 │
│                                Top-3 Chunks              │
│                                        │                 │
│                              Groq LLM (Llama 3.1 8B)    │
│                         [context + query → answer]       │
│                                        │                 │
│                              Streamlit Chat UI           │
└─────────────────────────────────────────────────────────┘
```

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.x | Core language |
| LangChain | RAG orchestration framework |
| Groq API | LLM inference (Llama 3.1 8B Instant) |
| FAISS | Vector similarity search (local) |
| HuggingFace Sentence Transformers | Text embeddings (`all-MiniLM-L6-v2`) |
| Streamlit | Interactive chat UI |
| PyPDF | PDF loading and parsing |
| python-dotenv | Secure API key management |

---

## 📁 Project Structure

```
ClinIQ/
├── medibot.py                  # Main Streamlit app — chat UI + RAG pipeline
├── create_memory_for_llm.py    # One-time script: PDF → chunks → FAISS index
├── connect_memory_with_llm.py  # CLI script: test RAG chain in terminal
├── data/
│   └── The Gale Encyclopedia of Medicine Second Edition.pdf
├── vectorstore/
│   └── db_faiss/
│       ├── index.faiss         # FAISS vector index (pre-built)
│       └── index.pkl           # Metadata store
├── requirements.txt            # All dependencies
├── .env                        # API keys (never committed to Git)
├── .gitignore
└── README.md
```

---

## ⚙️ Setup Instructions

### 1. Clone the Repository
```bash
git clone https://github.com/singhsneha10/data-engineering-portfolio.git
cd data-engineering-portfolio/ClinIQ
```

### 2. Create and Activate Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac/Linux
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

> ⚠️ This installs PyTorch and sentence-transformers — expect a large download (~2GB). Use a virtual environment.

### 4. Configure Environment Variables

Create a `.env` file in the project root:
```
GROQ_API_KEY=your_groq_api_key_here
```

Get a free Groq API key at [console.groq.com](https://console.groq.com)

### 5. Build the Vector Store (one-time)

The pre-built FAISS index is included in the repo. If you want to rebuild it from the PDF:

```bash
python create_memory_for_llm.py
```

This loads the medical PDF, splits it into 500-token chunks with 50-token overlap, generates embeddings, and saves the FAISS index to `vectorstore/db_faiss/`.

### 6. Run the App
```bash
streamlit run medibot.py
```

Open your browser at `http://localhost:8501`

---

## 💡 How RAG Works in ClinIQ

**Without RAG:** The LLM answers from its training data — prone to hallucination, outdated info, and unverifiable claims.

**With RAG (ClinIQ's approach):**

1. Your question is converted into a vector embedding
2. FAISS searches the medical encyclopedia for the 3 most semantically similar chunks
3. Those chunks are injected into the LLM prompt as context
4. The LLM generates an answer grounded in that retrieved text

This means every answer can be traced back to a specific passage in the Gale Encyclopedia of Medicine.

---

## 🖥️ Features

- **Multi-session chat history** — switch between previous conversations from the sidebar
- **Searchable chat history** — find past conversations by keyword
- **Example prompts** — clickable starter questions on the welcome screen
- **Download chat** — export any conversation as a `.txt` file
- **Persistent vector store** — FAISS index is pre-built, no re-indexing on startup

---

## 📊 Sample Interaction

```
User: What are the early symptoms of diabetes?

ClinIQ: Based on the medical literature, early symptoms of diabetes include
frequent urination (polyuria), excessive thirst (polydipsia), unexplained
weight loss, fatigue, blurred vision, and slow-healing wounds...

⚠️ Note: This information is for educational purposes only.
Always consult a qualified healthcare professional for medical advice.
```

---

## 🧠 Key Engineering Decisions

**Why FAISS over a cloud vector DB?**
FAISS runs entirely locally with no API cost or latency overhead. For a single-document knowledge base, it's the right tool — fast, free, and simple to deploy.

**Why `all-MiniLM-L6-v2` for embeddings?**
It's a lightweight but highly capable sentence embedding model — fast enough for real-time retrieval while producing high-quality semantic vectors. No API key required.

**Why Groq instead of OpenAI?**
Groq provides extremely fast inference (low latency) for free-tier usage, making the chat feel responsive. Llama 3.1 8B is more than sufficient for medical Q&A grounded with retrieved context.

**Why chunk size 500 with 50 overlap?**
Medical text is dense. 500 tokens captures enough context per chunk to answer a specific question, while 50-token overlap ensures sentences aren't cut off at chunk boundaries, preserving meaning.

---

## ⚠️ Disclaimer

ClinIQ is an **educational project** and is **not a substitute for professional medical advice**. Always consult a qualified healthcare provider for diagnosis, treatment, or any medical concerns.

---

## 🔮 Potential Future Improvements

- [ ] Add source citation display (show which encyclopedia page the answer came from)
- [ ] Support multiple knowledge base documents
- [ ] Add streaming response output for faster perceived response time
- [ ] Deploy on Streamlit Cloud or Hugging Face Spaces
- [ ] Add a medical disclaimer banner on every response

---

## 👤 Author

**Sneha Singh**
[LinkedIn](https://www.linkedin.com/in/sneha-singh-04a1a6254/) • [GitHub](https://github.com/singhsneha10)