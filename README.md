# Gen AI Chatbot (RAG-based)

This project is a Retrieval-Augmented Generation (RAG) based chatbot that allows users to query PDF documents and receive context-aware answers.

---

## 🚀 Features

* Query information directly from PDF documents
* Uses **vector search (FAISS)** for retrieving relevant content
* Implements **RAG pipeline** for accurate responses
* Interactive UI built using **Streamlit**

---

## 🧠 Tech Stack

* **Python**
* **FAISS** (Vector Database)
* **Sentence Transformers** (Local Embeddings)
* **OpenRouter API** (LLM for response generation)
* **PyPDF** (PDF processing)
* **Streamlit** (UI)

---

## ⚙️ How It Works

1. PDF is loaded and converted into text
2. Text is split into smaller chunks
3. Chunks are converted into embeddings
4. Embeddings are stored in FAISS
5. User query is converted into embedding
6. Similar chunks are retrieved using vector search
7. Retrieved context is sent to LLM (via OpenRouter)
8. LLM generates the final answer

---

## 🛠️ Setup Instructions

### 1. Clone the repository

```bash
git clone <your-repo-link>
cd GenAI-Chatbot
```

---

### 2. Create virtual environment (recommended)

```bash
python -m venv venv
venv\Scripts\activate
```

---

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

### 4. Add API Key

Update your API key in `app.py`:

```python
client = OpenAI(
    api_key="your_openrouter_api_key",
    base_url="https://openrouter.ai/api/v1"
)
```

---

### 5. Run the application

```bash
streamlit run app.py
```

---

## 💡 Future Improvements

* Support multiple PDFs
* Add chat history
* Improve retrieval accuracy with better chunking
* Deploy on cloud (Streamlit Cloud / AWS)

---

## 📌 Notes

* Uses **OpenRouter** instead of OpenAI for LLM access
* Embeddings are generated locally (no API cost)

---
