import streamlit as st
import numpy as np
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from openai import OpenAI

from dotenv import load_dotenv
import os

load_dotenv()

# 🔑 OpenRouter API Key
client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)

# 🔹 Load PDF
def load_pdf(file):
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

# 🔹 Split text
def chunk_text(text, chunk_size=500):
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

# 🔹 Local Embeddings (FREE)
embed_model = SentenceTransformer('all-MiniLM-L6-v2')

def get_embeddings(chunks):
    return embed_model.encode(chunks)

# 🔹 Create FAISS index
def create_index(embeddings):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index

# 🔹 Search
def search(query, chunks, index):
    query_vec = embed_model.encode([query])
    D, I = index.search(np.array(query_vec), k=3)
    return [chunks[i] for i in I[0]]

# 🔹 Generate Answer (OpenRouter)
def get_answer(query, context):
    prompt = f"""
    Answer the question based only on the context below:

    Context:
    {context}

    Question:
    {query}
    """

    response = client.chat.completions.create(
        model="openai/gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content

# Streamlit UI
st.title("📄 Gen AI PDF Chatbot")

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file:
    text = load_pdf(uploaded_file)
    chunks = chunk_text(text)
    embeddings = get_embeddings(chunks)
    index = create_index(embeddings)

    query = st.text_input("Ask a question:")

    if query:
        relevant_chunks = search(query, chunks, index)
        context = " ".join(relevant_chunks)
        answer = get_answer(query, context)

        st.write("### 🤖 Answer:")
        st.write(answer)






