import json
import time
import psutil
import torch
import os
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever

# --- 1. Performance Tracker ---
def get_metrics():
    process = psutil.Process()
    stats = {"ram_mb": process.memory_info().rss / (1024 * 1024)}
    if torch.backends.mps.is_available():
        stats["vram_mb"] = torch.mps.current_allocated_memory() / (1024 * 1024)
    return stats

# --- 2. Data Loader ---
def load_freshers_data(filepath):
    print(f"📂 Loading real data from {filepath}...")
    with open(filepath, 'r') as f:
        data = json.load(f)
    
    docs = []
    for item in data[:50]:  # Limiting to 50 for fast demo indexing
        raw_html = item.get("contents", "")
        clean_text = BeautifulSoup(raw_html, "html.parser").get_text(separator="\n", strip=True)
        
        doc = Document(
            page_content=clean_text,
            metadata={
                "title": item.get("title", "Untitled"),
                "category": item.get("classification", "General"),
                "slug": item.get("slug", "")
            }
        )
        docs.append(doc)
    print(f"✅ Loaded {len(docs)} articles.")
    return docs

# --- 3. Local LLM Setup ---
def setup_qwen():
    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    print(f"🤖 Loading {model_id} (MPS Optimized)...")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, 
        torch_dtype=torch.float16 if device == "mps" else torch.float32,
        device_map=device
    )
    pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=512, temperature=0.1)
    return HuggingFacePipeline(pipeline=pipe)

# --- 4. RAG Pipeline ---
class FreshersBot:
    def __init__(self, data_path="./freshers_guide.json"):
        self.docs = load_freshers_data(data_path)
        self.llm = setup_qwen()
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        
        # Splitter
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
        self.chunks = self.splitter.split_documents(self.docs)
        
        # Vector Store
        print("🏗️ Building Vector Index...")
        self.vector_store = Chroma.from_documents(self.chunks, self.embeddings, persist_directory="./freshers_db")
        
        # Sparse Retriever
        self.sparse_retriever = BM25Retriever.from_documents(self.chunks)

    def search(self, query):
        dense_results = self.vector_store.similarity_search(query, k=3)
        sparse_results = self.sparse_retriever.invoke(query)[:2]
        
        # Simple Re-ranking / Deduplication
        results = dense_results + sparse_results
        unique_content = []
        final_context = ""
        for r in results:
            if r.page_content not in unique_content:
                unique_content.append(r.page_content)
                final_context += f"\n---\nSOURCE: {r.metadata['title']}\n{r.page_content}\n"
        return final_context

    def chat(self, query):
        context = self.search(query)
        prompt = f"""
        You are the 'Manipal Freshers Guide' Assistant. 
        Answer the user's question ONLY using the provided context. 
        If the answer is not in the context, say you don't know.
        
        CONTEXT:
        {context}
        
        USER QUESTION: {query}
        ANSWER:"""
        
        m_before = get_metrics()
        start = time.time()
        
        response = self.llm.invoke(prompt)
        
        end = time.time()
        m_after = get_metrics()
        
        print(f"\n[METRICS] Time: {end-start:.2f}s | RAM: {m_after['ram_mb']:.1f}MB | VRAM: {m_after.get('vram_mb', 0):.1f}MB")
        return response

# --- 5. Main Demo Loop ---
if __name__ == "__main__":
    bot = FreshersBot()
    print("\n✨ FRESHERS CHATBOT READY (Local & Private)")
    print("Type your question below (or 'exit' to quit):")
    
    while True:
        user_query = input("\n👤 You: ")
        if user_query.lower() in ['exit', 'quit']: break
        
        print("\n🤖 Assistant Thinking...")
        ans = bot.chat(user_query)
        print(f"🤖 Assistant: {ans}")
