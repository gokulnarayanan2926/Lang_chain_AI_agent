import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from rank_bm25 import BM25Okapi
from langchain.schema import Document

# 1️⃣ Load and split documents
loader = TextLoader("sample.txt")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
chunks = splitter.split_documents(docs)

# 2️⃣ Create embeddings via local Ollama model
embeddings = OllamaEmbeddings(model="nomic-embed-text")

# 3️⃣ Build FAISS (semantic index)
vector_db = FAISS.from_documents(chunks, embeddings)
vector_db.save_local("hybrid_faiss_index")

# 4️⃣ Build BM25 (keyword index)
tokenized_corpus = [doc.page_content.split(" ") for doc in chunks]
bm25 = BM25Okapi(tokenized_corpus)


# 5️⃣ Hybrid search function
def hybrid_search(query, top_k=3, alpha=0.5):
    """alpha balances between semantic and lexical search (0–1)"""
    # Semantic search
    semantic_results = vector_db.similarity_search_with_score(query, k=top_k)
    # Keyword search
    tokenized_query = query.split(" ")
    bm25_scores = bm25.get_scores(tokenized_query)
    bm25_ranking = sorted(enumerate(bm25_scores), key=lambda x: x[1], reverse=True)[:top_k]

    # Combine & normalize scores
    results = []
    for i, doc in enumerate(chunks):
        sem_score = next((1 - s for c, s in semantic_results if c.page_content == doc.page_content), 0)
        lex_score = bm25_scores[i] / max(bm25_scores)
        combined = alpha * sem_score + (1 - alpha) * lex_score
        results.append((doc, combined))
    results = sorted(results, key=lambda x: x[1], reverse=True)[:top_k]
    return [r[0] for r in results]


# 6️⃣ Test hybrid retrieval
query = "What are the main topics discussed?"
retrieved_docs = hybrid_search(query)

print("\n🔍 Top Retrieved Chunks (Hybrid):\n")
for i, doc in enumerate(retrieved_docs, 1):
    print(f"{i}. {doc.page_content[:200]}...\n")

# 7️⃣ Optional: Generate final answer with Ollama LLM
from langchain_ollama import ChatOllama
from langchain.chains import RetrievalQA

llm = ChatOllama(model="llama3")  # local model
retriever = vector_db.as_retriever(search_type="similarity", search_kwargs={"k": 3})

rag = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
response = rag.invoke({"query": query})

print("💬 RAG Answer:\n", response["result"])
