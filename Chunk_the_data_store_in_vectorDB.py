import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import SemanticChunker
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

# 1️⃣ Load your raw data
file_path = "sample.txt"  # <-- your data file
loader = TextLoader(file_path)
documents = loader.load()

# 2️⃣ Semantic chunking (intelligent splitting by meaning)
# Use OpenAI-like or similar embeddings for semantic-aware chunking
# It prevents cutting sentences in unnatural ways
splitter = SemanticChunker.from_default()
chunks = splitter.split_documents(documents)

print(f"✅ Total chunks created: {len(chunks)}")

# 3️⃣ Create embeddings using local Ollama model
# Example: 'mxbai-embed-large' or 'nomic-embed-text'
embeddings = OllamaEmbeddings(model="nomic-embed-text")

# 4️⃣ Store embeddings into FAISS vector store
vectorstore = FAISS.from_documents(chunks, embeddings)

# 5️⃣ Save FAISS index locally for later retrieval
vectorstore.save_local("faiss_ollama_index")

print("🎯 Vector DB stored locally at: faiss_ollama_index")

# 6️⃣ Load back the FAISS index to test
new_vectorstore = FAISS.load_local("faiss_ollama_index", embeddings, allow_dangerous_deserialization=True)

# 7️⃣ Run a semantic similarity search
query = "What is the document mainly about?"
results = new_vectorstore.similarity_search(query, k=2)

print("\n🔍 Query Results:")
for i, res in enumerate(results, 1):
    print(f"{i}. {res.page_content[:200]}...\n")
