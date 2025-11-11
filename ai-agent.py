import os
from langchain.agents import AgentExecutor, create_react_agent
from langchain_ollama import ChatOllama
from langchain_core.tools import Tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain.chains import RetrievalQA

# --- SETUP LLM (Ollama) ---
llm = ChatOllama(model="llama3")  # or mistral, phi3, etc.

# --- TOOL 1: FAISS Vector DB (Local Knowledge Base) ---
embeddings = OllamaEmbeddings(model="nomic-embed-text")
vector_db = FAISS.load_local("hybrid_faiss_index", embeddings, allow_dangerous_deserialization=True)

retriever = vector_db.as_retriever(search_type="similarity", search_kwargs={"k": 3})
rag_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

def search_local_docs(query):
    """Search in local FAISS vector DB."""
    return rag_chain.invoke({"query": query})["result"]

# --- TOOL 2: Web Search (DuckDuckGo) ---
web_search = DuckDuckGoSearchRun()

# --- TOOL 3: Calculator (Python evaluator) ---
def calculator(expression: str):
    try:
        return eval(expression)
    except Exception as e:
        return f"Error: {e}"

# --- WRAP TOOLS INTO LANGCHAIN FORMAT ---
tools = [
    Tool(
        name="LocalDocsSearch",
        func=search_local_docs,
        description="Use this tool to search and answer from local documents or RAG knowledge base."
    ),
    Tool(
        name="WebSearch",
        func=web_search.run,
        description="Use this to search the internet for current or external information."
    ),
    Tool(
        name="Calculator",
        func=calculator,
        description="Use this tool to perform math calculations or numeric reasoning."
    )
]

# --- CREATE REACT AGENT ---
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_template("""
You are a helpful AI agent that decides when to use tools.
You have access to the following tools:
{tools}

Use them wisely to answer user questions accurately.
""")

agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# --- TEST THE AGENT ---
print("🤖 AI Agent is ready! Type 'exit' to quit.\n")

while True:
    query = input("User: ")
    if query.lower() in ["exit", "quit"]:
        break
    response = agent_executor.invoke({"input": query})
    print("Agent:", response["output"])
