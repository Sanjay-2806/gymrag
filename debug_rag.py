import os
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

# Load environment variables
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
CHROMA_PATH = "chroma_db"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

print("--- Starting Debug ---")
print(f"API Key present: {bool(GEMINI_API_KEY)}")

# 1. Test Embeddings
print(f"Initializing Embeddings: {EMBEDDING_MODEL_NAME}")
try:
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    print("Embeddings initialized.")
except Exception as e:
    print(f"Error initializing embeddings: {e}")
    exit(1)

# 2. Test Vector Store
print(f"Loading Chroma from {CHROMA_PATH}")
try:
    vector_store = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings
    )
    print("Vector Store initialized.")
    # Check collection count
    print(f"Collection count: {vector_store._collection.count()}")
    
    # Test Retrieval
    query = "muscle gain diet"
    docs = vector_store.similarity_search(query, k=1)
    print(f"Retrieved {len(docs)} documents for query '{query}'")
    if docs:
        print(f"First doc preview: {docs[0].page_content[:100]}...")
except Exception as e:
    print(f"Error accessing Vector Store: {e}")
    exit(1)

# 3. Test LLM
print("Initializing LLM...")
try:
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash", # Changed to more standard model name
        google_api_key=GEMINI_API_KEY,
        temperature=0.3
    )
    # Test simple generation
    print("Testing LLM generation...")
    response = llm.invoke("Hello, are you working?")
    print(f"LLM Response: {response.content}")
except Exception as e:
    print(f"Error initializing/using LLM: {e}")
    exit(1)

# 4. Test Chain
print("Testing Full Chain...")
try:
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vector_store.as_retriever(),
        return_source_documents=True
    )
    result = qa_chain.invoke({"query": "What is a good diet for muscle gain?"})
    print(f"Chain Result: {result['result']}")
except Exception as e:
    print(f"Error in Chain execution: {e}")

print("--- Debug Finished ---")
