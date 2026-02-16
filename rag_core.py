import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader, PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# Load environment variables
load_dotenv()

# Check for API Key
if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("GOOGLE_API_KEY not found in environment variables. Please set it in .env file.")

class RAGTrainer:
    def __init__(self, data_dir="./data", persist_dir="./chroma_db"):
        self.data_dir = data_dir
        self.persist_dir = persist_dir
        self.embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        self.vectorstore = None
        self.rag_chain = None
        
        # Initialize the system
        try:
            self._initialize_vectorstore()
            self._initialize_chain()
        except Exception as e:
            print(f"Error initializing RAG Trainer: {e}")
            raise

    def _initialize_vectorstore(self):
        """Initializes or loads the vector store."""
        if os.path.exists(self.persist_dir) and os.listdir(self.persist_dir):
            print("Loading existing vector store...")
            self.vectorstore = Chroma(
                persist_directory=self.persist_dir, 
                embedding_function=self.embedding_model
            )
        else:
            print("Creating new vector store from data...")
            self._create_vectorstore()

    def _create_vectorstore(self):
        """Loads documents and creates a new vector store."""
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
            print(f"Created data directory at {self.data_dir}. Please add documents.")
            return

        # Load Text and PDF files
        loaders = [
            DirectoryLoader(self.data_dir, glob="**/*.txt", loader_cls=TextLoader),
            DirectoryLoader(self.data_dir, glob="**/*.pdf", loader_cls=PyPDFLoader)
        ]
        
        documents = []
        for loader in loaders:
            try:
                documents.extend(loader.load())
            except Exception as e:
                print(f"Warning: Could not load some documents: {e}")

        if not documents:
            print("No documents found in data directory. RAG will not have context.")
            # Create a dummy vectorstore to prevent errors if no data
            self.vectorstore = Chroma(
                embedding_function=self.embedding_model,
                persist_directory=self.persist_dir
            )
            return

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = text_splitter.split_documents(documents)
        
        self.vectorstore = Chroma.from_documents(
            documents=splits, 
            embedding=self.embedding_model, 
            persist_directory=self.persist_dir
        )
        print("Vector store created and persisted.")

    def _initialize_chain(self):
        """Sets up the RAG chain with Gemini."""
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)
        
        # Define the prompt
        system_prompt = (
            "You are an expert Personal Trainer and Nutritionist AI. "
            "Use the following pieces of retrieved context to answer the user's question. "
            "If you don't know the answer based on the context, say so, but you can provide general fitness advice based on your own knowledge if the context is missing. "
            "Always be encouraging and professional.\n\n"
            "{context}"
        )
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}"),
        ])
        
        if self.vectorstore:
            retriever = self.vectorstore.as_retriever(search_kwargs={"k": 5})
            question_answer_chain = create_stuff_documents_chain(llm, prompt)
            self.rag_chain = create_retrieval_chain(retriever, question_answer_chain)
        else:
            print("Vectorstore not initialized. Chain will fail.")

    def get_response(self, user_input):
        """Generates a response for the given input."""
        if not self.rag_chain:
            return "Error: RAG Chain not initialized. Use specific exercise names to get better results."
        
        try:
            response = self.rag_chain.invoke({"input": user_input})
            return response["answer"]
        except Exception as e:
            return f"An error occurred: {str(e)}"

# Singleton instance for import
# trainer = RAGTrainer()
