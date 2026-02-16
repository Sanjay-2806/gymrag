import os
import gradio as gr
from dotenv import load_dotenv

from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import RetrievalQA

# Load environment variables
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
CHROMA_PATH = "chroma_db"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

if not GEMINI_API_KEY:
    raise ValueError("❌ GEMINI_API_KEY not found")

# ---------------- RAG SETUP ---------------- #
embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

vector_store = Chroma(
    persist_directory=CHROMA_PATH,
    embedding_function=embeddings
)

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GEMINI_API_KEY,
    temperature=0.3
)

template = """
You are an expert Personal Trainer and Nutritionist AI.

Context:
{context}

User Profile:
{question}

Instructions:
- Create a detailed personalized fitness + diet plan.
- Use ONLY context.
- If not found say you don't know.
- Be professional.

Safety Disclaimer:
Consult doctor before starting fitness.

Answer:
"""

prompt = PromptTemplate(template=template, input_variables=["context", "question"])

rag_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vector_store.as_retriever(search_kwargs={"k": 3}),
    chain_type_kwargs={"prompt": prompt},
    return_source_documents=False
)

# ---------------- GRADIO UI ---------------- #
def generate_plan(age, weight, goal, experience):
    query = f"Age: {age}, Weight: {weight}kg, Goal: {goal}, Experience: {experience}"
    return rag_chain.run(query)

with gr.Blocks() as demo:
    gr.Markdown("# 🏋️ Smart Gym Assistant")
    
    age = gr.Number(label="Age", value=25)
    weight = gr.Number(label="Weight (kg)", value=70)
    goal = gr.Dropdown(["Fat Loss","Muscle Gain","General Fitness"], label="Goal", value="Muscle Gain")
    exp = gr.Dropdown(["Beginner","Intermediate","Advanced"], label="Experience", value="Beginner")
    btn = gr.Button("Generate Plan")
    output = gr.Textbox(lines=20, label="Plan")
    
    btn.click(generate_plan, inputs=[age, weight, goal, exp], outputs=output)

demo.launch(server_name="127.0.0.1")