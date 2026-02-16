from rag_core import RAGTrainer
import os

def test_rag():
    print("Testing RAG implementation...")
    
    # Check if API key is set (mock if not for testing structure)
    if not os.getenv("GOOGLE_API_KEY"):
        print("WARNING: GOOGLE_API_KEY not set. Real LLM calls will fail.")
        # We can't fully test without API key, but we can test initialization
        try:
            trainer = RAGTrainer()
            print("RAGTrainer initialized successfully (VectorStore created/loaded).")
        except Exception as e:
            print(f"RAGTrainer initialization failed: {e}")
            return
    else:
        try:
            trainer = RAGTrainer()
            response = trainer.get_response("I want to lose weight. What should I eat?")
            print(f"Response received: {response}")
        except Exception as e:
            print(f"RAG execution failed: {e}")

if __name__ == "__main__":
    test_rag()
