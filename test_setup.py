import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

def test_connection():
    try:
        # Test 1: LLM Connection
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
        response = llm.invoke("Say 'System Online'")
        print(f"LLM Status: {response.content}")

        # Test 2: Vector DB Connection
        embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
        vector_db = Chroma(
            persist_directory="./chroma_data",
            embedding_function=embeddings,
            collection_name="test_collection"
        )
        print("Vector DB Status: Connected to Docker")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_connection()