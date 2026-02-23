import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.messages import SystemMessage, HumanMessage

load_dotenv()

def test_connection():
    try:
        # Test 1: LLM Connection
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
        # messages = [
        #     SystemMessage("You are an old fisherman"),
        #     HumanMessage("Pay me a compliment"),
        #     # AIMessage("Cherry blossoms bloom...")
        # ]
        response = llm.invoke("Say 'System Online'")
        # response = llm.invoke("whats your favourite colour?")
        # response = llm.invoke(messages)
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