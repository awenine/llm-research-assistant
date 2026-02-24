import os
from dotenv import load_dotenv

# Modern 2026 Imports
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_tavily import TavilySearch
from langchain_core.tools.retriever import create_retriever_tool

load_dotenv()

# 1. Setup the Tools
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vector_db = Chroma(persist_directory="./chroma_data", embedding_function=embeddings, collection_name="my_research_notes")

# Create the PDF Tool
pdf_tool = create_retriever_tool(
    vector_db.as_retriever(),
    "pdf_search",
    "Search the uploaded documents for specific details."
)

# Create the Web Tool
web_tool = TavilySearch(k=3)
tools = [pdf_tool, web_tool]

# 2. Setup the Brain (Gemini)
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# 3. Create the Agent (The 2026 Way)
# No AgentExecutor or Hub pull needed!
agent = create_agent(model=llm, tools=tools)

# 4. Run the Agent
def ask_assistant(query):
    # The new agent uses the .invoke() method directly
    result = agent.invoke({"messages": [("user", query)]})
    # The answer is in the last message of the sequence
    print(f"\nAI Answer: {result['messages'][-1].content}")

if __name__ == "__main__":
    ask_assistant(input("Ask me something: "))